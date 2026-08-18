import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


WHISPER_CPP_BIN = os.getenv("WHISPER_CPP_BIN", "whisper-cli")
WHISPER_MODEL_PATH = os.getenv(
    "WHISPER_MODEL_PATH",
    "/home/ct/碩論/Whisper/run9_ggml/ggml-run9-medium-f16.bin",
)
PYANNOTE_MODEL = os.getenv("PYANNOTE_MODEL", "pyannote/speaker-diarization-community-1")
WHISPER_SAMPLE_RATE = 16000

SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".webm", ".ogg"}

_diar_pipeline = None
_torch = None


def _load_diarization_modules():
    try:
        import torch
        from pyannote.audio import Pipeline as PyannotePipeline
    except ImportError as exc:
        raise RuntimeError(
            "Diarization dependencies are not installed. Run: "
            ".venv/bin/python -m pip install -r requirements-asr.txt"
        ) from exc

    return {"torch": torch, "PyannotePipeline": PyannotePipeline}


def load_diarization_model():
    global _diar_pipeline, _torch

    if _diar_pipeline is not None:
        return _diar_pipeline, _torch

    modules = _load_diarization_modules()
    torch = modules["torch"]
    _torch = torch

    _diar_pipeline = modules["PyannotePipeline"].from_pretrained(PYANNOTE_MODEL)
    if torch.cuda.is_available():
        _diar_pipeline.to(torch.device("cuda"))

    return _diar_pipeline, torch


def save_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_dialogue_txt(path: Path, merged_segments: list[dict[str, Any]]) -> None:
    lines = [f"{x['speaker']}：{x['text']}" for x in merged_segments]
    path.write_text("\n".join(lines), encoding="utf-8")


def find_best_speaker(seg_start: float, seg_end: float, diar_segments: list[dict[str, Any]]) -> str:
    mid = (seg_start + seg_end) / 2.0

    for diar_segment in diar_segments:
        if diar_segment["start"] <= mid <= diar_segment["end"]:
            return str(diar_segment["speaker"])

    best_speaker = "UNKNOWN"
    best_overlap = 0.0
    for diar_segment in diar_segments:
        overlap = max(
            0.0,
            min(seg_end, diar_segment["end"]) - max(seg_start, diar_segment["start"]),
        )
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = str(diar_segment["speaker"])

    return best_speaker


def prepare_audio_for_whisper(audio_path: Path, output_dir: Path) -> Path:
    prepared_dir = output_dir / "_prepared_audio"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = prepared_dir / f"{audio_path.stem}_16k_mono.wav"

    if prepared_path.exists() and prepared_path.stat().st_mtime >= audio_path.stat().st_mtime:
        return prepared_path

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for audio preprocessing but was not found.")

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            str(WHISPER_SAMPLE_RATE),
            "-vn",
            str(prepared_path),
        ],
        check=True,
    )
    return prepared_path


def _timestamp_to_seconds(value: str) -> float:
    parts = value.replace(",", ".").split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    return float(value)


def _parse_whisper_cpp_segments(payload: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    rows = payload.get("transcription") or payload.get("segments") or []
    segments = []
    full_text_parts = []

    for row in rows:
        text = str(row.get("text", "")).strip()
        if text:
            full_text_parts.append(text)

        start = None
        end = None
        offsets = row.get("offsets") or {}
        timestamps = row.get("timestamps") or {}

        if "from" in offsets and "to" in offsets:
            start = float(offsets["from"]) / 1000.0
            end = float(offsets["to"]) / 1000.0
        elif "from" in timestamps and "to" in timestamps:
            start = _timestamp_to_seconds(str(timestamps["from"]))
            end = _timestamp_to_seconds(str(timestamps["to"]))
        elif "start" in row and "end" in row:
            start = float(row["start"])
            end = float(row["end"])

        if start is not None and end is not None and text:
            segments.append({"start": round(start, 2), "end": round(end, 2), "text": text})

    full_text = str(payload.get("text") or payload.get("result") or " ".join(full_text_parts)).strip()
    return full_text, segments


def transcribe_with_whisper_cpp(audio_path: Path, output_dir: Path) -> tuple[str, list[dict[str, Any]]]:
    whisper_bin = shutil.which(WHISPER_CPP_BIN) or WHISPER_CPP_BIN
    if not Path(whisper_bin).exists() and shutil.which(whisper_bin) is None:
        raise RuntimeError(
            "whisper.cpp executable not found. Set WHISPER_CPP_BIN to whisper-cli/main."
        )

    model_path = Path(WHISPER_MODEL_PATH)
    if not model_path.exists():
        raise RuntimeError(f"Whisper GGML model not found: {model_path}")

    output_prefix = output_dir / f"{audio_path.stem}_whisper_cpp"
    json_path = output_prefix.with_suffix(".json")

    subprocess.run(
        [
            str(whisper_bin),
            "-m",
            str(model_path),
            "-f",
            str(audio_path),
            "-l",
            "zh",
            "-oj",
            "-of",
            str(output_prefix),
        ],
        check=True,
    )

    if not json_path.exists():
        raise RuntimeError(f"whisper.cpp did not create JSON output: {json_path}")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    return _parse_whisper_cpp_segments(payload)


def transcribe_and_diarize(audio_path: Path, output_dir: Path) -> dict[str, Any]:
    if audio_path.suffix.lower() not in SUPPORTED_AUDIO_EXTS:
        raise ValueError(f"Unsupported audio format: {audio_path.suffix}")

    output_dir.mkdir(parents=True, exist_ok=True)
    prepared_audio_path = prepare_audio_for_whisper(audio_path, output_dir)
    full_text, whisper_segments = transcribe_with_whisper_cpp(prepared_audio_path, output_dir)

    diar_pipeline, _ = load_diarization_model()
    diar_output = diar_pipeline(str(prepared_audio_path))
    diar_segments = [
        {
            "start": round(float(turn.start), 2),
            "end": round(float(turn.end), 2),
            "speaker": speaker,
        }
        for turn, _, speaker in diar_output.speaker_diarization.itertracks(yield_label=True)
    ]

    merged_segments = []
    for segment in whisper_segments:
        merged_segments.append(
            {
                "start": segment["start"],
                "end": segment["end"],
                "speaker": find_best_speaker(segment["start"], segment["end"], diar_segments),
                "text": segment["text"],
            }
        )

    dialogue = "\n".join(f"{x['speaker']}：{x['text']}" for x in merged_segments)

    stem = audio_path.stem
    whisper_payload = {
        "audio_file": audio_path.name,
        "full_text": full_text,
        "segments": whisper_segments,
        "model": WHISPER_MODEL_PATH,
    }
    diar_payload = {"audio_file": audio_path.name, "segments": diar_segments}
    merged_payload = {"audio_file": audio_path.name, "segments": merged_segments}

    save_json(output_dir / f"{stem}_whisper.json", whisper_payload)
    save_json(output_dir / f"{stem}_diarization.json", diar_payload)
    save_json(output_dir / f"{stem}_merged.json", merged_payload)
    save_dialogue_txt(output_dir / f"{stem}_dialogue.txt", merged_segments)

    return {
        "audio_file": audio_path.name,
        "full_text": whisper_payload["full_text"],
        "dialogue": dialogue,
        "whisper_segments": whisper_segments,
        "diarization_segments": diar_segments,
        "merged_segments": merged_segments,
        "output_dir": str(output_dir),
    }
