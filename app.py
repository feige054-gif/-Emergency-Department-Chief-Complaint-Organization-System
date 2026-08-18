import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import Header, HTTPException, Request
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from audio_pipeline import SUPPORTED_AUDIO_EXTS, transcribe_and_diarize


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
RESULT_DIR = DATA_DIR / "results"

LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8081").rstrip("/")

DEFAULT_TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
DEFAULT_TOP_P = float(os.getenv("TOP_P", "0.9"))
DEFAULT_REPEAT_PENALTY = float(os.getenv("REPEAT_PENALTY", "1.1"))
DEFAULT_MAX_TOKENS = int(os.getenv("MAX_TOKENS", "120"))

INSTRUCTION = """你是急診主訴整理助手。
請根據輸入的對話內容，擷取病人此次就醫最主要的主訴。
只保留與主訴直接相關的症狀、部位、性質、持續時間、發作時間或嚴重程度。
不要加入與主訴無關的問答、身分資訊、流程性語句或臆測內容。
若有多個與此次就醫直接相關的症狀，可合併為一則自然中文主訴。
請只輸出一行中文主訴，不要解釋，不要列點。
若對話內容嚴重不足以判定主訴，請輸出：對話內容不足，無法判定主訴。
如果內容有問到幾分痛，且疼痛分數與主訴相關，請將疼痛分數寫入。
禁止將對話內容原文直接寫進主訴中。"""

TRANSLATION_INSTRUCTION = """Translate the following emergency department chief complaint into concise natural English.
Preserve symptom meaning, duration, onset, location, severity, and pain score when present.
Output exactly one English line. Do not explain and do not use bullet points."""


class ChiefComplaintRequest(BaseModel):
    dialogue: str = Field(..., min_length=1, description="Emergency department interview dialogue")
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, gt=0, le=1)
    repeat_penalty: float | None = Field(None, ge=0.5, le=2)
    max_tokens: int | None = Field(None, ge=1, le=512)
    generate_translation: bool = False


class ChiefComplaintResponse(BaseModel):
    chief_complaint: str
    english_chief_complaint: str
    raw_output: str
    raw_translation_output: str
    parameters: dict[str, Any]


class AudioProcessResponse(BaseModel):
    job_id: str
    audio_file: str
    dialogue: str
    full_text: str
    chief_complaint: str
    english_chief_complaint: str
    raw_output: str
    raw_translation_output: str
    parameters: dict[str, Any]
    output_dir: str
    merged_segments: list[dict[str, Any]]


app = FastAPI(
    title="ER Chief Complaint System",
    description="Emergency department chief complaint system using a local GGUF model through llama.cpp server.",
    version="0.1.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def build_prompt(dialogue: str) -> str:
    return (
        "<|turn>user\n"
        f"{INSTRUCTION}\n\n"
        "### Input:\n"
        f"{dialogue.strip()}<turn|>\n"
        "<|turn>model\n"
        "主訴："
    )


def build_translation_prompt(chief_complaint: str) -> str:
    return (
        "<|turn>user\n"
        f"{TRANSLATION_INSTRUCTION}\n\n"
        "### Chinese Chief Complaint:\n"
        f"{chief_complaint.strip()}<turn|>\n"
        "<|turn>model\n"
        "English chief complaint:"
    )


def clean_output(text: str) -> str:
    text = str(text)
    for token in [
        "<|turn>model",
        "<|turn>user",
        "<turn|>",
        "<eos>",
        "</s>",
        "### Response:",
    ]:
        text = text.replace(token, "")

    text = text.strip()
    if "主訴：" in text:
        text = text.split("主訴：")[-1]
    if "Chief complaint:" in text:
        text = text.split("Chief complaint:")[-1]
    if "English chief complaint:" in text:
        text = text.split("English chief complaint:")[-1]
    if "### Input:" in text:
        text = text.split("### Input:")[0]
    if "### Chinese Chief Complaint:" in text:
        text = text.split("### Chinese Chief Complaint:")[0]
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip("，,。 ")


async def call_llama_server(prompt: str, params: dict[str, Any]) -> str:
    payload = {
        "prompt": prompt,
        "temperature": params["temperature"],
        "top_p": params["top_p"],
        "repeat_penalty": params["repeat_penalty"],
        "n_predict": params["max_tokens"],
        "cache_prompt": True,
        "stream": False,
    }
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(f"{LLAMA_SERVER_URL}/completion", json=payload)
            response.raise_for_status()
    except httpx.ConnectError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to connect to llama.cpp server: {LLAMA_SERVER_URL}",
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"llama.cpp server returned an error: {exc.response.text}",
        ) from exc

    data = response.json()
    return str(data.get("content", ""))


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(f"{LLAMA_SERVER_URL}/health")
        llama_status = response.status_code
    except httpx.HTTPError:
        llama_status = None

    return {
        "app": "ok",
        "llama_server_url": LLAMA_SERVER_URL,
        "llama_server_status": llama_status,
    }


@app.post("/api/chief-complaint", response_model=ChiefComplaintResponse)
async def chief_complaint(request: ChiefComplaintRequest) -> ChiefComplaintResponse:
    params = {
        "temperature": DEFAULT_TEMPERATURE if request.temperature is None else request.temperature,
        "top_p": DEFAULT_TOP_P if request.top_p is None else request.top_p,
        "repeat_penalty": DEFAULT_REPEAT_PENALTY
        if request.repeat_penalty is None
        else request.repeat_penalty,
        "max_tokens": DEFAULT_MAX_TOKENS if request.max_tokens is None else request.max_tokens,
    }
    raw_output = await call_llama_server(build_prompt(request.dialogue), params)
    chief_complaint_text = clean_output(raw_output)
    raw_translation_output = ""
    english_chief_complaint_text = ""
    if request.generate_translation:
        raw_translation_output = await call_llama_server(
            build_translation_prompt(chief_complaint_text), params
        )
        english_chief_complaint_text = clean_output(raw_translation_output)

    return ChiefComplaintResponse(
        chief_complaint=chief_complaint_text,
        english_chief_complaint=english_chief_complaint_text,
        raw_output=raw_output,
        raw_translation_output=raw_translation_output,
        parameters=params,
    )


@app.post("/api/process-audio", response_model=AudioProcessResponse)
async def process_audio(
    request: Request,
    x_filename: str = Header("audio.wav"),
    temperature: float | None = None,
    top_p: float | None = None,
    repeat_penalty: float | None = None,
    max_tokens: int | None = None,
    generate_translation: bool = False,
) -> AudioProcessResponse:
    suffix = Path(x_filename).suffix.lower()
    if suffix not in SUPPORTED_AUDIO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio file format: {suffix or 'unknown'}",
        )

    job_id = uuid.uuid4().hex
    job_upload_dir = UPLOAD_DIR / job_id
    job_output_dir = RESULT_DIR / job_id
    job_upload_dir.mkdir(parents=True, exist_ok=True)
    job_output_dir.mkdir(parents=True, exist_ok=True)

    audio_path = job_upload_dir / f"input{suffix}"
    audio_bytes = await request.body()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="The audio file is empty.")
    audio_path.write_bytes(audio_bytes)

    try:
        transcript_result = transcribe_and_diarize(audio_path, job_output_dir)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio processing failed: {exc}") from exc

    params = {
        "temperature": DEFAULT_TEMPERATURE if temperature is None else temperature,
        "top_p": DEFAULT_TOP_P if top_p is None else top_p,
        "repeat_penalty": DEFAULT_REPEAT_PENALTY if repeat_penalty is None else repeat_penalty,
        "max_tokens": DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens,
    }
    raw_output = await call_llama_server(build_prompt(transcript_result["dialogue"]), params)
    chief_complaint_text = clean_output(raw_output)
    raw_translation_output = ""
    english_chief_complaint_text = ""
    if generate_translation:
        raw_translation_output = await call_llama_server(
            build_translation_prompt(chief_complaint_text), params
        )
        english_chief_complaint_text = clean_output(raw_translation_output)

    return AudioProcessResponse(
        job_id=job_id,
        audio_file=x_filename,
        dialogue=transcript_result["dialogue"],
        full_text=transcript_result["full_text"],
        chief_complaint=chief_complaint_text,
        english_chief_complaint=english_chief_complaint_text,
        raw_output=raw_output,
        raw_translation_output=raw_translation_output,
        parameters=params,
        output_dir=transcript_result["output_dir"],
        merged_segments=transcript_result["merged_segments"],
    )
