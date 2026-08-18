const statusEl = document.querySelector("#status");
const audioSubmitEl = document.querySelector("#audio-submit");
const recordStartEl = document.querySelector("#record-start");
const recordStopEl = document.querySelector("#record-stop");
const recordingStatusEl = document.querySelector("#recording-status");
const recordingDotEl = document.querySelector("#recording-dot");
const recordingTimeEl = document.querySelector("#recording-time");
const recordingPlaybackEl = document.querySelector("#recording-playback");
const progressLabelEl = document.querySelector("#progress-label");
const progressPercentEl = document.querySelector("#progress-percent");
const progressTrackEl = document.querySelector(".progress-track");
const progressBarEl = document.querySelector("#progress-bar");
const generateTranslationEl = document.querySelector("#generate-translation");
const resultEl = document.querySelector("#result");
const translationEl = document.querySelector("#translation");
const rawEl = document.querySelector("#raw");
const transcriptEl = document.querySelector("#transcript");

let mediaRecorder = null;
let mediaStream = null;
let recordedChunks = [];
let recordingTimer = null;
let recordingStartedAt = 0;
let isProcessing = false;
let progressTimer = null;
let currentProgress = 0;

function numberValue(id) {
  return Number(document.querySelector(`#${id}`).value);
}

function recordingMimeType() {
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/ogg",
  ];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function recordingExtension(type) {
  if (type.includes("ogg")) {
    return "ogg";
  }
  return "webm";
}

function microphoneErrorMessage(error) {
  if (!window.isSecureContext) {
    return "麥克風需要安全來源。請用 http://127.0.0.1:8000 或 http://localhost:8000 開啟；若用區網 IP，請改用 HTTPS。";
  }

  const messages = {
    NotAllowedError: "瀏覽器拒絕麥克風權限。請在網址列左側的網站設定允許 Microphone，然後重新整理頁面。",
    PermissionDeniedError: "瀏覽器拒絕麥克風權限。請在網址列左側的網站設定允許 Microphone，然後重新整理頁面。",
    NotFoundError: "找不到可用的麥克風。請確認系統偵測得到麥克風，且瀏覽器選到正確的輸入裝置。",
    DevicesNotFoundError: "找不到可用的麥克風。請確認系統偵測得到麥克風，且瀏覽器選到正確的輸入裝置。",
    NotReadableError: "麥克風目前無法讀取，可能被其他程式佔用，或作業系統封鎖了瀏覽器的麥克風權限。",
    TrackStartError: "麥克風目前無法讀取，可能被其他程式佔用，或作業系統封鎖了瀏覽器的麥克風權限。",
    OverconstrainedError: "瀏覽器無法用目前的錄音條件啟動麥克風。請換一個輸入裝置或重開瀏覽器再試。",
    SecurityError: "瀏覽器因安全設定封鎖麥克風。請確認使用 localhost/127.0.0.1 或 HTTPS。",
    AbortError: "瀏覽器啟動麥克風時中斷。請重新整理頁面後再試一次。",
  };

  return messages[error.name] || error.message || "Unable to access the microphone.";
}

function formatElapsed(ms) {
  const totalSeconds = Math.floor(ms / 1000);
  const minutes = String(Math.floor(totalSeconds / 60)).padStart(2, "0");
  const seconds = String(totalSeconds % 60).padStart(2, "0");
  return `${minutes}:${seconds}`;
}

function setProcessingState(processing, label = "Processing Audio") {
  isProcessing = processing;
  audioSubmitEl.disabled = processing;
  recordStartEl.disabled = processing || Boolean(mediaRecorder);
  recordStopEl.disabled = processing || !mediaRecorder;
  audioSubmitEl.textContent = processing ? label : "Generate Chief Complaint from Audio";
}

function setProgress(label, percent, options = {}) {
  const clampedPercent = Math.max(0, Math.min(100, percent));
  currentProgress = clampedPercent;
  progressLabelEl.textContent = label;
  progressPercentEl.textContent = `${clampedPercent}%`;
  progressBarEl.style.width = `${clampedPercent}%`;
  progressTrackEl.setAttribute("aria-valuenow", String(clampedPercent));
  progressBarEl.classList.toggle("active", Boolean(options.active));
  progressBarEl.classList.toggle("complete", clampedPercent === 100 && !options.error);
  progressBarEl.classList.toggle("error", Boolean(options.error));
}

function stopProgressMotion() {
  if (progressTimer) {
    window.clearInterval(progressTimer);
    progressTimer = null;
  }
}

function startProgressMotion(label, targetPercent, step = 1) {
  stopProgressMotion();
  progressTimer = window.setInterval(() => {
    if (!isProcessing || currentProgress >= targetPercent) {
      stopProgressMotion();
      return;
    }

    const nextProgress = Math.min(targetPercent, currentProgress + step);
    setProgress(label, nextProgress, { active: true });
  }, 420);
}

function startRecordingTimer() {
  recordingStartedAt = Date.now();
  recordingTimeEl.textContent = "00:00";
  recordingTimer = window.setInterval(() => {
    const elapsed = Date.now() - recordingStartedAt;
    recordingTimeEl.textContent = formatElapsed(elapsed);
    if (mediaRecorder) {
      const recordingPercent = Math.min(35, 12 + Math.floor(elapsed / 3000));
      setProgress("收音中...", recordingPercent, { active: true });
    }
  }, 250);
}

function stopRecordingTimer() {
  if (recordingTimer) {
    window.clearInterval(recordingTimer);
    recordingTimer = null;
  }
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (data.llama_server_status === 200) {
      statusEl.textContent = "Model service online";
      statusEl.className = "status ok";
    } else {
      statusEl.textContent = "Model service offline";
      statusEl.className = "status warn";
    }
  } catch {
    statusEl.textContent = "API offline";
    statusEl.className = "status warn";
  }
}

async function submitAudioBlob(file) {
  const query = new URLSearchParams({
    temperature: String(numberValue("temperature")),
    top_p: String(numberValue("top_p")),
    repeat_penalty: String(numberValue("repeat_penalty")),
    max_tokens: String(numberValue("max_tokens")),
    generate_translation: String(generateTranslationEl.checked),
  });

  setProcessingState(true);
  setProgress("音檔送出中...", 25, { active: true });
  startProgressMotion("音檔送出中...", 40, 1);
  resultEl.textContent = "音檔送出中，準備進行逐字稿辨識。";
  translationEl.textContent = generateTranslationEl.checked
    ? "Waiting for the Chinese chief complaint."
    : "English translation is skipped.";
  transcriptEl.textContent = "";
  rawEl.textContent = "";

  try {
    window.setTimeout(() => {
      if (isProcessing) {
        setProgress("逐字稿與說話者辨識中...", 55, { active: true });
        startProgressMotion("逐字稿與說話者辨識中...", 78, 1);
        resultEl.textContent = "Whisper and pyannote are generating the transcript.";
      }
    }, 600);
    window.setTimeout(() => {
      if (isProcessing) {
        setProgress("主訴生成中...", 82, { active: true });
        startProgressMotion("主訴生成中...", 96, 1);
        translationEl.textContent = generateTranslationEl.checked
          ? "Waiting for the Chinese chief complaint."
          : "English translation is skipped.";
      }
    }, 1800);

    const response = await fetch(`/api/process-audio?${query.toString()}`, {
      method: "POST",
      headers: {
        "Content-Type": file.type || "application/octet-stream",
        "X-Filename": file.name,
      },
      body: file,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Audio processing failed.");
    }

    resultEl.textContent = data.chief_complaint || "The model did not return content.";
    translationEl.textContent = generateTranslationEl.checked
      ? data.english_chief_complaint || "The model did not return a translation."
      : "English translation skipped.";
    transcriptEl.textContent = data.dialogue || data.full_text || "";
    rawEl.textContent = [
      data.raw_output ? `Chinese chief complaint:\n${data.raw_output}` : "",
      data.raw_translation_output
        ? `English translation:\n${data.raw_translation_output}`
        : "",
    ]
      .filter(Boolean)
      .join("\n\n");
    stopProgressMotion();
    setProgress("完成", 100);
  } catch (error) {
    stopProgressMotion();
    setProgress("處理失敗", 100, { error: true });
    resultEl.textContent = error.message;
    translationEl.textContent = "";
  } finally {
    setProcessingState(false);
  }
}

async function processAudio() {
  const audioInput = document.querySelector("#audio");
  if (!audioInput.files.length) {
    resultEl.textContent = "Please select an audio file.";
    return;
  }

  await submitAudioBlob(audioInput.files[0]);
}

async function startRecording() {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    resultEl.textContent = "This browser does not support live microphone recording.";
    return;
  }

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mimeType = recordingMimeType();
    mediaRecorder = new MediaRecorder(
      mediaStream,
      mimeType ? { mimeType } : undefined,
    );
    recordedChunks = [];

    mediaRecorder.addEventListener("dataavailable", (event) => {
      if (event.data.size > 0) {
        recordedChunks.push(event.data);
      }
    });

    mediaRecorder.addEventListener("stop", async () => {
      stopRecordingTimer();
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;

      const blobType = mediaRecorder.mimeType || mimeType || "audio/webm";
      const extension = recordingExtension(blobType);
      const recordingBlob = new Blob(recordedChunks, { type: blobType });
      const recordingFile = new File(
        [recordingBlob],
        `live-recording.${extension}`,
        { type: blobType },
      );

      mediaRecorder = null;
      recordedChunks = [];
      recordingDotEl.classList.remove("active");
      recordingStatusEl.textContent = "Recording saved. Processing audio.";
      recordingPlaybackEl.src = URL.createObjectURL(recordingBlob);
      recordingPlaybackEl.hidden = false;

      await submitAudioBlob(recordingFile);
      recordingStatusEl.textContent = "Microphone ready";
    });

    mediaRecorder.start();
    recordStartEl.disabled = true;
    recordStopEl.disabled = false;
    recordingDotEl.classList.add("active");
    recordingStatusEl.textContent = "Recording";
    setProgress("收音中...", 12, { active: true });
    resultEl.textContent = "收音中，完成後請按 Stop and Process。";
    translationEl.textContent = "";
    startRecordingTimer();
  } catch (error) {
    recordingStatusEl.textContent = "Microphone unavailable";
    resultEl.textContent = microphoneErrorMessage(error);
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
    mediaRecorder = null;
    setProcessingState(isProcessing);
  }
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    recordStopEl.disabled = true;
    recordingStatusEl.textContent = "Preparing recording";
    mediaRecorder.stop();
  }
}

audioSubmitEl.addEventListener("click", processAudio);
recordStartEl.addEventListener("click", startRecording);
recordStopEl.addEventListener("click", stopRecording);
checkHealth();
