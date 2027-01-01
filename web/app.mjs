import { cropAt, decodeYolox, makeCropPath } from "./tracking.mjs";

const MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx";
const MODEL_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063";
const $ = (id) => document.getElementById(id);
const video = $("source-video");
const sourceCanvas = $("source-preview");
const sourceContext = sourceCanvas.getContext("2d", { willReadFrequently: true });
const outputCanvas = $("vertical-preview");
const outputContext = outputCanvas.getContext("2d");
const workCanvas = document.createElement("canvas");
workCanvas.width = 640;
workCanvas.height = 640;
const workContext = workCanvas.getContext("2d", { willReadFrequently: true });

let modelSession = null;
let videoUrl = null;
let tappedPoint = null;
let trackSamples = [];
let cropPlan = null;
let cropSize = null;
let frame = null;
let renderHandle = null;
let audioContext = null;
let mediaElementSource = null;
let audioDestination = null;

const setStatus = (message) => { $("status").textContent = message; };
const showProgress = (value) => {
  const bar = $("progress");
  bar.hidden = value === null;
  if (value !== null) bar.value = value;
};

$("occupancy").addEventListener("input", () => {
  $("occupancy-value").value = `${$("occupancy").value}%`;
});
$("sample-rate").addEventListener("input", () => {
  $("sample-rate-value").value = `${$("sample-rate").value} fps`;
});

$("video-file").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  if (videoUrl) URL.revokeObjectURL(videoUrl);
  videoUrl = URL.createObjectURL(file);
  video.pause();
  tappedPoint = null;
  cropPlan = null;
  trackSamples = [];
  $("export").disabled = true;
  $("play").disabled = false;
  setStatus(`影片載入中 / Loading ${file.name}…`);
  try {
    const loaded = once(video, "loadeddata");
    video.src = videoUrl;
    await loaded;
    frame = { width: video.videoWidth, height: video.videoHeight };
    video.currentTime = 0;
    await waitForVideoFrame();
    drawSourceFrame();
    updateTrackButton();
    setStatus("已載入影片。請點選畫面中的主體。/ Video ready. Tap the subject.");
  } catch (error) {
    setStatus(`影片無法解碼 / Could not decode video: ${error.message}`);
  }
});

$("model-file").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (file) await loadModel(await file.arrayBuffer(), `本機模型 / Local model (${file.name})`);
});

$("fetch-model").addEventListener("click", async () => {
  $("fetch-model").disabled = true;
  showProgress(0);
  setStatus("從 OpenCV Zoo 下載模型… / Fetching model from OpenCV Zoo…");
  try {
    const response = await fetch(MODEL_URL);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const expectedSize = Number(response.headers.get("content-length")) || 0;
    const reader = response.body?.getReader();
    let bytes;
    if (reader) {
      const chunks = [];
      let total = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        total += value.length;
        if (expectedSize) showProgress(Math.min(100, total / expectedSize * 100));
      }
      bytes = new Uint8Array(total);
      let offset = 0;
      for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.length;
      }
    } else {
      bytes = new Uint8Array(await response.arrayBuffer());
      showProgress(100);
    }
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    const actualHash = [...new Uint8Array(digest)].map((value) => value.toString(16).padStart(2, "0")).join("");
    if (actualHash !== MODEL_SHA256) throw new Error(`SHA-256 不符 / mismatch: ${actualHash}`);
    await loadModel(bytes.buffer, "OpenCV Zoo YOLOX-S (SHA-256 verified)");
  } catch (error) {
    setStatus(`模型下載或驗證失敗 / Model fetch or verification failed: ${error.message}. 可改用本機 .onnx。/ You can choose a local .onnx file.`);
  } finally {
    $("fetch-model").disabled = false;
    showProgress(null);
  }
});

async function loadModel(buffer, label) {
  setStatus("載入 ONNX Runtime 與模型… / Initializing ONNX Runtime and model…");
  try {
    const ort = await waitForOrt();
    ort.env.wasm.numThreads = 1;
    modelSession = await ort.InferenceSession.create(buffer, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    const inputName = modelSession.inputNames[0];
    if (!inputName) throw new Error("模型沒有輸入節點 / Model has no input node");
    setStatus(`模型就緒 / Model ready: ${label}`);
    updateTrackButton();
  } catch (error) {
    modelSession = null;
    setStatus(`模型無法載入 / Model could not load: ${error.message}. 請確認是 OpenCV Zoo YOLOX-S。/ Use the OpenCV Zoo YOLOX-S model.`);
    updateTrackButton();
  }
}

function waitForOrt() {
  return new Promise((resolve, reject) => {
    const started = Date.now();
    const check = () => {
      if (window.ort) resolve(window.ort);
      else if (Date.now() - started > 15000) reject(new Error("onnxruntime-web CDN 未載入 / CDN did not load"));
      else setTimeout(check, 100);
    };
    check();
  });
}

sourceCanvas.addEventListener("click", (event) => {
  if (!frame) return;
  const bounds = sourceCanvas.getBoundingClientRect();
  const canvasX = (event.clientX - bounds.left) * sourceCanvas.width / bounds.width;
  const canvasY = (event.clientY - bounds.top) * sourceCanvas.height / bounds.height;
  const scale = Math.min(sourceCanvas.width / frame.width, sourceCanvas.height / frame.height);
  const left = (sourceCanvas.width - frame.width * scale) / 2;
  const top = (sourceCanvas.height - frame.height * scale) / 2;
  const x = (canvasX - left) / scale;
  const y = (canvasY - top) / scale;
  if (x < 0 || y < 0 || x > frame.width || y > frame.height) return;
  tappedPoint = { x, y };
  drawSourceFrame();
  updateTrackButton();
  setStatus("已選取主體。按「追蹤主體」開始分析。/ Subject selected. Start tracking.");
});

function drawSourceFrame() {
  if (!frame) return;
  sourceContext.fillStyle = "#090d12";
  sourceContext.fillRect(0, 0, sourceCanvas.width, sourceCanvas.height);
  const scale = Math.min(sourceCanvas.width / frame.width, sourceCanvas.height / frame.height);
  const width = frame.width * scale;
  const height = frame.height * scale;
  const left = (sourceCanvas.width - width) / 2;
  const top = (sourceCanvas.height - height) / 2;
  sourceContext.drawImage(video, left, top, width, height);
  if (tappedPoint) {
    sourceContext.strokeStyle = "#61d6b3";
    sourceContext.lineWidth = 4;
    sourceContext.beginPath();
    sourceContext.arc(left + tappedPoint.x * scale, top + tappedPoint.y * scale, 12, 0, Math.PI * 2);
    sourceContext.stroke();
  }
}

function updateTrackButton() {
  $("track").disabled = !modelSession || !frame || !tappedPoint;
}

$("track").addEventListener("click", async () => {
  $("track").disabled = true;
  $("export").disabled = true;
  showProgress(0);
  try {
    await analyzeTrack();
    const occupancy = Number($("occupancy").value) / 100;
    cropPlan = makeCropPath(trackSamples, frame, occupancy);
    cropSize = { width: cropPlan.cropWidth, height: cropPlan.cropHeight };
    $("export").disabled = false;
    setStatus(`追蹤完成 / Tracking complete: ${trackSamples.filter((sample) => sample.box).length}/${trackSamples.length} samples matched. Lost samples are bridged in preview.`);
    renderPreview();
  } catch (error) {
    setStatus(`追蹤失敗 / Tracking failed: ${error.message}`);
  } finally {
    updateTrackButton();
    showProgress(null);
  }
});

async function analyzeTrack() {
  const duration = video.duration;
  if (!Number.isFinite(duration) || duration <= 0) throw new Error("影片長度無效 / Invalid video duration");
  const interval = 1 / Number($("sample-rate").value);
  let appearanceAnchor = null;
  let lastBox = null;
  let previousBox = null;
  trackSamples = [];
  const count = Math.ceil(duration / interval) + 1;
  for (let index = 0; index < count; index += 1) {
    const time = Math.min(index * interval, duration);
    await seekVideo(time);
    const detections = await detectPeople();
    let chosen;
    if (!lastBox) {
      chosen = nearestToTap(detections, tappedPoint);
    } else {
      const elapsed = interval;
      const predicted = previousBox
        ? { x: lastBox.x + (lastBox.x - previousBox.x), y: lastBox.y + (lastBox.y - previousBox.y) }
        : { x: lastBox.x, y: lastBox.y };
      chosen = chooseContinuation(detections, predicted, lastBox, appearanceAnchor, elapsed);
    }
    if (chosen) {
      const color = sampleAppearance(chosen);
      appearanceAnchor = appearanceAnchor
        ? appearanceAnchor.map((value, i) => value * 0.85 + color[i] * 0.15)
        : color;
      previousBox = lastBox;
      lastBox = chosen;
    }
    trackSamples.push({ time, box: chosen ?? null });
    showProgress((index + 1) / count * 100);
    setStatus(`偵測中 / Detecting ${index + 1}/${count} · ${time.toFixed(1)} s${chosen ? "" : " · 跟丟 / lost"}`);
    if (time === duration) break;
  }
  if (!trackSamples.some((sample) => sample.box)) throw new Error("未找到所選人物 / No person detected at the selected point");
}

function nearestToTap(detections, point) {
  return detections.reduce((best, box) => {
    const distance = Math.hypot(box.x + box.width / 2 - point.x, box.y + box.height / 2 - point.y);
    return !best || distance < best.distance ? { box, distance } : best;
  }, null)?.box;
}

function chooseContinuation(detections, predicted, last, appearance, elapsed) {
  const diagonal = Math.hypot(frame.width, frame.height);
  let best = null;
  for (const box of detections) {
    const centerX = box.x + box.width / 2;
    const centerY = box.y + box.height / 2;
    const distance = Math.hypot(centerX - predicted.x, centerY - predicted.y) / diagonal;
    const displacement = Math.hypot(centerX - last.x - last.width / 2, centerY - last.y - last.height / 2) / diagonal;
    if (distance > Math.min(0.24, 0.08 + elapsed * 0.6)) continue;
    const color = sampleAppearance(box);
    const colorDistance = appearance
      ? Math.hypot(...color.map((value, i) => value - appearance[i])) / (255 * Math.sqrt(3))
      : 0;
    const areaRatio = Math.abs(Math.log((box.width * box.height) / (last.width * last.height)));
    const cost = distance * 2 + colorDistance * 0.45 + Math.min(areaRatio, 2) * 0.08 + displacement * 0.1;
    if (!best || cost < best.cost) best = { box, cost };
  }
  return best?.box;
}

function sampleAppearance(box) {
  const x = Math.max(0, Math.min(frame.width - 1, Math.round(box.x + box.width / 2)));
  const y = Math.max(0, Math.min(frame.height - 1, Math.round(box.y + box.height * 0.55)));
  const side = Math.max(1, Math.round(Math.min(box.width, box.height) * 0.12));
  const left = Math.max(0, x - Math.floor(side / 2));
  const top = Math.max(0, y - Math.floor(side / 2));
  const width = Math.min(side, frame.width - left);
  const height = Math.min(side, frame.height - top);
  workContext.drawImage(video, left, top, width, height, 0, 0, 8, 8);
  const pixels = workContext.getImageData(0, 0, 8, 8).data;
  const mean = [0, 0, 0];
  for (let i = 0; i < pixels.length; i += 4) {
    mean[0] += pixels[i];
    mean[1] += pixels[i + 1];
    mean[2] += pixels[i + 2];
  }
  return mean.map((value) => value / 64);
}

async function detectPeople() {
  const ratio = Math.min(640 / frame.height, 640 / frame.width);
  const width = Math.floor(frame.width * ratio);
  const height = Math.floor(frame.height * ratio);
  workContext.fillStyle = "rgb(114,114,114)";
  workContext.fillRect(0, 0, 640, 640);
  workContext.drawImage(video, 0, 0, width, height);
  const pixels = workContext.getImageData(0, 0, 640, 640).data;
  const input = new Float32Array(3 * 640 * 640);
  const plane = 640 * 640;
  for (let i = 0; i < plane; i += 1) {
    input[i] = pixels[i * 4 + 2];
    input[plane + i] = pixels[i * 4 + 1];
    input[2 * plane + i] = pixels[i * 4];
  }
  const ort = window.ort;
  const tensor = new ort.Tensor("float32", input, [1, 3, 640, 640]);
  const output = await modelSession.run({ [modelSession.inputNames[0]]: tensor });
  return decodeYolox(output[modelSession.outputNames[0]].data, frame.width, frame.height);
}

async function seekVideo(time) {
  if (Math.abs(video.currentTime - time) < 0.0005) {
    await waitForVideoFrame();
    return;
  }
  const ready = once(video, "seeked");
  video.currentTime = time;
  await ready;
}

function waitForVideoFrame() {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

$("play").addEventListener("click", async () => {
  if (video.paused) {
    try {
      await video.play();
      $("play").textContent = "暫停 / Pause";
      renderPreview();
    } catch (error) {
      setStatus(`無法播放 / Playback failed: ${error.message}`);
    }
  } else {
    video.pause();
    $("play").textContent = "播放 / Play";
  }
});

$("seek").addEventListener("input", async () => {
  if (!Number.isFinite(video.duration)) return;
  const time = Number($("seek").value) / 1000 * video.duration;
  try {
    await seekVideo(time);
    renderPreview();
  } catch (error) {
    setStatus(`無法定位影片 / Seek failed: ${error.message}`);
  }
});

video.addEventListener("timeupdate", () => {
  if (Number.isFinite(video.duration)) $("seek").value = String(video.currentTime / video.duration * 1000);
  $("clock").textContent = formatTime(video.currentTime);
});
video.addEventListener("pause", () => {
  $("play").textContent = "播放 / Play";
  if (renderHandle !== null) cancelAnimationFrame(renderHandle);
  renderHandle = null;
  renderPreview();
});
video.addEventListener("play", () => renderPreview());

function renderPreview() {
  if (!frame) return;
  if (cropPlan && cropSize) {
    const center = cropAt(cropPlan, video.currentTime, frame);
    const left = clamp(center.x - cropSize.width / 2, 0, frame.width - cropSize.width);
    const top = clamp(center.y - cropSize.height / 2, 0, frame.height - cropSize.height);
    outputContext.drawImage(video, left, top, cropSize.width, cropSize.height, 0, 0, outputCanvas.width, outputCanvas.height);
    const sample = trackSamples.reduce((closest, current) => Math.abs(current.time - video.currentTime) < Math.abs(closest.time - video.currentTime) ? current : closest, trackSamples[0]);
    if (sample && !sample.box && Math.abs(sample.time - video.currentTime) < 0.12) {
      outputContext.fillStyle = "rgba(110, 30, 30, .8)";
      outputContext.fillRect(8, 8, 132, 32);
      outputContext.fillStyle = "#fff";
      outputContext.font = "16px system-ui";
      outputContext.fillText("TRACK LOST · 跟丟", 16, 30);
    }
  } else {
    outputContext.fillStyle = "#090d12";
    outputContext.fillRect(0, 0, outputCanvas.width, outputCanvas.height);
    outputContext.fillStyle = "#aab7ca";
    outputContext.textAlign = "center";
    outputContext.fillText("追蹤後預覽 / Preview after tracking", outputCanvas.width / 2, outputCanvas.height / 2);
  }
  drawSourceFrame();
  if (!video.paused && !video.ended) renderHandle = requestAnimationFrame(renderPreview);
  else renderHandle = null;
}

$("export").addEventListener("click", exportVideo);

async function exportVideo() {
  if (!window.MediaRecorder || typeof MediaRecorder.isTypeSupported !== "function") {
    setStatus("此瀏覽器不支援 MediaRecorder 匯出。/ MediaRecorder export is unsupported in this browser.");
    return;
  }
  const supported = [
    "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
    "video/mp4",
    "video/webm;codecs=vp9,opus",
    "video/webm;codecs=vp8,opus",
    "video/webm",
  ].find((type) => MediaRecorder.isTypeSupported(type));
  if (!supported) {
    setStatus("此瀏覽器不支援 MediaRecorder 匯出。/ MediaRecorder export is unsupported in this browser.");
    return;
  }
  if (!outputCanvas.captureStream) {
    setStatus("此瀏覽器不支援 Canvas captureStream。/ Canvas captureStream is unsupported.");
    return;
  }
  $("export").disabled = true;
  let canvasStream;
  let recorder;
  try {
    const audio = await prepareAudio();
    canvasStream = outputCanvas.captureStream(30);
    const tracks = [...canvasStream.getVideoTracks(), ...(audio.stream?.getAudioTracks() ?? [])];
    const stream = new MediaStream(tracks);
    recorder = new MediaRecorder(stream, { mimeType: supported });
    const chunks = [];
    recorder.addEventListener("dataavailable", (event) => {
      if (event.data.size) chunks.push(event.data);
    });
    const stopped = once(recorder, "stop");
    video.pause();
    await seekVideo(0);
    if (audio.context) await audio.context.resume();
    recorder.start(1000);
    const ended = once(video, "ended");
    await video.play();
    renderPreview();
    setStatus(`匯出中 / Recording ${supported.split(";")[0]}${audio.hasAudio ? " · Web Audio 路由已建立 / audio route active" : " · 無聲 / silent"}`);
    await ended;
    if (recorder.state !== "inactive") recorder.stop();
    await stopped;
    video.pause();
    const mimeType = supported.split(";")[0];
    const blob = new Blob(chunks, { type: mimeType });
    const extension = mimeType === "video/mp4" ? "mp4" : "webm";
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `person-track-crop.${extension}`;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
    setStatus(`匯出完成 / Export complete: ${extension.toUpperCase()}, ${audio.hasAudio ? "Web Audio 音訊路由已建立 / audio route active" : "無聲 / silent"}.`);
  } catch (error) {
    if (recorder && recorder.state !== "inactive") recorder.stop();
    video.pause();
    setStatus(`匯出失敗 / Export failed: ${error.message}`);
  } finally {
    canvasStream?.getTracks().forEach((track) => track.stop());
    $("export").disabled = false;
  }
}

async function prepareAudio() {
  try {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) throw new Error("Web Audio unavailable");
    if (!audioContext) {
      audioContext = new AudioContextClass();
      mediaElementSource = audioContext.createMediaElementSource(video);
      audioDestination = audioContext.createMediaStreamDestination();
      mediaElementSource.connect(audioDestination);
      mediaElementSource.connect(audioContext.destination);
    }
    return {
      context: audioContext,
      stream: audioDestination.stream,
      hasAudio: audioDestination.stream.getAudioTracks().length > 0,
    };
  } catch (error) {
    return { context: null, stream: null, hasAudio: false, error };
  }
}

function once(target, eventName) {
  return new Promise((resolve, reject) => {
    const onEvent = (event) => {
      cleanup();
      resolve(event);
    };
    const onError = () => {
      cleanup();
      reject(target.error ?? new Error(`${eventName} event failed`));
    };
    const cleanup = () => {
      target.removeEventListener(eventName, onEvent);
      target.removeEventListener("error", onError);
    };
    target.addEventListener(eventName, onEvent, { once: true });
    target.addEventListener("error", onError, { once: true });
  });
}

function formatTime(seconds) {
  const value = Number.isFinite(seconds) ? Math.max(0, Math.floor(seconds)) : 0;
  return `${String(Math.floor(value / 60)).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`;
}

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}
