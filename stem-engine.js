/**
 * Batterista Online Stem Engine
 * Local 4-stem separation using HT-Demucs ONNX + ONNX Runtime Web.
 * Audio is processed in the browser; it is never uploaded to a separation server.
 *
 * Model: StemSplitio/htdemucs-onnx (MIT)
 * Runtime/demo approach: StemSplit/demucs-onnx (MIT)
 */
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/esm/ort.min.js";

// The ESM bundle lives in /dist/esm, while the matching WASM binaries live in /dist.
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/";

const MODEL_URL = "https://huggingface.co/StemSplitio/htdemucs-onnx/resolve/main/htdemucs_fp16weights.onnx";
const MODEL_KEY = "htdemucs_fp16weights_v1";
const DB_NAME = "bo-stem-models";
const DB_VERSION = 1;
const SAMPLE_RATE = 44100;
const SEGMENT_SECONDS = 7.8;
const N_SAMPLES = Math.round(SEGMENT_SECONDS * SAMPLE_RATE);
const OVERLAP = Math.floor(N_SAMPLES / 4);
const STRIDE = N_SAMPLES - OVERLAP;
const STEM_NAMES = ["drums", "bass", "other", "vocals"];

let sessionPromise = null;

function openModelDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => req.result.createObjectStore("models");
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function readCachedModel() {
  try {
    const db = await openModelDB();
    return await new Promise(resolve => {
      const req = db.transaction("models", "readonly").objectStore("models").get(MODEL_KEY);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => resolve(null);
    });
  } catch (_) {
    return null;
  }
}

async function cacheModel(buffer) {
  try {
    const db = await openModelDB();
    await new Promise((resolve, reject) => {
      const tx = db.transaction("models", "readwrite");
      tx.objectStore("models").put(buffer, MODEL_KEY);
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  } catch (err) {
    console.warn("Model cache unavailable; it will be downloaded again next time.", err);
  }
}

async function downloadModel(onProgress) {
  const response = await fetch(MODEL_URL, { mode: "cors" });
  if (!response.ok) throw new Error("Download modello non riuscito (HTTP " + response.status + "). Riprova.");
  if (!response.body) {
    const buffer = await response.arrayBuffer();
    onProgress?.({ stage: "download", percent: 100 });
    return buffer;
  }
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    onProgress?.({
      stage: "download",
      percent: total ? Math.min(100, Math.round(received / total * 100)) : null,
      received,
      total
    });
  }
  const joined = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    joined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return joined.buffer;
}

async function getSession(onProgress) {
  if (sessionPromise) return sessionPromise;
  sessionPromise = (async () => {
    ort.env.wasm.numThreads = window.crossOriginIsolated
      ? Math.max(1, Math.min(navigator.hardwareConcurrency || 2, 4))
      : 1;

    let model = await readCachedModel();
    if (model) {
      onProgress?.({ stage: "cached" });
    } else {
      onProgress?.({ stage: "download", percent: 0 });
      model = await downloadModel(onProgress);
      await cacheModel(model.slice(0));
    }

    onProgress?.({ stage: "initializing" });
    return await ort.InferenceSession.create(model, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all"
    });
  })().catch(err => {
    sessionPromise = null;
    throw err;
  });
  return sessionPromise;
}

async function decodeAt44100(file) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx({ sampleRate: SAMPLE_RATE });
  try {
    const decoded = await ctx.decodeAudioData(await file.arrayBuffer());
    if (decoded.sampleRate === SAMPLE_RATE) return decoded;

    const Offline = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const length = Math.ceil(decoded.duration * SAMPLE_RATE);
    const offline = new Offline(decoded.numberOfChannels, length, SAMPLE_RATE);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start(0);
    return await offline.startRendering();
  } finally {
    await ctx.close().catch(() => {});
  }
}

function makeWindow() {
  const windowData = new Float32Array(N_SAMPLES);
  windowData.fill(1);
  for (let i = 0; i < OVERLAP; i++) {
    const value = i / OVERLAP;
    windowData[i] = value;
    windowData[N_SAMPLES - 1 - i] = value;
  }
  return windowData;
}

async function separateBuffer(audioBuffer, onProgress) {
  const total = audioBuffer.length;
  const channels = [
    audioBuffer.getChannelData(0),
    audioBuffer.numberOfChannels > 1
      ? audioBuffer.getChannelData(1)
      : audioBuffer.getChannelData(0)
  ];
  const chunkCount = Math.max(1, Math.ceil(total / STRIDE));
  const output = STEM_NAMES.map(() => [
    new Float32Array(total),
    new Float32Array(total)
  ]);
  const weights = new Float32Array(total);
  const windowData = makeWindow();
  const chunkData = new Float32Array(2 * N_SAMPLES);
  const session = await getSession(onProgress);

  for (let chunk = 0; chunk < chunkCount; chunk++) {
    const start = chunk * STRIDE;
    const end = Math.min(start + N_SAMPLES, total);
    const validLength = end - start;
    chunkData.fill(0);

    for (let channel = 0; channel < 2; channel++) {
      chunkData.set(
        channels[channel].subarray(start, end),
        channel * N_SAMPLES
      );
    }

    onProgress?.({
      stage: "separation",
      current: chunk + 1,
      total: chunkCount,
      percent: Math.round((chunk / chunkCount) * 100)
    });

    const input = new ort.Tensor("float32", chunkData, [1, 2, N_SAMPLES]);
    const result = await session.run({ mix: input });
    const data = result.stems.data;

    for (let stem = 0; stem < 4; stem++) {
      for (let channel = 0; channel < 2; channel++) {
        const sourceOffset = (stem * 2 + channel) * N_SAMPLES;
        const destination = output[stem][channel];
        for (let i = 0; i < validLength; i++) {
          let weight = windowData[i];
          if (chunk === 0 && i < OVERLAP) weight = 1;
          if (chunk === chunkCount - 1 && i >= N_SAMPLES - OVERLAP) weight = 1;
          destination[start + i] += data[sourceOffset + i] * weight;
        }
      }
    }

    for (let i = 0; i < validLength; i++) {
      let weight = windowData[i];
      if (chunk === 0 && i < OVERLAP) weight = 1;
      if (chunk === chunkCount - 1 && i >= N_SAMPLES - OVERLAP) weight = 1;
      weights[start + i] += weight;
    }

    onProgress?.({
      stage: "separation",
      current: chunk + 1,
      total: chunkCount,
      percent: Math.round(((chunk + 1) / chunkCount) * 100)
    });
    await new Promise(resolve => setTimeout(resolve, 0));
  }

  const context = new (window.AudioContext || window.webkitAudioContext)({
    sampleRate: SAMPLE_RATE
  });
  try {
    const buffers = {};
    for (let stem = 0; stem < STEM_NAMES.length; stem++) {
      const audio = context.createBuffer(2, total, SAMPLE_RATE);
      for (let channel = 0; channel < 2; channel++) {
        const target = audio.getChannelData(channel);
        const source = output[stem][channel];
        for (let i = 0; i < total; i++) {
          target[i] = source[i] / Math.max(weights[i], 1e-8);
        }
      }
      buffers[STEM_NAMES[stem]] = audio;
    }
    return buffers;
  } finally {
    await context.close().catch(() => {});
  }
}

export async function separate(file, onProgress) {
  onProgress?.({ stage: "decode" });
  const audio = await decodeAt44100(file);
  onProgress?.({ stage: "separation-start" });
  return await separateBuffer(audio, onProgress);
}
