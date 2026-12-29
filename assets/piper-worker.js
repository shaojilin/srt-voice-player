"use strict";
/* Piper 合成 Worker：引擎 JS 从公开 CDN 加载（多镜像兜底），模型与 espeak
   数据由主线程下载/读缓存后以 ArrayBuffer 传入。合成请求串行排队且有上限，
   超出上限丢弃最旧的未开始请求，避免队列堆积导致长时间无响应。 */
function importFirst(urls) {
  var lastErr = null;
  for (var i = 0; i < urls.length; i++) {
    try { importScripts(urls[i]); return; }
    catch (e) { lastErr = e; }
  }
  throw lastErr || new Error("运行库加载失败");
}
/* 主线程重试初始化时用 ?cdn=1 换一组源打头：importScripts 卡住时
   没有超时可言，只能靠主线程终止 Worker 后换源重来 */
var cdnOffset = 0;
try {
  var cdnMatch = /[?&]cdn=(\d+)/.exec(self.location.search || "");
  if (cdnMatch) cdnOffset = parseInt(cdnMatch[1], 10) || 0;
} catch (e) {}
function rotated(urls) {
  var k = ((cdnOffset % urls.length) + urls.length) % urls.length;
  return urls.slice(k).concat(urls.slice(0, k));
}
importFirst(rotated([
  "https://cdnjs.cloudflare.com/ajax/libs/onnxruntime-web/1.18.0/ort.wasm.min.js",
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/ort.wasm.min.js",
  "https://fastly.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/ort.wasm.min.js"
]));
importFirst(rotated([
  "https://cdn.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/piper_phonemize.js",
  "https://fastly.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/piper_phonemize.js",
  "https://gcore.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/piper_phonemize.js"
]));
importScripts("piper-core.js");

var engine = null;
var queue = [];
var busy = false;
var MAX_QUEUE = 6;

function pump() {
  if (busy || !engine) return;
  var job = queue.shift();
  if (!job) return;
  busy = true;
  engine.synth(job.text, job.lengthScale).then(function (res) {
    busy = false;
    self.postMessage(
      { type: "audio", id: job.id, pcm: res.pcm, sampleRate: res.sampleRate, ms: res.ms },
      [res.pcm.buffer]
    );
    pump();
  }).catch(function (err) {
    busy = false;
    self.postMessage({ type: "error", id: job.id, message: String((err && err.message) || err) });
    pump();
  });
}

self.onmessage = function (e) {
  var msg = e.data || {};
  if (msg.type === "init") {
    try {
      engine = PiperCore.create({
        ort: self.ort,
        createPiperPhonemize: self.createPiperPhonemize,
        config: msg.config,
        espeakData: msg.espeakData,
        phonemizeWasmUrl: msg.phonemizeWasmUrl,
        phonemizeDataUrl: msg.phonemizeDataUrl,
        ortWasmPaths: msg.ortWasmPaths,
        numThreads: msg.numThreads
      });
    } catch (err) {
      self.postMessage({ type: "init-error", message: String((err && err.message) || err) });
      return;
    }
    engine.init(msg.modelBuffer).then(function () {
      self.postMessage({ type: "ready" });
      pump();
    }).catch(function (err) {
      self.postMessage({ type: "init-error", message: String((err && err.message) || err) });
    });
  } else if (msg.type === "synth") {
    queue.push(msg);
    while (queue.length > MAX_QUEUE) {
      var dropped = queue.shift();
      self.postMessage({ type: "dropped", id: dropped.id });
    }
    pump();
  } else if (msg.type === "clear") {
    var cleared = queue;
    queue = [];
    cleared.forEach(function (job) {
      self.postMessage({ type: "dropped", id: job.id });
    });
  }
};
