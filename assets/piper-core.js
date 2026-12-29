"use strict";
/* Piper 中文 TTS 核心：phonemize（espeak cmn）+ ONNX VITS 推理。
   在 Web Worker 和主线程（降级）里共用，依赖外部传入的 ort 与 createPiperPhonemize。 */
var PiperCore = (function () {
  function chunkText(text) {
    var trimmed = String(text || "").replace(/\s+/g, " ").trim();
    if (!trimmed) return [];
    if (trimmed.length <= 160) return [trimmed];
    var parts = trimmed.match(/[^。！？!?；;…]+[。！？!?；;…]*/g) || [trimmed];
    var chunks = [], current = "";
    parts.forEach(function (part) {
      if ((current + part).length > 160 && current) { chunks.push(current); current = ""; }
      while (part.length > 160) { chunks.push(part.slice(0, 160)); part = part.slice(160); }
      current += part;
    });
    if (current.trim()) chunks.push(current);
    return chunks.filter(function (c) { return c.trim(); });
  }

  function create(opts) {
    var ort = opts.ort;
    var createPiperPhonemize = opts.createPiperPhonemize;
    var config = opts.config;
    var session = null;
    /* 音素模块只创建一次并复用：每句重建模块要重新实例化 WASM 并把
       18MB espeak 数据拷贝/解包进内存，手机上是明显的卡顿与内存抖动来源。
       实测同一模块可反复 callMain；若某次调用异常，丢弃模块下次重建。 */
    var phonemizeModule = null;
    var phonemizePrints = [];

    function getPhonemizeModule() {
      if (phonemizeModule) return phonemizeModule;
      var moduleOpts = {
        print: function (data) { phonemizePrints.push(data); },
        printErr: function () { /* espeak 的提示信息忽略 */ },
        locateFile: function (url) {
          if (url.indexOf(".wasm") >= 0) return opts.phonemizeWasmUrl;
          if (url.indexOf(".data") >= 0) return opts.phonemizeDataUrl;
          return url;
        }
      };
      if (opts.espeakData) {
        /* 不再 slice(0) 拷贝：实测模块不会 detach/改写这块 buffer */
        moduleOpts.getPreloadedPackage = function () { return opts.espeakData; };
      }
      phonemizeModule = createPiperPhonemize(moduleOpts).catch(function (e) {
        phonemizeModule = null;
        throw e;
      });
      return phonemizeModule;
    }

    function phonemize(text) {
      return getPhonemizeModule().then(function (mod) {
        phonemizePrints.length = 0;
        try {
          mod.callMain([
            "-l", (config.espeak && config.espeak.voice) || "cmn",
            "--input", JSON.stringify([{ text: text }]),
            "--espeak_data", "/espeak-ng-data"
          ]);
        } catch (e) {
          phonemizeModule = null; /* 模块状态可能已损坏，下次重建 */
          throw e;
        }
        if (!phonemizePrints.length) {
          phonemizeModule = null;
          throw new Error("音素转换没有输出");
        }
        var ids = JSON.parse(phonemizePrints[0]).phoneme_ids;
        return ids || [];
      });
    }

    function synthChunk(text, lengthScale) {
      return phonemize(text).then(function (ids) {
        if (!ids || ids.length < 3) return new Float32Array(0);
        var inf = config.inference || {};
        var feeds = {
          input: new ort.Tensor("int64", ids, [1, ids.length]),
          input_lengths: new ort.Tensor("int64", [ids.length]),
          scales: new ort.Tensor("float32", [
            inf.noise_scale != null ? inf.noise_scale : 0.667,
            lengthScale || inf.length_scale || 1,
            inf.noise_w != null ? inf.noise_w : 0.8
          ])
        };
        if (config.speaker_id_map && Object.keys(config.speaker_id_map).length) {
          feeds.sid = new ort.Tensor("int64", [0]);
        }
        function disposeFeeds() {
          Object.keys(feeds).forEach(function (k) {
            if (feeds[k] && feeds[k].dispose) {
              try { feeds[k].dispose(); } catch (e) {}
            }
          });
        }
        return session.run(feeds).then(function (res) {
          /* 复制出 PCM 后释放输出 Tensor；输入 Tensor 同样释放。
             不释放的话几百句播放下来 WASM 内存只涨不落，手机上会越播越卡。 */
          var pcm = Float32Array.from(res.output.data);
          if (res.output.dispose) {
            try { res.output.dispose(); } catch (e) {}
          }
          disposeFeeds();
          return pcm;
        }, function (err) {
          disposeFeeds();
          throw err;
        });
      });
    }

    return {
      init: function (modelBuffer) {
        if (ort.env && ort.env.wasm) {
          ort.env.wasm.wasmPaths = opts.ortWasmPaths;
          ort.env.wasm.numThreads = opts.numThreads || 1;
        }
        return Promise.all([
          ort.InferenceSession.create(modelBuffer, { executionProviders: ["wasm"] })
            .then(function (s) { session = s; }),
          getPhonemizeModule() /* 初始化阶段就把音素模块建好，第一句不用等 */
        ]).then(function () {});
      },
      synth: function (text, lengthScale) {
        var t0 = Date.now();
        var chunks = chunkText(text);
        var sampleRate = (config.audio && config.audio.sample_rate) || 22050;
        if (!chunks.length) {
          return Promise.resolve({ pcm: new Float32Array(0), sampleRate: sampleRate, ms: 0 });
        }
        var pcms = [];
        var chain = Promise.resolve();
        chunks.forEach(function (chunk) {
          chain = chain.then(function () {
            return synthChunk(chunk, lengthScale).then(function (pcm) { pcms.push(pcm); });
          });
        });
        return chain.then(function () {
          var total = 0;
          pcms.forEach(function (p) { total += p.length; });
          var merged = new Float32Array(total);
          var offset = 0;
          pcms.forEach(function (p) { merged.set(p, offset); offset += p.length; });
          return { pcm: merged, sampleRate: sampleRate, ms: Date.now() - t0 };
        });
      }
    };
  }

  return { create: create };
})();
