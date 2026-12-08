// Banglish Keys: in-browser model engine (used when the page is hosted as a static website).
// It is a line-by-line port of backend/core.py: same cleaning, normalization, WordPiece tokenizer,
// whole-word prediction and exact Shapley (SHAP) values. The model runs with ONNX Runtime Web (WebAssembly).
(function () {
  "use strict";

  // ---------------- cleaning (notebook section 3) ----------------
  const URL_RE = /https?:\/\/\S+|www\.\S+/g;
  const MENTION_RE = /[@#][\p{L}\p{N}_]+/gu;
  const NON_LETTER_RE = /[^a-z\s]/g;
  const SPACE_RE = /\s+/g;
  const REPEAT_RE = /([a-z])\1{2,}/g;

  function cleanText(text) {
    let t = text.toLowerCase();
    t = t.replace(URL_RE, " ").replace(MENTION_RE, " ");
    t = t.replace(/'/g, "").replace(/’/g, "");
    t = t.replace(NON_LETTER_RE, " ");
    return t.replace(SPACE_RE, " ").trim();
  }

  class Normalizer {
    constructor(d) {
      this.enabled = d.use_normalization;
      this.normDict = d.norm_dict;
      this.dictMap = d.dict_map;
      this.protected = new Set(d.protected_words);
      this.rules = d.phonetic_rules.map(function (r) { return [new RegExp(r[0], "g"), r[1]]; });
      this.cache = new Map(Object.entries(d.known_words || {}));
    }
    hand(w) {
      w = w.replace(REPEAT_RE, "$1");
      if (Object.prototype.hasOwnProperty.call(this.normDict, w)) return this.normDict[w];
      if (this.protected.has(w)) return w;
      for (const [pat, rep] of this.rules) w = w.replace(pat, rep);
      return Object.prototype.hasOwnProperty.call(this.normDict, w) ? this.normDict[w] : w;
    }
    word(w) {
      if (!this.enabled) return w;
      if (!this.cache.has(w)) {
        const h = this.hand(w);
        this.cache.set(w, Object.prototype.hasOwnProperty.call(this.dictMap, h) ? this.dictMap[h] : h);
      }
      return this.cache.get(w);
    }
    sentence(s) { return s.split(" ").filter(Boolean).map((w) => this.word(w)).join(" "); }
  }

  function softmaxRow(data, off, V, out) {
    let mx = -Infinity;
    for (let i = 0; i < V; i++) if (data[off + i] > mx) mx = data[off + i];
    let sum = 0;
    for (let i = 0; i < V; i++) { const e = Math.exp(data[off + i] - mx); out[i] = e; sum += e; }
    for (let i = 0; i < V; i++) out[i] /= sum;
    return out;
  }

  function topN(p, ids, n) {
    const out = [];
    let minv = -1;
    for (let k = 0; k < ids.length; k++) {
      const i = ids[k], v = p[i];
      if (out.length < n) {
        out.push([v, i]);
        if (out.length === n) { out.sort((a, b) => b[0] - a[0]); minv = out[n - 1][0]; }
      } else if (v > minv) {
        let j = n - 1;
        out[j] = [v, i];
        while (j > 0 && out[j - 1][0] < v) { const t = out[j - 1]; out[j - 1] = out[j]; out[j] = t; j--; }
        minv = out[n - 1][0];
      }
    }
    if (out.length < n) out.sort((a, b) => b[0] - a[0]);
    return out;
  }

  class Engine {
    async load(base, onProgress) {
      base = base || "";
      const [cfg, voc, norm] = await Promise.all(["config.json", "vocab.json", "normalization.json"].map(
        (f) => fetch(base + f).then((r) => { if (!r.ok) throw new Error(f + " not found"); return r.json(); })));
      this.config = cfg;
      this.maxCtx = cfg.max_context_tokens || 62;
      this.T = cfg.temperature || 1.0;                        // temperature scaling (notebook 13.2d)
      this.never = new Set(cfg.never_suggest || ["unk"]);     // never suggested (dataset <UNK> placeholder)
      this.normalizer = new Normalizer(norm);
      this.V = voc.vocab_size;
      this.vocab = new Map(Object.entries(voc.vocab));
      this.idToTok = new Array(this.V);
      for (const [t, i] of this.vocab) this.idToTok[i] = t;
      this.UNK = this.vocab.get(voc.unk_token);
      this.CLS = voc.cls_id; this.SEP = voc.sep_id; this.MASK = voc.mask_id; this.PAD = voc.pad_id;
      const cand = [], cont = [];
      for (let i = 0; i < this.V; i++) {
        const t = this.idToTok[i];
        if (!t) continue;
        if (/^[a-z]+$/.test(t)) { if (!this.never.has(t)) cand.push(i); }
        else if (/^##[a-z]+$/.test(t)) cont.push(i);
      }
      this.candIds = Int32Array.from(cand);
      this.contIds = Int32Array.from(cont);
      this.wordCache = new Map();
      this.rankCache = new Map();
      this.buf = new Float32Array(this.V);

      await loadScript(base + "ort/ort.wasm.min.js");
      const ort = window.ort;
      ort.env.wasm.wasmPaths = new URL(base + "ort/", location.href).href;
      ort.env.wasm.numThreads = (window.crossOriginIsolated && navigator.hardwareConcurrency) ? Math.min(4, navigator.hardwareConcurrency) : 1;
      const bytes = await fetchWithProgress(base + "model.onnx", onProgress);
      this.session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      this.ort = ort;
      return this;
    }

    // ---------- tokenizer (WordPiece, same as the BERT tokenizer for a-z words) ----------
    wordIds(w) {
      if (this.wordCache.has(w)) return this.wordCache.get(w);
      const out = [];
      if (w.length > 100) { out.push(this.UNK); }
      else {
        let start = 0;
        while (start < w.length) {
          let end = w.length, cur = null;
          while (start < end) {
            let sub = w.slice(start, end);
            if (start > 0) sub = "##" + sub;
            if (this.vocab.has(sub)) { cur = this.vocab.get(sub); break; }
            end--;
          }
          if (cur === null) { out.length = 0; out.push(this.UNK); break; }
          out.push(cur);
          start = end;
        }
      }
      this.wordCache.set(w, out);
      return out;
    }
    prepare(text) { return this.normalizer.sentence(cleanText(text)).split(" ").filter(Boolean); }
    contextIds(words) {
      const ids = [];
      for (const w of words) for (const i of this.wordIds(w)) ids.push(i);
      return ids.slice(-this.maxCtx);
    }

    async maskLogits(ctxList) {
      const B = ctxList.length;
      let L = 0;
      for (const c of ctxList) L = Math.max(L, c.length);
      L += 3;
      const ids = new BigInt64Array(B * L).fill(BigInt(this.PAD));
      const att = new BigInt64Array(B * L);
      const pos = new BigInt64Array(B);
      ctxList.forEach((c, b) => {
        const o = b * L, n = c.length;
        ids[o] = BigInt(this.CLS);
        for (let j = 0; j < n; j++) ids[o + 1 + j] = BigInt(c[j]);
        ids[o + n + 1] = BigInt(this.MASK);
        ids[o + n + 2] = BigInt(this.SEP);
        for (let j = 0; j < n + 3; j++) att[o + j] = 1n;
        pos[b] = BigInt(n + 1);
      });
      const T = this.ort.Tensor;
      const res = await this.session.run({
        input_ids: new T("int64", ids, [B, L]), attention_mask: new T("int64", att, [B, L]), mask_pos: new T("int64", pos, [B]),
      });
      const d = res.logits.data;   // Float32Array, B x V
      if (this.T !== 1) for (let i = 0; i < d.length; i++) d[i] /= this.T;
      return d;
    }

    piecesToWord(pieces) {
      return pieces.map((p, i) => { const t = this.idToTok[p]; return i > 0 && t.startsWith("##") ? t.slice(2) : t; }).join("");
    }

    // same algorithm as predict_next_words in the notebook
    async predictIds(ctx, k, nFirst, maxPieces) {
      k = k || 5; nFirst = nFirst || 10; maxPieces = maxPieces || 5;
      const V = this.V;
      const first = await this.maskLogits([ctx]);
      const p0 = softmaxRow(first, 0, V, this.buf);
      const seqs = topN(p0, this.candIds, nFirst).map(([v, i]) => ({ pieces: [i], score: Math.log(Math.max(v, 1e-12)), done: false }));
      for (let step = 0; step < maxPieces; step++) {
        const active = seqs.filter((q) => !q.done);
        if (!active.length) break;
        const logits = await this.maskLogits(active.map((q) => ctx.concat(q.pieces).slice(-this.maxCtx)));
        active.forEach((q, r) => {
          const p = softmaxRow(logits, r * V, V, this.buf);
          let contSum = 0, bestP = -1, bestId = -1;
          for (let k2 = 0; k2 < this.contIds.length; k2++) {
            const v = p[this.contIds[k2]];
            contSum += v;
            if (v > bestP) { bestP = v; bestId = this.contIds[k2]; }
          }
          const pEnd = Math.max(1 - contSum, 1e-12);
          if (pEnd >= bestP || step === maxPieces - 1) { q.score += Math.log(pEnd); q.done = true; }
          else { q.pieces.push(bestId); q.score += Math.log(Math.max(bestP, 1e-12)); }
        });
      }
      const cand = new Map();
      for (const q of seqs) {
        const w = this.piecesToWord(q.pieces);
        if (this.never.has(w)) continue;
        if (!cand.has(w) || cand.get(w) < q.score) cand.set(w, q.score);
      }
      return Array.from(cand.entries()).sort((a, b) => b[1] - a[1]).slice(0, k).map(([w, s]) => [w, Math.exp(s)]);
    }

    async suggest(text, k) {
      k = k || 5;
      const t0 = performance.now();
      const raw = text || "";
      const typing = raw.length > 0 && !/\s$/.test(raw);
      const tokens = raw.split(/\s+/).filter(Boolean);
      const prefix = typing && tokens.length ? cleanText(tokens[tokens.length - 1]).replace(/ /g, "") : "";
      const before = typing ? tokens.slice(0, -1).join(" ") : raw;
      const words = this.prepare(before);
      const ctx = this.contextIds(words);
      let sugg;
      if (prefix) {
        const key = words.join(" ");
        if (!this.rankCache.has(key)) {
          if (this.rankCache.size > 200) this.rankCache.clear();
          this.rankCache.set(key, await this.predictIds(ctx, 60, 60));
        }
        sugg = this.rankCache.get(key).filter(([w]) => w.startsWith(prefix) && w !== prefix).slice(0, k);
      } else {
        sugg = await this.predictIds(ctx, k, 10);
      }
      return { context: words, prefix: prefix, suggestions: sugg.map(([w, p]) => ({ word: w, prob: p })),
        latency_ms: Math.round(performance.now() - t0) };
    }

    async explain(text, maxWords) {
      maxWords = maxWords || 6;
      const t0 = performance.now();
      const words = this.prepare(text).slice(-maxWords);
      if (!words.length) return { words: [], target: null, contributions: [] };
      const top = await this.predictIds(this.contextIds(words), 1, 10);
      const target = top[0][0];
      const tid = this.wordIds(target)[0];
      const n = words.length, M = 1 << n;
      const ctxs = [];
      for (let m = 0; m < M; m++) ctxs.push(this.contextIds(words.filter((_, j) => (m >> j) & 1)));
      const v = new Float64Array(M);
      for (let s = 0; s < M; s += 64) {
        const part = ctxs.slice(s, s + 64);
        const logits = await this.maskLogits(part);
        part.forEach((_, r) => { v[s + r] = softmaxRow(logits, r * this.V, this.V, this.buf)[tid]; });
      }
      const fact = [1];
      for (let i = 1; i <= n; i++) fact.push(fact[i - 1] * i);
      const phi = new Float64Array(n);
      for (let m = 0; m < M; m++) {
        let s = 0;
        for (let i = 0; i < n; i++) if ((m >> i) & 1) s++;
        for (let i = 0; i < n; i++) {
          if (!((m >> i) & 1)) phi[i] += fact[s] * fact[n - s - 1] / fact[n] * (v[m | (1 << i)] - v[m]);
        }
      }
      return { words: words, target: target, p_full: v[M - 1], p_empty: v[0],
        contributions: words.map((w, i) => ({ word: w, value: phi[i] })), latency_ms: Math.round(performance.now() - t0) };
    }

    info() {
      return { run_name: this.config.run_name, setting: this.config.setting, device: "your browser",
        test_metrics: this.config.test_metrics || {} };
    }
  }

  function loadScript(src) {
    return new Promise(function (resolve, reject) {
      if (window.ort) return resolve();
      const s = document.createElement("script");
      s.src = src; s.onload = resolve; s.onerror = function () { reject(new Error("could not load " + src)); };
      document.head.appendChild(s);
    });
  }

  async function fetchWithProgress(url, onProgress) {
    const r = await fetch(url);
    if (!r.ok) throw new Error("model.onnx not found");
    const total = Number(r.headers.get("content-length")) || 0;
    if (!r.body || !total) return new Uint8Array(await r.arrayBuffer());
    const reader = r.body.getReader();
    const out = new Uint8Array(total);
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (got + value.length > out.length) {   // content-length was for a compressed transfer: fall back
        const bigger = new Uint8Array(Math.max(out.length * 2, got + value.length));
        bigger.set(out.subarray(0, got));
        return finishGrow(reader, bigger, got, value, onProgress);
      }
      out.set(value, got);
      got += value.length;
      if (onProgress) onProgress(got / total);
    }
    return out.subarray(0, got);
  }
  async function finishGrow(reader, buf, got, value, onProgress) {
    buf.set(value, got); got += value.length;
    for (;;) {
      const { done, value: v } = await reader.read();
      if (done) break;
      if (got + v.length > buf.length) { const b2 = new Uint8Array(buf.length * 2); b2.set(buf.subarray(0, got)); buf = b2; }
      buf.set(v, got); got += v.length;
      if (onProgress) onProgress(null);
    }
    return buf.subarray(0, got);
  }

  window.BanglishEngine = Engine;
  window.BanglishClean = cleanText;
})();
