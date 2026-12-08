// Banglish Keys: frontend logic.
// Talks to the backend (/api/predict, /api/explain). If the backend is not running, it switches to a small demo mode.
(function () {
  "use strict";

  const API = window.BANGLISH_API || "";          // same origin as the page (served by server.py)
  const msg = document.getElementById("msg");
  const bar = document.getElementById("bar");
  const top5El = document.getElementById("top5");
  const shapEl = document.getElementById("shap");
  const shapNote = document.getElementById("shap-note");
  const whyWord = document.getElementById("why-word");
  const confEl = document.getElementById("conf");
  const confBar = document.getElementById("conf-bar");
  const latencyEl = document.getElementById("latency");
  const statusEl = document.getElementById("status");
  const sentEl = document.getElementById("sent");
  const kssEl = document.getElementById("kss");
  const acceptedEl = document.getElementById("accepted");
  const modelInfoEl = document.getElementById("model-info");
  const keyboardEl = document.getElementById("keyboard");

  let demo = false;
  let mode = "loading";            // "server" (python backend), "browser" (model runs in this page), "demo"
  let engine = null;
  let suggestions = [];
  let predictSeq = 0, explainSeq = 0;
  let predictTimer = null, explainTimer = null;
  let lastExplainText = null;
  const stats = { keys: 0, produced: 0, accepted: 0 };

  // ---------------- on-screen keyboard ----------------
  const ICON_BACK = '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9l-6-7z"/><path d="M12 9.5l5 5M17 9.5l-5 5"/></svg>';
  const ICON_ENTER = '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 12h15M13 6l6 6-6 6"/></svg>';
  const ROWS = [
    { pad: 0, keys: "qwertyuiop".split("") },
    { pad: 16, keys: "asdfghjkl".split("") },
    { pad: 0, keys: "zxcvbnm".split("").concat(["Backspace"]) },
    { pad: 0, keys: [",", " ", ".", "Enter"] },
  ];
  const KEY_EL = {};

  function buildKeyboard() {
    ROWS.forEach(function (r) {
      const row = document.createElement("div");
      row.className = "krow";
      row.style.padding = "0 " + r.pad + "px";
      r.keys.forEach(function (k) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "key";
        b.dataset.key = k;
        if (k === "Backspace") { b.classList.add("special", "wide"); b.innerHTML = ICON_BACK; b.setAttribute("aria-label", "Backspace"); }
        else if (k === "Enter") { b.classList.add("enter", "wide"); b.innerHTML = ICON_ENTER; b.setAttribute("aria-label", "Send message"); }
        else if (k === " ") { b.classList.add("space"); b.textContent = "space"; b.setAttribute("aria-label", "Space"); }
        else if (k === "," || k === ".") { b.classList.add("special", "mid"); b.textContent = k; }
        else { b.textContent = k; }
        b.addEventListener("mousedown", function (e) { e.preventDefault(); });   // keep the cursor in the text box
        b.addEventListener("click", function () { flash(k); pressVirtual(k); });
        row.appendChild(b);
        KEY_EL[k] = b;
      });
      keyboardEl.appendChild(row);
    });
  }

  function keyFor(e) {
    if (e.key === "Backspace" || e.key === "Enter") return e.key;
    if (e.key === " " || e.code === "Space") return " ";
    const k = (e.key || "").toLowerCase();
    return KEY_EL[k] ? k : null;
  }
  function flash(k) {
    const el = KEY_EL[k];
    if (!el) return;
    el.classList.add("pressed");
    setTimeout(function () { el.classList.remove("pressed"); }, 140);
  }

  // physical keyboard -> light up the same key on screen
  document.addEventListener("keydown", function (e) {
    const k = keyFor(e);
    if (k && KEY_EL[k] && !e.ctrlKey && !e.metaKey && !e.altKey) KEY_EL[k].classList.add("pressed");
  });
  document.addEventListener("keyup", function (e) {
    const k = keyFor(e);
    if (k && KEY_EL[k]) KEY_EL[k].classList.remove("pressed");
  });
  window.addEventListener("blur", function () {
    Object.values(KEY_EL).forEach(function (el) { el.classList.remove("pressed"); });
  });

  function insertAtCursor(text) {
    msg.focus();
    const s = msg.selectionStart, e = msg.selectionEnd;
    msg.setRangeText(text, s, e, "end");
    onTextChanged();
  }
  function pressVirtual(k) {
    if (k === "Enter") { send(); return; }
    stats.keys += 1;
    if (k === "Backspace") {
      msg.focus();
      const s = msg.selectionStart, e = msg.selectionEnd;
      if (s !== e) msg.setRangeText("", s, e, "end");
      else if (s > 0) msg.setRangeText("", s - 1, s, "end");
      onTextChanged();
      return;
    }
    stats.produced += 1;
    insertAtCursor(k);
  }

  // typing in the text box
  msg.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); return; }
    if (e.key === "Tab" && !e.shiftKey && suggestions.length) { e.preventDefault(); accept(suggestions[0].word); return; }
  });
  msg.addEventListener("input", function (e) {
    if (e.inputType && e.inputType.indexOf("insert") === 0 && e.inputType !== "insertFromPaste") {
      stats.keys += 1; stats.produced += (e.data || " ").length;
    } else if (e.inputType && e.inputType.indexOf("delete") === 0) {
      stats.keys += 1;
    }
    onTextChanged();
  });
  msg.addEventListener("click", schedulePredict);

  function beforeCursor() { return msg.value.slice(0, msg.selectionStart); }

  function accept(word) {
    const before = beforeCursor();
    const m = before.match(/(\S*)$/);
    const partial = m ? m[1] : "";
    const start = msg.selectionStart - partial.length;
    msg.focus();
    msg.setRangeText(word + " ", start, msg.selectionEnd, "end");
    stats.keys += 1;
    stats.produced += word.length + 1 - partial.length;
    stats.accepted += 1;
    onTextChanged();
  }

  function send() {
    const text = msg.value.trim();
    if (!text) return;
    const b = document.createElement("div");
    b.className = "bubble";
    b.textContent = text;
    sentEl.appendChild(b);
    while (sentEl.children.length > 3) sentEl.removeChild(sentEl.firstChild);
    msg.value = "";
    flash("Enter");
    onTextChanged();
  }

  function onTextChanged() {
    updateStats();
    schedulePredict();
  }
  function updateStats() {
    const kss = stats.produced > 0 ? Math.max(0, 1 - stats.keys / stats.produced) : 0;
    kssEl.textContent = Math.round(kss * 100) + "%";
    acceptedEl.textContent = String(stats.accepted);
  }

  // ---------------- predictions ----------------
  function schedulePredict() {
    clearTimeout(predictTimer);
    predictTimer = setTimeout(runPredict, 90);
  }

  function api(path, body) {
    if (mode === "browser") return path === "/api/predict" ? engine.suggest(body.text, body.k) : engine.explain(body.text);
    return post(path, body);
  }

  async function post(path, body) {
    const r = await fetch(API + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error((await r.text()) || r.statusText);
    return r.json();
  }

  async function runPredict() {
    const text = beforeCursor();
    const seq = ++predictSeq;
    let res;
    try {
      if (mode === "loading") return;
      res = demo ? demoPredict(text) : await api("/api/predict", { text: text, k: 5 });
    } catch (err) {
      setStatus("error", "Backend error: " + err.message.slice(0, 80));
      return;
    }
    if (seq !== predictSeq) return;                 // a newer request has started
    suggestions = res.suggestions || [];
    latencyEl.textContent = res.latency_ms != null ? res.latency_ms + " ms" : "";
    renderBar(res.prefix);
    renderTop5();
    // explanation for the completed words only (text up to the last space)
    const done = text.replace(/\S*$/, "");
    if (done.trim() !== lastExplainText) {
      clearTimeout(explainTimer);
      explainTimer = setTimeout(function () { runExplain(done); }, 350);
    }
  }

  function pct(p) { return p >= 0.995 ? "99%" : (p * 100 < 1 ? "<1%" : Math.round(p * 100) + "%"); }

  function renderBar(prefix) {
    bar.innerHTML = "";
    const list = suggestions.slice(0, 3);
    if (!list.length) {
      const d = document.createElement("div");
      d.className = "chip empty";
      d.textContent = prefix ? "No suggestion starts with “" + prefix + "”" : "Start typing";
      bar.appendChild(d);
      return;
    }
    list.forEach(function (s, i) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip" + (i === 0 ? " first" : "");
      b.innerHTML = '<span class="w"></span><span class="p"></span>';
      b.querySelector(".w").textContent = s.word;
      b.querySelector(".p").textContent = pct(s.prob);
      b.addEventListener("mousedown", function (e) { e.preventDefault(); });
      b.addEventListener("click", function () { accept(s.word); });
      bar.appendChild(b);
    });
  }

  function renderTop5() {
    top5El.innerHTML = "";
    const max = suggestions.length ? suggestions[0].prob || 1 : 1;
    suggestions.forEach(function (s, i) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "row";
      b.innerHTML = '<span class="rank"></span><span class="w"></span><span class="track"><span class="fill"></span></span><span class="pct"></span>';
      b.querySelector(".rank").textContent = i + 1;
      b.querySelector(".w").textContent = s.word;
      b.querySelector(".fill").style.width = Math.max(2, Math.round((s.prob / max) * 100)) + "%";
      b.querySelector(".pct").textContent = pct(s.prob);
      b.addEventListener("mousedown", function (e) { e.preventDefault(); });
      b.addEventListener("click", function () { accept(s.word); });
      top5El.appendChild(b);
    });
    if (!suggestions.length) top5El.innerHTML = '<p class="muted">No predictions yet.</p>';
    const p1 = suggestions.length ? suggestions[0].prob : 0;
    confEl.textContent = suggestions.length ? pct(p1) : "–";
    confBar.style.width = Math.round(p1 * 100) + "%";
  }

  async function runExplain(text) {
    lastExplainText = text.trim();
    const seq = ++explainSeq;
    if (!lastExplainText) {
      whyWord.textContent = "this word";
      shapEl.innerHTML = '<p class="muted">Type a word or two to see which ones drive the suggestion.</p>';
      shapNote.textContent = "";
      return;
    }
    let res;
    try {
      if (mode === "loading") { lastExplainText = null; return; }
      res = demo ? demoExplain(text) : await api("/api/explain", { text: text });
    } catch (err) {
      shapEl.innerHTML = '<p class="muted">Explanation unavailable: ' + escapeHtml(err.message.slice(0, 80)) + "</p>";
      return;
    }
    if (seq !== explainSeq) return;
    whyWord.textContent = res.target || "this word";
    const items = res.contributions || [];
    const maxAbs = Math.max.apply(null, items.map(function (c) { return Math.abs(c.value); }).concat([1e-9]));
    shapEl.innerHTML = "";
    items.forEach(function (c) {
      const row = document.createElement("div");
      row.className = "srow";
      const neg = c.value < 0;
      const w = Math.round((Math.abs(c.value) / maxAbs) * 50);
      row.innerHTML = '<span class="w"></span><span class="strack"><span class="mid"></span><span class="sfill ' + (neg ? "neg" : "pos") + '"></span></span><span class="v"></span>';
      row.querySelector(".w").textContent = c.word;
      row.querySelector(".sfill").style.width = w + "%";
      row.querySelector(".v").textContent = fmtShap(c.value);
      shapEl.appendChild(row);
    });
    if (res.p_full != null) {
      shapNote.textContent = "P(" + res.target + ") with all words = " + res.p_full.toFixed(3) + ", with none = " +
        res.p_empty.toFixed(3) + ". The values add up to the difference." + (demo ? " (demo values)" : "") +
        (res.latency_ms != null ? " · " + res.latency_ms + " ms" : "");
    }
  }

  function fmtShap(v) {
    const a = Math.abs(v);
    const t = a >= 0.001 ? a.toFixed(3) : a === 0 ? "0" : a.toExponential(1);
    return (v < 0 ? "\u2212" : "+") + t;
  }

  function escapeHtml(s) { return s.replace(/[&<>"']/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]; }); }

  // ---------------- status + demo mode ----------------
  function setStatus(kind, text) {
    statusEl.className = "status " + (kind === "ok" ? "status-ok" : kind === "demo" ? "status-demo" : "status-wait");
    statusEl.textContent = text;
  }

  const DEMO = {
    "": [["ami", .22], ["tumi", .12], ["ki", .09], ["aj", .06], ["kemon", .05]],
    ami: [["tomake", .31], ["ekhon", .12], ["aj", .09], ["valo", .07], ["kal", .05]],
    tumi: [["kemon", .38], ["ki", .14], ["amar", .08], ["ke", .06], ["valo", .05]],
    tomake: [["valobashi", .42], ["ami", .12], ["onek", .10], ["bolte", .06], ["dekhte", .05]],
    kemon: [["acho", .55], ["achen", .12], ["ache", .10], ["lagche", .05], ["kete", .04]],
    amar: [["mon", .20], ["kono", .10], ["ekta", .08], ["sathe", .07], ["jonno", .05]],
    mon: [["valo", .40], ["kharap", .14], ["chay", .08], ["e", .07], ["theke", .05]],
    valo: [["lagche", .22], ["achi", .20], ["thako", .12], ["ache", .10], ["hoye", .05]],
  };
  function demoPredict(text) {
    const typing = text.length && !/\s$/.test(text);
    const toks = text.toLowerCase().split(/\s+/).filter(Boolean);
    const prefix = typing ? toks.pop() || "" : "";
    const prev = toks.length ? toks[toks.length - 1] : "";
    const list = (DEMO[prev] || DEMO[""]).filter(function (x) { return x[0].indexOf(prefix) === 0; });
    return { prefix: prefix, suggestions: list.map(function (x) { return { word: x[0], prob: x[1] }; }), latency_ms: null };
  }
  function demoExplain(text) {
    const words = text.toLowerCase().split(/\s+/).filter(Boolean).slice(-4);
    const p = demoPredict(text.replace(/\s*$/, " "));
    const W = [0.08, 0.12, 0.25, 0.55].slice(4 - words.length);
    const sum = W.reduce(function (a, b) { return a + b; }, 0) || 1;
    const p1 = p.suggestions.length ? p.suggestions[0].prob : 0;
    return { target: p.suggestions.length ? p.suggestions[0].word : null, p_full: p1, p_empty: 0.01,
      contributions: words.map(function (w, i) { return { word: w, value: (W[i] / sum) * (p1 - 0.01) }; }) };
  }

  function showInfo(h) {
    const m = h.test_metrics || {};
    modelInfoEl.textContent = "Model: " + (h.run_name || "") +
      (m.top3 != null ? " · test Top-3 " + (m.top3 * 100).toFixed(1) + "%" : "");
  }

  async function init() {
    buildKeyboard();
    // on phones and tablets use the on-screen keyboard instead of the device keyboard
    if (window.matchMedia && window.matchMedia("(pointer: coarse)").matches) msg.setAttribute("inputmode", "none");
    msg.focus();
    let cfg = null;
    try { const r = await fetch("config.json"); if (r.ok) cfg = await r.json(); } catch (e) { /* opened as a file */ }
    // 1) python backend (python server.py)
    if (!cfg || cfg.mode === "server") {
      try {
        const r = await fetch(API + "/api/health");
        if (!r.ok) throw new Error(r.statusText);
        const h = await r.json();
        mode = "server";
        setStatus("ok", "Model connected · " + (h.setting || "model") + " · " + (h.device || ""));
        showInfo(h);
        schedulePredict();
        return;
      } catch (e) { /* no backend */ }
    }
    // 2) static website: the model runs in this browser
    if (cfg && cfg.mode === "browser" && window.BanglishEngine) {
      try {
        setStatus("wait", "Loading the model… 0%");
        engine = await new window.BanglishEngine().load("", function (p) {
          setStatus("wait", p == null ? "Loading the model…" : "Loading the model… " + Math.round(p * 100) + "%");
        });
        mode = "browser";
        setStatus("ok", "Model running in your browser · " + (cfg.setting || "model"));
        showInfo(engine.info());
        schedulePredict();
        return;
      } catch (e) { console.error(e); }
    }
    // 3) nothing available: sample data
    demo = true;
    mode = "demo";
    setStatus("demo", "Demo mode: start the backend for real predictions");
    schedulePredict();
  }
  init();
})();
