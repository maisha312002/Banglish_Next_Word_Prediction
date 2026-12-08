"""Banglish Keys: model core.

Reproduces the notebook's pipeline exactly:
  clean_text -> normalization (hand rules + Banglish dictionary, exported from the notebook)
  -> context token ids -> BanglishBERT with [MASK] at the end -> whole-word completion -> top-k words
and the SHAP explanation (exact Shapley values over the context words).
"""
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer

# ---------------- cleaning (identical to notebook section 3) ----------------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"[@#]\w+")
NON_LETTER_RE = re.compile(r"[^a-z\s]")
SPACE_RE = re.compile(r"\s+")
REPEAT_RE = re.compile(r"([a-z])\1{2,}")


def clean_text(text):
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = text.replace("'", "").replace("\u2019", "")
    text = NON_LETTER_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


class Normalizer:
    """Notebook section 4 + 4b: repeated letters, NORM_DICT, bh->v (protected words kept), dictionary map."""

    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        self.enabled = d["use_normalization"]
        self.norm_dict = d["norm_dict"]
        self.dict_map = d["dict_map"]
        self.protected = set(d["protected_words"])
        self.rules = [(re.compile(p), r) for p, r in d["phonetic_rules"]]
        self.cache = dict(d.get("known_words", {}))

    def _hand(self, w):
        w = REPEAT_RE.sub(r"\1", w)
        if w in self.norm_dict:
            return self.norm_dict[w]
        if w in self.protected:
            return w
        for pat, rep in self.rules:
            w = pat.sub(rep, w)
        return self.norm_dict.get(w, w)

    def word(self, w):
        if not self.enabled:
            return w
        if w not in self.cache:
            h = self._hand(w)
            self.cache[w] = self.dict_map.get(h, h)
        return self.cache[w]

    def sentence(self, s):
        return " ".join(self.word(w) for w in s.split())


class BanglishPredictor:
    def __init__(self, bundle_dir, device=None):
        self.bundle_dir = bundle_dir
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        with open(os.path.join(bundle_dir, "config.json"), encoding="utf-8") as f:
            self.config = json.load(f)
        self.max_ctx = int(self.config.get("max_context_tokens", 62))
        self.T = float(self.config.get("temperature", 1.0) or 1.0)          # temperature scaling (notebook 13.2d)
        self.never = set(self.config.get("never_suggest", ["unk"]))         # e.g. the dataset's <UNK> placeholder
        model_dir = os.path.join(bundle_dir, "model")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        try:
            self.model = AutoModelForMaskedLM.from_pretrained(model_dir, attn_implementation="eager")
        except (TypeError, ValueError):
            self.model = AutoModelForMaskedLM.from_pretrained(model_dir)
        self.model.to(self.device).eval()
        self.use_amp = self.device.type == "cuda"
        self.normalizer = Normalizer(os.path.join(bundle_dir, "normalization.json"))

        tok = self.tokenizer
        self.CLS, self.SEP, self.MASK, self.PAD = tok.cls_token_id, tok.sep_token_id, tok.mask_token_id, tok.pad_token_id
        V = self.model.get_input_embeddings().weight.shape[0]
        cand = torch.zeros(V, dtype=torch.bool)
        cont = torch.zeros(V, dtype=torch.bool)
        for t, i in tok.get_vocab().items():
            if i >= V:
                continue
            if re.fullmatch(r"[a-z]+", t):
                cand[i] = True
            elif re.fullmatch(r"##[a-z]+", t):
                cont[i] = True
        for w in self.never:
            ids = tok(w, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                cand[ids[0]] = False
        self.cand_mask, self.cont_mask = cand.to(self.device), cont.to(self.device)
        self._word_ids = {}

    # ---------- helpers ----------
    def word_ids(self, w):
        if w not in self._word_ids:
            self._word_ids[w] = self.tokenizer(w, add_special_tokens=False)["input_ids"]
        return self._word_ids[w]

    def prepare(self, text):
        """Raw text -> normalized context words (what the model sees)."""
        return self.normalizer.sentence(clean_text(text)).split()

    def context_ids(self, words):
        return [i for w in words for i in self.word_ids(w)][-self.max_ctx:]

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp)

    @torch.no_grad()
    def mask_logits(self, ctx_list):
        L = max(len(c) for c in ctx_list) + 3
        B = len(ctx_list)
        ids = np.full((B, L), self.PAD, dtype=np.int64)
        att = np.zeros((B, L), dtype=np.int64)
        pos = np.zeros(B, dtype=np.int64)
        for b, c in enumerate(ctx_list):
            n = len(c)
            ids[b, 0] = self.CLS
            ids[b, 1:n + 1] = c
            ids[b, n + 1] = self.MASK
            ids[b, n + 2] = self.SEP
            att[b, :n + 3] = 1
            pos[b] = n + 1
        ids, att, pos = (torch.from_numpy(x).to(self.device) for x in (ids, att, pos))
        m = self.model
        with self._autocast():
            hidden = m.base_model(input_ids=ids, attention_mask=att).last_hidden_state
            h = hidden[torch.arange(B, device=self.device), pos]
            if hasattr(m, "generator_predictions"):
                logits = m.generator_lm_head(m.generator_predictions(h))
            elif hasattr(m, "cls"):
                logits = m.cls(h)
            else:
                logits = m.lm_head(h)
        return logits.float() / self.T

    def pieces_to_word(self, pieces):
        tok = self.tokenizer
        return tok.convert_tokens_to_string(tok.convert_ids_to_tokens(pieces)).replace(" ", "")

    @torch.no_grad()
    def predict_ids(self, ctx, k=5, n_first=10, max_pieces=5):
        """Same algorithm as the notebook's predict_next_words, for one context."""
        probs = F.softmax(self.mask_logits([ctx]), dim=1)[0]
        top = probs.masked_fill(~self.cand_mask, 0).topk(n_first)
        seqs = [[[fid], math.log(max(fp, 1e-12)), False] for fid, fp in zip(top.indices.tolist(), top.values.tolist())]
        for step in range(max_pieces):
            active = [a for a, q in enumerate(seqs) if not q[2]]
            if not active:
                break
            pr = F.softmax(self.mask_logits([(ctx + seqs[a][0])[-self.max_ctx:] for a in active]), dim=1)
            cont = pr.masked_fill(~self.cont_mask, 0)
            p_end = (1 - cont.sum(1)).clamp_min(1e-12)
            best_p, best_id = cont.max(1)
            for a, pe, bp, bid in zip(active, p_end.tolist(), best_p.tolist(), best_id.tolist()):
                if pe >= bp or step == max_pieces - 1:
                    seqs[a][1] += math.log(pe)
                    seqs[a][2] = True
                else:
                    seqs[a][0].append(bid)
                    seqs[a][1] += math.log(max(bp, 1e-12))
        cand = {}
        for pieces, score, _ in seqs:
            w = self.pieces_to_word(pieces)
            if w in self.never:
                continue
            cand[w] = max(cand.get(w, -1e9), score)
        ranked = sorted(cand.items(), key=lambda x: -x[1])[:k]
        return [(w, math.exp(s)) for w, s in ranked]

    # ---------- API ----------
    def suggest(self, text, k=5):
        """Next-word suggestions. If the text does not end with a space, the last token is a word being typed:
        the model predicts from the words before it and keeps only words starting with the typed letters."""
        t0 = time.time()
        raw = text or ""
        typing = bool(raw) and not raw[-1].isspace()
        tokens = raw.split()
        prefix = clean_text(tokens[-1]).replace(" ", "") if typing and tokens else ""
        before = " ".join(tokens[:-1]) if typing else raw
        words = self.prepare(before)
        ctx = self.context_ids(words)
        if prefix:
            ranked = self.predict_ids(ctx, k=60, n_first=80)
            sugg = [(w, p) for w, p in ranked if w.startswith(prefix) and w != prefix][:k]
        else:
            sugg = self.predict_ids(ctx, k=k)
        return {"context": words, "prefix": prefix,
                "suggestions": [{"word": w, "prob": round(p, 5)} for w, p in sugg],
                "latency_ms": round((time.time() - t0) * 1000, 1)}

    @torch.no_grad()
    def _prob_of(self, word_lists, target_id, bs=256):
        out = []
        for s in range(0, len(word_lists), bs):
            ctxs = [self.context_ids(ws) for ws in word_lists[s:s + bs]]
            out.append(F.softmax(self.mask_logits(ctxs), dim=1)[:, target_id].cpu())
        return torch.cat(out).numpy()

    def explain(self, text, max_words=8):
        """Exact Shapley values of the last max_words context words for the top-1 suggestion (notebook section 14.1)."""
        t0 = time.time()
        words = self.prepare(text)[-max_words:]
        if not words:
            return {"words": [], "target": None, "contributions": [], "latency_ms": 0}
        top = self.predict_ids(self.context_ids(words), k=1)
        target = top[0][0]
        target_id = self.word_ids(target)[0]
        n = len(words)
        subsets = [[w for j, w in enumerate(words) if (m >> j) & 1] for m in range(2 ** n)]
        v = self._prob_of(subsets, target_id)
        fact = [math.factorial(i) for i in range(n + 1)]
        phi = np.zeros(n)
        for m in range(2 ** n):
            s = bin(m).count("1")
            for i in range(n):
                if not (m >> i) & 1:
                    phi[i] += fact[s] * fact[n - s - 1] / fact[n] * (v[m | (1 << i)] - v[m])
        return {"words": words, "target": target, "p_full": float(v[-1]), "p_empty": float(v[0]),
                "contributions": [{"word": w, "value": round(float(p), 5)} for w, p in zip(words, phi)],
                "latency_ms": round((time.time() - t0) * 1000, 1)}

    def info(self):
        return {"run_name": self.config.get("run_name"), "setting": self.config.get("setting"),
                "device": str(self.device), "test_metrics": self.config.get("test_metrics", {}),
                "vocab_size": len(self.tokenizer.get_vocab())}
