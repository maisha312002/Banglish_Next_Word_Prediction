r"""Banglish Keys: prepare your trained model for the app (no GPU needed, about 1 minute).

It copies the trained model from the notebook's outputs folder and rebuilds the exact normalization rules
(hand rules + Banglish dictionary) that were used in training, into the folder  model_bundle/.

Usage (in the Anaconda Prompt, inside the banglish_keys_app folder):
    python export_for_app.py
Options:
    --project "E:\Maisha (2)\Maisha"   folder with the dataset, dictionary and outputs (default: the folder above this app)
    --run <run name>                   which trained run (default: the newest outputs/fed_model_*)
    --setting central                  use the centralized model instead of the federated one
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter

import pandas as pd
from transformers import AutoTokenizer

VOCAB = {}   # original BanglishBERT vocabulary (filled in main); protects English words, as in training

# ---------------- copied from the notebook (sections 3, 4, 4b) ----------------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"[@#]\w+")
NON_LETTER_RE = re.compile(r"[^a-z\s]")   # after lowercasing: removes emojis, digits, punctuation, other scripts
SPACE_RE = re.compile(r"\s+")

def latin_ratio(text):
    letters = [ch for ch in text if ch.isalpha()]
    return sum(ch.isascii() for ch in letters) / len(letters) if letters else 0.0

def clean_text(text):
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = text.replace("'", "").replace("’", "")
    text = NON_LETTER_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()

def split_of(text):
    """80/10/10 split decided by a hash of the cleaned, un-normalized sentence (used in section 5)."""
    h = int(hashlib.md5(text.encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else ("val" if h < 90 else "test")

NORM_DICT = {
    # how are you / greetings
    "kmn": "kemon", "kmon": "kemon", "kemn": "kemon", "kamon": "kemon",
    "aso": "acho", "aco": "acho", "achho": "acho", "achos": "achis",
    "asi": "achi", "aci": "achi", "achhi": "achi",
    "ase": "ache", "ace": "ache", "achhe": "ache",
    # pronouns
    "tmi": "tumi", "tumy": "tumi", "ami": "ami", "amy": "amay",
    "amr": "amar", "tmr": "tomar", "tomr": "tomar", "tmar": "tomar",
    "tmk": "tomake", "tmke": "tomake", "tomk": "tomake", "tomak": "tomake", "tmake": "tomake",
    "amk": "amake", "amke": "amake", "amak": "amake",
    "or": "or", "orr": "or",
    # common words
    "bhalo": "valo", "balo": "valo", "vlo": "valo", "valu": "valo",
    "valobasi": "valobashi", "bhalobashi": "valobashi", "bhalobasi": "valobashi", "valobashi": "valobashi",
    "onk": "onek", "onnek": "onek", "anek": "onek",
    "kno": "keno", "kn": "keno", "kene": "keno",
    "kisu": "kichu", "kicu": "kichu", "kichhu": "kichu", "kichui": "kichui",
    "thk": "thik", "tik": "thik", "thick": "thik",
    "jnno": "jonno", "jno": "jonno", "jnyo": "jonno", "jonne": "jonno",
    "hoise": "hoise", "hoyse": "hoise", "hoiche": "hoise", "hoice": "hoise",
    "korsi": "korchi", "korci": "korchi", "korchhi": "korchi",
    "krbo": "korbo", "krte": "korte", "krse": "korse",
    "r": "ar", "arr": "ar",
    "na": "na", "nah": "na", "naa": "na",
    "hm": "hmm", "hmmm": "hmm", "hum": "hmm",
    "vai": "vai", "bhai": "vai", "bai": "vai", "bro": "bro",
    "apu": "apu", "afa": "apu",
    "sob": "shob", "shb": "shob", "sb": "shob",
    "akhn": "ekhon", "ekhn": "ekhon", "akhon": "ekhon",
    "kothay": "kothay", "kotai": "kothay", "kothai": "kothay",
    # english short forms
    "pls": "please", "plz": "please", "plzz": "please",
    "tnx": "thanks", "thnx": "thanks", "thx": "thanks", "tnks": "thanks",
    "u": "you", "ur": "your", "bt": "but", "msg": "message",
}
# Only "bh -> v" is applied as a general rule: it is very common in Banglish (bhai, bhalo, bhabe, bhul)
# and almost never occurs in English. Rules like z->j or oo->u damaged English words (pizza -> pijja, facebook -> facebuk).
PHONETIC_RULES = [(re.compile(p), r) for p, r in [(r"bh", "v")]]
REPEAT_RE = re.compile(r"([a-z])\1{2,}")

def hand_normalize_word(w):
    """Hand-made rules: repeated letters, NORM_DICT, bh -> v."""
    w = REPEAT_RE.sub(r"\1", w)
    if w in NORM_DICT:
        return NORM_DICT[w]
    if w in VOCAB:                 # protected: known whole-word token (e.g. English)
        return w
    for pat, rep in PHONETIC_RULES:
        w = pat.sub(rep, w)
    return NORM_DICT.get(w, w)


def load_variant_dictionary(path):
    """Returns {bangla_word: (headword, set of spellings)} with spellings cleaned exactly like the dataset."""
    d = pd.read_excel(path)
    def col(key, pos):
        hits = [c for c in d.columns if key in str(c).strip().lower()]
        return hits[0] if hits else d.columns[pos]
    c_word, c_bn, c_var = col("banglish", 0), col("bangla t", 1), col("spelling", 3)
    out = {}
    for w, bn, var in zip(d[c_word], d[c_bn], d[c_var]):
        if pd.isna(w) or pd.isna(bn):
            continue
        key = re.sub(r"[​-‍\s]", "", str(bn))
        head = clean_text(str(w))
        forms = [str(w)] + ([] if pd.isna(var) else re.split(r"[,;/|\t—.]+", str(var)))
        cleaned_forms = {f for f in (clean_text(x) for x in forms) if f and " " not in f}
        if not cleaned_forms:
            continue
        h, fs = out.get(key, (head, set()))
        out[key] = (h, fs | cleaned_forms)
    return out

# ---------------- export ----------------
def main():
    global VOCAB
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.path.dirname(here))
    ap.add_argument("--run", default=None)
    ap.add_argument("--setting", default="federated", choices=["federated", "central"])
    ap.add_argument("--data", default="Final_Banglish_Dataset_FINAL.csv")
    ap.add_argument("--dict", default="Banglish Final Dictionary.xlsx")
    ap.add_argument("--base-model", default="csebuetnlp/banglishbert_generator")
    ap.add_argument("--max-context-tokens", type=int, default=62)
    ap.add_argument("--out", default=os.path.join(here, "model_bundle"))
    a = ap.parse_args()

    out_dir = os.path.join(a.project, "outputs")
    prefix = "fed_model_" if a.setting == "federated" else "central_model_"
    if a.run:
        model_dir = os.path.join(out_dir, prefix + a.run)
    else:
        found = sorted(glob.glob(os.path.join(out_dir, prefix + "*")), key=os.path.getmtime, reverse=True)
        if not found:
            sys.exit(f"No trained model found in {out_dir} ({prefix}*). Use --project to point to the folder that has 'outputs'.")
        model_dir = found[0]
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        sys.exit(f"Not a saved model folder: {model_dir}")
    run = os.path.basename(model_dir)[len(prefix):]
    print(f"Model: {model_dir}")
    print(f"Run:   {run}")

    use_norm = run.startswith("norm_")
    use_dict = use_norm and "_dict" in run
    data_path = a.data if os.path.isabs(a.data) else os.path.join(a.project, a.data)
    dict_path = a.dict if os.path.isabs(a.dict) else os.path.join(a.project, a.dict)
    if use_dict and not os.path.exists(dict_path):
        alt = sorted(glob.glob(os.path.join(a.project, "*[Dd]ictionary*.xlsx")))
        if not alt:
            sys.exit(f"Dictionary not found: {dict_path}")
        dict_path = alt[0]

    VOCAB = AutoTokenizer.from_pretrained(a.base_model).get_vocab()
    DICT_MAP = {}
    if use_dict:
        if not os.path.exists(data_path):
            sys.exit(f"Dataset not found: {data_path} (needed to choose the spellings exactly as in training; use --data)")
        df = pd.read_csv(data_path)
        text_col = max([c for c in df.columns if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])],
                       key=lambda c: df[c].astype(str).str.len().mean())
        cleaned = []
        for text in df[text_col].dropna().astype(str):
            if latin_ratio(text) < 0.9:
                continue
            c = clean_text(text)
            if c:
                cleaned.append(c)
        print(f"Dataset: {len(cleaned):,} sentences | dictionary: {os.path.basename(dict_path)}")
        DICT = load_variant_dictionary(dict_path)
        DICT_KEYS = {}
        for key, (head, forms) in DICT.items():
            for f in forms | {hand_normalize_word(f) for f in forms}:
                DICT_KEYS.setdefault(f, set()).add(key)
        ambiguous = {f for f, ks in DICT_KEYS.items() if len(ks) > 1}
        train_raw = Counter(w for c in cleaned if split_of(c) == "train" for w in c.split())
        train_proc = Counter()
        for w, n in train_raw.items():
            train_proc[hand_normalize_word(w)] += n
        protected = []
        head_count = Counter(hand_normalize_word(h) for h, _ in DICT.values())
        for key, (head, forms) in DICT.items():
            h = hand_normalize_word(head)
            sources = {hand_normalize_word(f) for f in forms} - ambiguous
            # an ambiguous spelling may still be the chosen spelling of the word it is the main entry for
            # (e.g. "abar" is listed under both আবার and এবার, but it is the main entry of আবার)
            candidates = sources | ({h} if h in ambiguous and head_count[h] == 1 else set())
            if len(candidates) < 2:
                continue
            canon = max(sorted(candidates), key=lambda f: (train_proc[f], f == h))
            for f in sources:
                if f == canon:
                    continue
                if f in VOCAB:              # whole word in the original vocabulary (mostly English): keep it
                    protected.append(f)
                    continue
                DICT_MAP[f] = canon

        print(f"Dictionary: {len(DICT_MAP):,} spellings mapped")

    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "model")):
        shutil.rmtree(os.path.join(a.out, "model"))
    shutil.copytree(model_dir, os.path.join(a.out, "model"))
    with open(os.path.join(a.out, "normalization.json"), "w", encoding="utf-8") as f:
        json.dump({"use_normalization": use_norm, "norm_dict": NORM_DICT, "dict_map": DICT_MAP,
                   "protected_words": sorted(w for w in VOCAB if re.fullmatch(r"[a-z]+", w)),
                   "phonetic_rules": [[p.pattern, r] for p, r in PHONETIC_RULES], "known_words": {}}, f, ensure_ascii=False)
    res_path = os.path.join(out_dir, "results", f"{run}.json")
    res = {}
    if os.path.exists(res_path):
        allres = json.load(open(res_path))
        key = (next((k for k in allres if k.startswith("BanglishBERT (federated,")), None) if a.setting == "federated"
               else "BanglishBERT (centralized)")
        res = allres.get(key, {}) if key else {}
    with open(os.path.join(a.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"run_name": run, "setting": "federated" if a.setting == "federated" else "centralized",
                   "source_model": model_dir, "max_context_tokens": a.max_context_tokens,
                   "temperature": res.get("temperature", 1.0), "never_suggest": ["unk"],
                   "test_metrics": {k: res.get(f"test_word_{k}") for k in ("top1", "top3", "top5", "mrr5", "mean_prob")},
                   "created": time.strftime("%Y-%m-%d %H:%M")}, f, indent=2)
    print(f"\nDone. The app's model is ready in: {a.out}")
    print("Next: start the app with  start_app.bat  (or: cd backend  then  python server.py)")


if __name__ == "__main__":
    main()
