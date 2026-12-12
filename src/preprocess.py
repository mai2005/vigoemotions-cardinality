"""Text preprocessing, reproduced from the official ViGoEmotions notebook
(model/ViSoBERT.ipynb, https://github.com/ricardo-tran/ViGoEmotions).

REUSED (behaviour kept identical): clean_text and its helpers, the pyvi word
segmentation, and the resource files in resources/ (patterns.json,
teencode4.txt, label_dict.json). Emojis are preserved (baseline setting).
MODIFIED: regexes are compiled once and results are cached to disk, purely for speed.
"""
import json
import re
from pathlib import Path

import emoji
import pandas as pd
from pyvi.ViTokenizer import tokenize as pyvi_tokenize

RES = Path(__file__).resolve().parent.parent / "resources"


def _load_resources():
    with open(RES / "patterns.json", encoding="utf-8") as f:
        patterns = [(re.compile(p), r) for p, r in json.load(f).items()]
    teen = []
    with open(RES / "teencode4.txt", encoding="utf-8") as f:
        for line in f.read().split("\n"):
            if line.strip():
                el = line.split("\t")
                if len(el) >= 2:
                    teen.append(el[0:2])
    teen = list(dict(teen).items())
    teen = [(re.compile(r"\b{}\b".format(re.escape(o))), n) for o, n in teen]
    return patterns, teen


_PATTERNS, _TEEN = _load_resources()


def normalize_pattern(text):
    for pat, rep in _PATTERNS:
        text = pat.sub(rep, text)
    return text


def remove_duplicate_chars(text):
    prev, out = None, []
    for ch in text:
        if ch.isalpha() and prev == ch:
            continue
        prev = ch
        out.append(ch)
    return "".join(out)


def remove_duplicate_emoji(text):
    out, prev = [], None
    for ch in text:
        if ch in emoji.EMOJI_DATA:
            if ch == prev:
                continue
            prev = ch
        else:
            prev = None
        out.append(ch)
    return "".join(out)


def replace_teencode(text):
    for pat, new in _TEEN:
        text = pat.sub(new, text)
    return text


def clean_text(text):
    text = text.lower()
    text = normalize_pattern(text)
    text = remove_duplicate_chars(text)
    text = remove_duplicate_emoji(text)
    text = replace_teencode(text)
    text = re.sub(r"(?<![.,!?;:])\n", r". ", text)
    text = re.sub(r"\n([.,!?;:])?", r" \1", text)
    text = re.sub(r"([.,!?;:])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def prepare_text(text, use_pyvi=True):
    """clean_text then (optionally) pyvi word segmentation, as in the baseline Dataset.__getitem__."""
    text = clean_text(text)
    return pyvi_tokenize(text) if use_pyvi else text


def load_split(data_dir, split, cache_dir, use_pyvi=True):
    """Return DataFrame[id, text, labels(list[int]), proc_text]; cached per (split, use_pyvi)."""
    import ast

    df = pd.read_csv(Path(data_dir) / f"{split}.csv", encoding="utf-8-sig")
    df["labels"] = df["labels"].map(ast.literal_eval)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{split}_pyvi{int(use_pyvi)}.parquet"
    if cache.exists():
        cached = pd.read_parquet(cache)
        if len(cached) == len(df) and (cached["id"].astype(str).values == df["id"].astype(str).values).all():
            df["proc_text"] = cached["proc_text"].values
            return df
    df["proc_text"] = [prepare_text(t, use_pyvi) for t in df["text"]]
    df[["id", "proc_text"]].astype({"id": str}).to_parquet(cache, index=False)
    return df
