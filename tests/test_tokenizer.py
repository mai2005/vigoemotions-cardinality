"""Run from the repo root:  python tests/test_tokenizer.py   (needs the cached dataset path in configs/m0.yaml)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import yaml
from transformers import AutoTokenizer

from src.preprocess import load_split
from src.tokenization import SPTokenizer

cfg = yaml.safe_load(open("configs/m0.yaml", encoding="utf-8"))
sp_tok = SPTokenizer(cfg["model_name"])
hf = AutoTokenizer.from_pretrained(cfg["model_name"])

assert sp_tok.sp.encode("xem", out_type=str) == ["▁xem"]
assert sp_tok(["xem"])["input_ids"] == [[0, hf.convert_tokens_to_ids("▁xem"), 2]]

texts = list(load_split(cfg["data_dir"], "train", cfg["cache_dir"], cfg["use_pyvi"])["proc_text"])
enc = sp_tok(texts)["input_ids"]
for t, ids in zip(texts, enc):
    pieces = sp_tok.sp.encode(t, out_type=str)
    assert ids == [0] + [hf.convert_tokens_to_ids(p) for p in pieces] + [2], t[:60]
vocab = 15004
assert max(max(x) for x in enc) < vocab
short = sp_tok(texts[:200], max_length=16)["input_ids"]
assert all(len(x) <= 16 and x[0] == 0 and x[-1] == 2 for x in short)
n_tok = sum(len(x) for x in enc) / len(enc)
print(f"OK: {len(texts)} train texts match sentencepiece pieces; mean {n_tok:.1f} tokens/sample")
