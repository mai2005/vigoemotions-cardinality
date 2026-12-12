"""One metric implementation for every model. Works on (y_true, y_pred) multi-hot arrays.

Cardinality groups are fixed in advance: 1, 2, 3, >=4 labels (4 and 5 merged: only
12 test samples have 5 labels).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from . import decode

GROUPS = {"c=1": lambda c: c == 1, "c=2": lambda c: c == 2, "c=3": lambda c: c == 3, "c>=4": lambda c: c >= 4}


def metrics(y, pred):
    c, ch = y.sum(1), pred.sum(1)
    m = {
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "micro_f1": f1_score(y, pred, average="micro", zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(y, pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y, pred, average="macro", zero_division=0),
        "hamming_loss": float((y != pred).mean()),
        "exact_match": float((y == pred).all(1).mean()),
        "card_mae": float(np.abs(ch - c).mean()),
        "card_acc": float((ch == c).mean()),
        "under_pred_rate": float((ch < c).mean()),
        "over_pred_rate": float((ch > c).mean()),
    }
    return {k: float(v) for k, v in m.items()}


def by_cardinality(y, pred):
    c, out = y.sum(1), {}
    for name, sel in GROUPS.items():
        idx = sel(c)
        if idx.sum() == 0:
            continue
        sub = metrics(y[idx], pred[idx])
        out[name] = {"n": int(idx.sum()), **sub}
    return out


def label_freq_groups(train_y):
    """head/medium/tail by train frequency (tertiles over the 28 labels)."""
    order = np.argsort(-train_y.sum(0))
    g = np.array_split(order, 3)
    return {"head": g[0], "medium": g[1], "tail": g[2]}


def by_label_group(y, pred, train_y):
    out = {}
    for name, idx in label_freq_groups(train_y).items():
        out[name] = float(f1_score(y[:, idx], pred[:, idx], average="macro", zero_division=0))
    return out


def count_head_metrics(y, q):
    """Quality of the count head itself. Gold cardinality is clamped to 1..K (class i <-> k=i+1)."""
    K = q.shape[1]
    c = np.clip(y.sum(1), 1, K).astype(int)
    khat = q.argmax(1) + 1
    ek = (q * np.arange(1, K + 1)).sum(1)
    conf = np.zeros((K, K), dtype=int)
    for g, p in zip(c, khat):
        conf[g - 1, p - 1] += 1
    return {"acc": float((khat == c).mean()), "mae_argmax": float(np.abs(khat - c).mean()),
            "mae_expected": float(np.abs(ek - c).mean()),
            "pred_k_distribution": np.bincount(khat, minlength=K + 1)[1:].tolist(),
            "gold_k_distribution": np.bincount(c, minlength=K + 1)[1:].tolist(),
            "confusion_gold_by_pred": conf.tolist()}


def evaluate_run(run_dir, train_y):
    run = Path(run_dir)
    vp, vy = np.load(run / "val_probs.npy"), np.load(run / "val_y.npy")
    tp, ty = np.load(run / "test_probs.npy"), np.load(run / "test_y.npy")
    t1, t2 = decode.fit_d1(vp, vy), decode.fit_d2(vp, vy)
    decoders = {
        "D0_thr0.5": decode.d0(tp),
        "D1_global_thr": decode.apply_d1(tp, t1),
        "D2_per_class_thr": decode.apply_d2(tp, t2),
    }
    res = {"thresholds": {"D1": t1, "D2": t2.tolist()}, "test": {},
           "mean_sum_P_test": float(tp.sum(1).mean()), "mean_c_test": float(ty.sum(1).mean())}
    if (run / "test_q.npy").exists():
        vq, tq = np.load(run / "val_q.npy"), np.load(run / "test_q.npy")
        tau = decode.fit_d5(vp, vq, vy)
        res["thresholds"]["D5_tau"] = tau
        decoders["D3_topk_argmaxQ"] = decode.d3(tp, tq)
        decoders["D4_topk_roundEk"] = decode.d4(tp, tq)
        decoders["D5_topk_floor"] = decode.apply_d5(tp, tq, tau)
        res["count_head"] = count_head_metrics(ty, tq)
    for name, pred in decoders.items():
        res["test"][name] = {
            "overall": metrics(ty, pred),
            "by_cardinality": by_cardinality(ty, pred),
            "by_label_group_macro_f1": by_label_group(ty, pred, train_y),
        }
    (run / "eval.json").write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    import yaml

    from .preprocess import load_split
    from .dataset import to_multi_hot

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    tr = load_split(cfg["data_dir"], "train", cfg["cache_dir"], cfg["use_pyvi"])
    r = evaluate_run(a.run, to_multi_hot(tr["labels"]))
    for k, v in r["test"].items():
        o = v["overall"]
        print(f"{k:18s} macroF1={o['macro_f1']:.4f} microF1={o['micro_f1']:.4f} "
              f"wF1={o['weighted_f1']:.4f} under={o['under_pred_rate']:.3f} over={o['over_pred_rate']:.3f}")
