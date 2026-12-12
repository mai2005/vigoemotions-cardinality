"""Training for M0 (ViSoBERT + weighted BCE, mirrors the official notebook) and M1/M2 (+ count head).

Usage (from cardvigo/):  python -m src.train --config configs/m0.yaml --seed 42
                         python -m src.train --config configs/m2.yaml --set lam=0.5 mu=0.1 --name m2_tune
Best epoch = highest VAL macro-F1 under the variant's own decoder (M0: threshold 0.5, as in the baseline;
M1/M2: D3 = top-k with k = argmax Q). The test set is only scored once, from the selected checkpoint.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_scheduler

from . import decode
from .dataset import EmotionDataset, make_collate, to_multi_hot
from .evaluate import evaluate_run
from .losses import compute_loss
from .model import EmotionClassifier
from .preprocess import load_split
from .tokenization import SPTokenizer


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    P, Q, Y = [], [], []
    for b in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            o = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        P.append(torch.sigmoid(o["logits"].float()).cpu().numpy())
        if "count_logits" in o:
            Q.append(o["count_logits"].float().softmax(-1).cpu().numpy())
        Y.append(b["targets"].numpy())
    return np.vstack(P), (np.vstack(Q) if Q else None), np.vstack(Y)


def build_optimizer(model, lr, decay=None):
    """AdamW. With decay in (0,1): layer-wise LR decay, i.e. encoder layer i gets lr * decay**(L-1-i),
    embeddings lr * decay**L, heads (and pooler) the full lr. decay=None keeps the baseline (one group)."""
    if not decay or decay >= 1.0:
        return AdamW(model.parameters(), lr=lr)
    layers = model.bert.encoder.layer
    L, seen, groups = len(layers), set(), []

    def add(params, scale):
        ps = [p for p in params if id(p) not in seen]
        seen.update(id(p) for p in ps)
        if ps:
            groups.append({"params": ps, "lr": lr * scale})

    add([p for n, p in model.named_parameters() if not n.startswith("bert.")], 1.0)
    if getattr(model.bert, "pooler", None) is not None:
        add(model.bert.pooler.parameters(), 1.0)
    for i, layer in enumerate(layers):
        add(layer.parameters(), decay ** (L - 1 - i))
    add(model.bert.embeddings.parameters(), decay ** L)
    add(model.parameters(), 1.0)
    return AdamW(groups, lr=lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max_samples", type=int, default=None, help="smoke test: truncate each split")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if present")
    ap.add_argument("--stop_after", type=int, default=None, help="pause cleanly after this epoch (use --resume later)")
    ap.add_argument("--name", default=None, help="override run name (results/<name>/seed<k>)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="override config values, e.g. lam=0.5 mu=0.1")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    if a.name:
        cfg["name"] = a.name
    seed = a.seed if a.seed is not None else cfg["seed"]
    epochs = a.epochs or cfg["epochs"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and cfg.get("amp", True)
    out = Path(a.out or Path(cfg["out_dir"]) / cfg["name"] / f"seed{seed}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"device={device} amp={amp} out={out}")

    print("Preprocessing train, validation, and test splits...", flush=True)
    splits = {s: load_split(cfg["data_dir"], s, cfg["cache_dir"], cfg["use_pyvi"]) for s in ("train", "val", "test")}
    if a.max_samples:
        splits = {s: d.iloc[: a.max_samples] for s, d in splits.items()}
    Y = {s: to_multi_hot(d["labels"]) for s, d in splits.items()}

    print("Examples per split:", {name: len(split) for name, split in splits.items()}, flush=True)
    print("Building tokenizer and batches...", flush=True)
    tok = SPTokenizer(cfg["model_name"])
    coll = make_collate(tok.pad_token_id, cfg["max_len"] if cfg.get("pad_to_max", False) else None)
    ds = {s: EmotionDataset(splits[s]["proc_text"], Y[s], tok, cfg["max_len"]) for s in splits}

    micro = cfg["micro_batch_size"]
    accum = cfg["batch_size"] // micro
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(ds["train"], batch_size=micro, shuffle=True, collate_fn=coll,
                              num_workers=cfg["num_workers"], generator=g)
    eval_loader = {s: DataLoader(ds[s], batch_size=32, shuffle=False, collate_fn=coll,
                                 num_workers=cfg["num_workers"]) for s in ("val", "test")}

    use_count = bool(cfg.get("count_head", False))
    use_gating = bool(cfg.get("use_gating", False))
    lam, mu = float(cfg.get("lam", 0.0)), float(cfg.get("mu", 0.0))
    model = EmotionClassifier(cfg["model_name"], 28, cfg["dropout"], count_head=use_count,
                              n_counts=cfg.get("n_counts", 5), use_gating=use_gating,
                              pooling=cfg.get("pooling", "pooler")).to(device)
    print(f"pooling={cfg.get('pooling', 'pooler')} llrd={cfg.get('llrd')} swa_last={cfg.get('swa_last')}")
    print(f"count_head={use_count} use_gating={use_gating} lam={lam} mu={mu} loss={cfg.get('loss', 'wbce')} asl={cfg.get('asl')}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params={n_params:,}")

    counts = Y["train"].sum(0)
    pos_weight = torch.tensor((len(Y["train"]) - counts) / np.maximum(counts, 1), dtype=torch.float32, device=device)

    count_weight = None
    if cfg.get("count_weighted", False) and use_count:
        K = cfg.get("n_counts", 5)
        card_counts = np.bincount(np.clip(Y["train"].sum(1).astype(int), 1, K), minlength=K + 1)[1:]
        cw = 1.0 / np.sqrt(np.maximum(card_counts, 1))
        cw = cw / cw.mean()
        count_weight = torch.tensor(cw, dtype=torch.float32, device=device)
        print(f"count_weight (sqrt balanced) = {np.round(cw, 3)}")

    count_smoothing = float(cfg.get("count_smoothing", 0.0))
    ord_weight = float(cfg.get("ord_weight", 0.0))

    def select_score(vp, vq, vy):
        """Epoch-selection metric on VAL: macro-F1 under the variant's own decoder."""
        sec_dec = cfg.get("select_decoder", "d3")
        if use_count and sec_dec == "d3":
            pred = decode.d3(vp, vq)
        elif use_count and sec_dec == "d5":
            tau = decode.fit_d5(vp, vq, vy)
            pred = decode.apply_d5(vp, vq, tau)
        else:
            pred = (vp >= 0.5).astype(int)
        return f1_score(vy, pred, average="macro", zero_division=0)

    steps_per_epoch = (len(train_loader) + accum - 1) // accum
    optimizer = build_optimizer(model, cfg["lr"], cfg.get("llrd"))
    swa_last = int(cfg.get("swa_last", 0) or 0)
    swa_state, swa_n = None, 0
    sched = get_scheduler("linear", optimizer=optimizer,
                          num_warmup_steps=steps_per_epoch * cfg["warmup_epochs"],
                          num_training_steps=steps_per_epoch * epochs)
    scaler = torch.amp.GradScaler(enabled=amp)

    history, best_f1, best_ep, elapsed = [], -1.0, None, 0.0
    start_ep, last = 1, out / "last.pt"
    if a.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        assert ck["epochs"] == epochs and ck["seed"] == seed, "resume needs the same epochs/seed (LR schedule depends on them)"
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        history, best_f1, best_ep, elapsed = ck["history"], ck["best_f1"], ck["best_ep"], ck["elapsed"]
        swa_state, swa_n = ck.get("swa"), ck.get("swa_n", 0)
        random.setstate(ck["rng"]["py"])
        np.random.set_state(ck["rng"]["np"])
        torch.set_rng_state(ck["rng"]["torch"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        g.set_state(ck["rng"]["gen"])
        start_ep = ck["epoch"] + 1
        print(f"resumed from {last}: finished epoch {ck['epoch']}, continuing at {start_ep}/{epochs}")
    elif a.resume:
        print("no last.pt found, starting from scratch")
    t0 = time.time() - elapsed
    for ep in range(start_ep, epochs + 1):
        model.train()
        losses, comp = [], {}
        optimizer.zero_grad()
        for i, b in enumerate(tqdm(train_loader, desc=f"epoch {ep}/{epochs}", leave=False)):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                o = model(b["input_ids"].to(device), b["attention_mask"].to(device))
            ql = o["count_logits"].float() if "count_logits" in o else None
            loss, parts = compute_loss(o["logits"].float(), ql, b["targets"].to(device), pos_weight, lam, mu,
                                       cfg.get("loss", "wbce"), cfg.get("asl"),
                                       count_weight=count_weight, count_smoothing=count_smoothing,
                                       ord_weight=ord_weight)
            scaler.scale(loss / accum).backward()
            losses.append(loss.item())
            for k_, v_ in parts.items():
                comp.setdefault(k_, []).append(float(v_))
            if (i + 1) % accum == 0 or (i + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
                scaler.step(optimizer)
                scaler.update()
                sched.step()
                optimizer.zero_grad()
        vp, vq, vy = predict(model, eval_loader["val"], device, amp)
        vf1 = select_score(vp, vq, vy)
        h = {"epoch": ep, "train_loss": float(np.mean(losses)), "val_macro_f1@0.5": float(
            f1_score(vy, (vp >= 0.5).astype(int), average="macro", zero_division=0)),
            **{f"train_{k_}": float(np.mean(v_)) for k_, v_ in comp.items()}}
        if use_count:
            h["val_macro_f1_selected"] = float(vf1)
            h["val_count_acc"] = float((vq.argmax(1) + 1 == np.clip(vy.sum(1), 1, vq.shape[1])).mean())
        history.append(h)
        print(f"epoch {ep}: train_loss={h['train_loss']:.4f} val_macroF1={vf1:.4f}"
              + (f" count_acc={h['val_count_acc']:.3f} cons={h['train_cons']:.3f}" if use_count else ""))
        if vf1 > best_f1:
            best_f1 = vf1
            torch.save(model.state_dict(), out / "best.pt")
            best_ep = ep
        if swa_last and ep > epochs - swa_last:
            sd = model.state_dict()
            if swa_state is None:
                swa_state = {k: v.detach().clone() for k, v in sd.items()}
                swa_n = 1
            else:
                for k, v in sd.items():
                    if v.is_floating_point():
                        swa_state[k].mul_(swa_n / (swa_n + 1)).add_(v.detach(), alpha=1.0 / (swa_n + 1))
                swa_n += 1
        ck = {"epoch": ep, "epochs": epochs, "seed": seed, "model": model.state_dict(),
              "optimizer": optimizer.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
              "history": history, "best_f1": best_f1, "best_ep": best_ep, "elapsed": time.time() - t0,
              "swa": swa_state, "swa_n": swa_n,
              "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
                      "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                      "gen": g.get_state()}}
        torch.save(ck, out / "last.pt.tmp")
        os.replace(out / "last.pt.tmp", out / "last.pt")
        if a.stop_after and ep >= a.stop_after and ep < epochs:
            print(f"paused after epoch {ep}; rerun the same command with --resume to continue")
            return

    print(f"Evaluating checkpoint from epoch {best_ep} on test...", flush=True)
    if swa_last and swa_state is not None:
        model.load_state_dict(swa_state)
        torch.save(model.state_dict(), out / "best.pt")
        vp, vq, vy = predict(model, eval_loader["val"], device, amp)
        best_f1, best_ep = float(select_score(vp, vq, vy)), f"swa_last{swa_n}"
        print(f"SWA over last {swa_n} epochs: val score {best_f1:.4f}")
    else:
        model.load_state_dict(torch.load(out / "best.pt", map_location=device))
        vp, vq, vy = predict(model, eval_loader["val"], device, amp)
    tp, tq, ty = predict(model, eval_loader["test"], device, amp)
    arrays = {"val_probs": vp, "val_y": vy, "test_probs": tp, "test_y": ty}
    if use_count:
        arrays.update({"val_q": vq, "test_q": tq})
    for n, arr in arrays.items():
        np.save(out / f"{n}.npy", arr)
    info = {"config": cfg, "seed": seed, "epochs": epochs, "best_epoch": best_ep, "best_val_macro_f1": best_f1,
            "n_params": n_params, "train_seconds": time.time() - t0, "device": str(device),
            "torch": torch.__version__, "history": history}
    (out / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    res = evaluate_run(out, Y["train"])
    for k, v in res["test"].items():
        print(f"TEST {k:18s} macroF1={v['overall']['macro_f1']:.4f} wF1={v['overall']['weighted_f1']:.4f}")


if __name__ == "__main__":
    main()
