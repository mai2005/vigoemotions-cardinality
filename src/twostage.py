"""Two-stage training (ML-Net style) for M4.

Stage 1: Load pre-trained M0 encoder (trained on emotion WBCE).
Stage 2: Freeze ViSoBERT backbone and emotion head, train ONLY count head on the frozen representations.
Decoder: Top-k with k = argmax Q (D3), exactly reproducing ML-Net's decoupled pipeline.

Usage: python -m src.twostage --config configs/m4.yaml --seed 42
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
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_scheduler

from . import decode
from .dataset import EmotionDataset, make_collate, to_multi_hot
from .evaluate import evaluate_run
from .losses import cardinality_targets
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m4.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--m0_checkpoint", default=None, help="override path to M0 best.pt")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    seed = a.seed if a.seed is not None else cfg.get("seed", 42)
    epochs = a.epochs or cfg.get("epochs", 10)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and cfg.get("amp", True)
    out = Path(a.out or Path(cfg.get("out_dir", "results")) / cfg.get("name", "m4") / f"seed{seed}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"=== M4 (ML-Net Style Two-Stage) ===")
    print(f"device={device} amp={amp} out={out} seed={seed}")

    m0_ckpt = Path(a.m0_checkpoint or cfg.get("m0_checkpoint", f"results/m0/seed{seed}/best.pt"))
    if not m0_ckpt.exists():
        raise FileNotFoundError(
            f"M0 checkpoint not found at '{m0_ckpt}'.\n"
            f"Stage 1 requires trained M0. Please train M0 first by running:\n"
            f"  python -m src.train --config configs/m0.yaml --seed {seed}"
        )

    print("Preprocessing train, validation, and test splits...", flush=True)
    splits = {s: load_split(cfg["data_dir"], s, cfg["cache_dir"], cfg["use_pyvi"]) for s in ("train", "val", "test")}
    Y = {s: to_multi_hot(d["labels"]) for s, d in splits.items()}

    print("Examples per split:", {name: len(split) for name, split in splits.items()}, flush=True)
    print("Building tokenizer and batches...", flush=True)
    tok = SPTokenizer(cfg["model_name"])
    coll = make_collate(tok.pad_token_id, cfg["max_len"] if cfg.get("pad_to_max", False) else None)
    ds = {s: EmotionDataset(splits[s]["proc_text"], Y[s], tok, cfg["max_len"]) for s in splits}

    batch_size = cfg.get("batch_size", 32)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(ds["train"], batch_size=batch_size, shuffle=True, collate_fn=coll,
                              num_workers=cfg.get("num_workers", 0), generator=g)
    eval_loader = {s: DataLoader(ds[s], batch_size=32, shuffle=False, collate_fn=coll,
                                 num_workers=cfg.get("num_workers", 0)) for s in ("val", "test")}

    K = cfg.get("n_counts", 5)
    model = EmotionClassifier(cfg["model_name"], 28, cfg.get("dropout", 0.2),
                              count_head=True, n_counts=K, use_gating=False).to(device)

    print(f"Loading Stage 1 encoder from {m0_ckpt}...")
    m0_state = torch.load(m0_ckpt, map_location="cpu", weights_only=True)
    if "classifier.weight" in m0_state and "classifier.bias" in m0_state:
        m0_state["fc.weight"] = m0_state.pop("classifier.weight")
        m0_state["fc.bias"] = m0_state.pop("classifier.bias")
    missing, unexpected = model.load_state_dict(m0_state, strict=False)
    if set(missing) != {"count_fc.weight", "count_fc.bias"} or unexpected:
        raise ValueError("Expected an M0 model checkpoint with encoder and emotion head weights.")

    for p in model.bert.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = False

    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_p = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"Model parameters: {trainable_p:,} trainable (count head) | {frozen_p:,} frozen (ViSoBERT + emotion head)")

    optimizer = AdamW(model.count_fc.parameters(), lr=cfg.get("lr", 1e-3))
    total_steps = len(train_loader) * epochs
    warmup_steps = len(train_loader) * cfg.get("warmup_epochs", 1)
    sched = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler(enabled=amp)

    best_f1, best_ep = -1.0, None
    history = []
    t0 = time.time()

    print(f"\nStarting Stage 2: Training Count Head for {epochs} epochs...")
    for ep in range(1, epochs + 1):
        model.eval()
        model.count_fc.train()
        losses = []
        for b in tqdm(train_loader, desc=f"epoch {ep}/{epochs}", leave=False):
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                with torch.no_grad():
                    out_bert = model.bert(input_ids=b["input_ids"].to(device),
                                          attention_mask=b["attention_mask"].to(device))
                    h = model.drop(out_bert.pooler_output)
                q_logits = model.count_fc(h)
                c_targets = cardinality_targets(b["targets"].to(device), K)
                loss = F.cross_entropy(q_logits, c_targets)

            scaler.scale(loss).backward()
            nn.utils.clip_grad_norm_(model.count_fc.parameters(), cfg.get("clip_grad", 1.0))
            scaler.step(optimizer)
            scaler.update()
            sched.step()
            losses.append(loss.item())

        vp, vq, vy = predict(model, eval_loader["val"], device, amp)
        pred = decode.d3(vp, vq)
        vf1 = f1_score(vy, pred, average="macro", zero_division=0)
        c_acc = float((vq.argmax(1) + 1 == np.clip(vy.sum(1), 1, K)).mean())

        h_info = {"epoch": ep, "train_count_loss": float(np.mean(losses)),
                  "val_macro_f1_d3": float(vf1), "val_count_acc": c_acc}
        history.append(h_info)
        print(f"epoch {ep}: train_count_loss={h_info['train_count_loss']:.4f} val_macroF1(D3)={vf1:.4f} count_acc={c_acc:.3f}")

        if vf1 > best_f1:
            best_f1 = vf1
            best_ep = ep
            torch.save(model.state_dict(), out / "best.pt")

    print(f"\nTraining completed in {time.time() - t0:.1f}s. Best epoch: {best_ep} (Val F1: {best_f1:.4f})")

    print(f"Evaluating checkpoint from epoch {best_ep} on test...", flush=True)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    vp, vq, vy = predict(model, eval_loader["val"], device, amp)
    tp, tq, ty = predict(model, eval_loader["test"], device, amp)

    arrays = {"val_probs": vp, "val_q": vq, "val_y": vy,
              "test_probs": tp, "test_q": tq, "test_y": ty}
    for n, arr in arrays.items():
        np.save(out / f"{n}.npy", arr)

    info = {
        "config": cfg,
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_ep,
        "best_val_macro_f1": best_f1,
        "n_params": trainable_p + frozen_p,
        "train_seconds": time.time() - t0,
        "device": str(device),
        "torch": torch.__version__,
        "history": history,
        "m0_source": str(m0_ckpt)
    }
    (out / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))

    res = evaluate_run(out, Y["train"])
    print("\n--- FINAL TEST RESULTS (M4 Two-Stage) ---")
    for k, v in res["test"].items():
        print(f"TEST {k:<22} macroF1={v['overall']['macro_f1']:.4f} wF1={v['overall']['weighted_f1']:.4f}")


if __name__ == "__main__":
    main()
