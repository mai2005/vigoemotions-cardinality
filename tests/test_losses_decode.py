"""Run from the repo root:  python tests/test_losses_decode.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch

from src import decode
from src.evaluate import count_head_metrics
from src.losses import cardinality_targets, compute_loss, expected_k

torch.manual_seed(0)
B, K = 6, 5
y = torch.zeros(B, 28)
for i, n in enumerate([1, 2, 3, 4, 5, 2]):
    y[i, torch.randperm(28)[:n]] = 1
assert cardinality_targets(y, K).tolist() == [0, 1, 2, 3, 4, 1]
pw = torch.full((28,), 5.0)

z = torch.randn(B, 28)
l0, p0 = compute_loss(z, None, y, pw)
assert torch.allclose(l0, torch.nn.functional.binary_cross_entropy_with_logits(z, y, pos_weight=pw)) and set(p0) == {"wbce"}

ql = torch.randn(B, K)
l1, p1 = compute_loss(z, ql, y, pw, lam=0.5, mu=0.0)
l2, p2 = compute_loss(z, ql, y, pw, lam=0.5, mu=0.3)
assert torch.allclose(l2 - l1, 0.3 * p2["cons"], atol=1e-6)
assert torch.allclose(l1, p1["wbce"] + 0.5 * p1["count_ce"], atol=1e-6)

q = torch.softmax(torch.tensor([[0.0, 0.0, 5.0, -9.0, -9.0]]).repeat(B, 1), -1)
ek = expected_k(q)
zz = torch.zeros(B, 28)
tgt = ek / 28
zz = torch.log(tgt / (1 - tgt)).unsqueeze(1).repeat(1, 28)
_, pc = compute_loss(zz, torch.log(q), y, pw, 0.0, 1.0)
assert pc["cons"] < 1e-8, pc["cons"]

z2 = torch.randn(B, 28, requires_grad=True); q2 = torch.randn(B, K, requires_grad=True)
compute_loss(z2, q2, y, pw, 0.0, 1.0)[0].backward()
assert z2.grad.abs().sum() > 0 and q2.grad.abs().sum() > 0

l3, p3 = compute_loss(z, None, y, pw, mu=0.5)
c_gold = y.sum(1).clamp(1, 5)
assert torch.allclose(p3["cons"], ((torch.sigmoid(z).sum(1) - c_gold) ** 2).mean())
assert torch.allclose(l3, p3["wbce"] + 0.5 * p3["cons"], atol=1e-6)

l_ord, p_ord = compute_loss(z, ql, y, pw, lam=0.5, ord_weight=0.2, count_smoothing=0.1)
assert "count_ord" in p_ord and l_ord > 0

P = np.random.RandomState(0).rand(B, 28)
Q = np.eye(K)[[0, 1, 2, 3, 4, 2]]
for dec in (decode.d3, decode.d4):
    pred = dec(P, Q)
    assert (pred.sum(1) == np.array([1, 2, 3, 4, 5, 3])).all()
    for i in range(B):
        assert set(np.flatnonzero(pred[i])) == set(np.argsort(-P[i])[: pred[i].sum()])
assert (decode.apply_d5(P, Q, 0.99).sum(1) >= 1).all()
m = count_head_metrics(y.numpy(), Q)
assert 0 <= m["acc"] <= 1 and np.array(m["confusion_gold_by_pred"]).sum() == B
print("OK: losses, decoders and count-head metrics")
