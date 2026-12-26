#!/usr/bin/env python3
"""Crown fit prep — path-parameterized adaptation of probes/crown_t/t1_prep.py
(the known-good champion prep; SAME seed 20261112, SAME rng consumption order,
SAME stages). Differences from the original, by design: input is a raw f32
train file (n x 384, memmap) instead of the hdf5; no queries/gt export; the
payload is NOT re-written (the train file IS the payload — pq_vamana takes its
path directly). Outputs: rot_P.f32, est_meta.json, codes2bit.u8, dec_norm2.f32,
pq_codes.u8, pq_meta.json in <out_dir>.
Usage: fit_prep.py <train.f32> <out_dir> [n] [d]
GATE NOTE (pre-registered): cross-BLAS matmul ulps (Accelerate vs OpenBLAS) can
flip 2-bit rounding at exact .5 boundaries -> gold gate = graph edge_fnv equals
the champion's 232f16ac03727ae1; acceptable = fingerprint differs with a tiny
code-diff count (reported); anything else = FAIL loudly."""
import json
import os
import sys

import numpy as np

train_path, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 677305
d = int(sys.argv[4]) if len(sys.argv) > 4 else 384
rng = np.random.default_rng(20261112)
CH = 65536

X = np.memmap(train_path, dtype=np.float32, mode='r').reshape(n, d)

ENCODER = os.environ.get("YP_ENCODER", "qr")
print(f"rotation ({ENCODER}) ...", flush=True)
if ENCODER == "itq":
    # PHASE 2 remedy (2026-12-02, pre-registered): ITQ-trained rotation —
    # the campaign encoder lineage (train_itq_glove.py: PCA + corrected
    # Procrustes iterations). The from-scratch random-QR build measured
    # 0.90835 @ ef5120 vs the ITQ-built champion 0.95282 (encoder gap).
    # Trained on the row-normalized train (the module normalizes for
    # cosine); centering is TRAINING-INTERNAL only — the emitted rot_P is a
    # pure orthogonal matrix in the engine convention (r = x @ P.T, no
    # query-time centering; the per-dim mu/sd below absorb the mean).
    # General for any d.
    ITERS = int(os.environ.get("YP_ITQ_ITERS", "15"))
    SEED_ITQ = int(os.environ.get("YP_ITQ_SEED", "31337"))  # train_itq_glove lineage
    mu0 = np.asarray(X[:min(n, 400000)], dtype=np.float32).mean(0)
    Xc = (np.asarray(X, dtype=np.float32) - mu0[None, :]).astype(np.float32)
    C = (Xc.T @ Xc) / n
    _, evec = np.linalg.eigh(C)
    V = evec[:, ::-1].astype(np.float32)
    Xp = np.ascontiguousarray(Xc @ V)
    del Xc
    rng_itq = np.random.default_rng(SEED_ITQ)
    Wg = rng_itq.standard_normal((d, d)).astype(np.float32)
    Q_, _ = np.linalg.qr(Wg)
    R = Q_.astype(np.float32)
    for it in range(ITERS):
        XB = Xp @ R
        B = np.where(XB >= 0, 1.0, -1.0).astype(np.float32)
        U, _, Vt = np.linalg.svd(Xp.T @ B, full_matrices=False)
        R = (Vt.T @ U.T).astype(np.float32)
        print(f"  itq iter {it+1}/{ITERS}", flush=True)
    P = np.ascontiguousarray((V @ R).astype(np.float32))
    del Xp
else:
    G = rng.standard_normal((d, d))
    P, _ = np.linalg.qr(G)
    P = np.ascontiguousarray(P, dtype=np.float32)
P.tofile(f'{out}/rot_P.f32')

print("pass 1: mu/sd ...", flush=True)
s1 = np.zeros(d, np.float64); s2 = np.zeros(d, np.float64)
for s in range(0, n, CH):
    blk = np.asarray(X[s:s+CH], dtype=np.float32)
    r = blk @ P.T
    s1 += r.sum(axis=0); s2 += (r * r).sum(axis=0)
mu = (s1 / n).astype(np.float32)
var = (s2 / n - (s1 / n) ** 2).astype(np.float32)
sd = np.sqrt(np.maximum(var, 0)).astype(np.float32); sd[sd < 1e-6] = 1.0
with open(f'{out}/est_meta.json', 'w') as fh:
    json.dump({'d': d, 'mu': mu.tolist(), 'sigma': sd.tolist()}, fh)

print("pass 2: codes + dec_norm2 ...", flush=True)
codesf = open(f'{out}/codes2bit.u8', 'wb')
dn2f = open(f'{out}/dec_norm2.f32', 'wb')
for s in range(0, n, CH):
    blk = np.asarray(X[s:s+CH], dtype=np.float32)
    r = blk @ P.T
    z = np.clip(((r - mu[None, :]) / sd[None, :] + 1.5).round(), 0, 3).astype(np.uint8)
    c = np.zeros((len(blk), d // 4), dtype=np.uint8)
    for j in range(4):
        c |= (z[:, j::4] << (6 - 2 * j))
    codesf.write(c.tobytes())
    dec = mu[None, :] + (z.astype(np.float32) - 1.5) * sd[None, :]
    dn2 = (dec * dec).sum(axis=1).astype(np.float32)
    dn2f.write(dn2.tobytes())
    if s % (4 * CH) == 0:
        print(f"  pass2 {s+len(blk)}/{n}", flush=True)
codesf.close(); dn2f.close()

print("PQ pack (pq_fix lineage: ng=96, gd=4, lv=16, FRESH rng stream) ...", flush=True)
# Champion lineage receipt: the graph was built from pq_fix.py's pack (96 groups of
# 4 dims, 96B rows = 12 u64 words), NOT t1_prep's original 32-group pack. pq_fix
# re-seeds rng(20261112) with the idx choice as its FIRST draw — reproduced here.
rng = np.random.default_rng(20261112)
S = min(100000, n)  # hardening 2026-12-07: never sample more than the corpus
idx = rng.choice(n, S, replace=False)
sample = np.ascontiguousarray(X[idx])
groups, gd, lv = (d // 4) // 8 * 8, 4, 16  # PHASE2: runtime-d, largest multiple of 8 <= d/4 (pq_vamana loader oath: groups % 8 == 0; campaign glove = 48 covering 192/200 dims, yahoo = 96 == rehearsed path, bit-identical)
assert d % 4 == 0, "d must be a multiple of 4"
codes_pq = np.empty((n, groups), dtype=np.uint8)
cents = np.empty((groups, lv, gd), dtype=np.float32)
for g in range(groups):
    blk = sample[:, g*gd:(g+1)*gd]
    cent = blk[rng.choice(S, lv, replace=False)].copy()
    for _ in range(10):
        dd2 = ((blk[:, None, :] - cent[None, :, :])**2).sum(axis=2)
        asg = dd2.argmin(axis=1)
        for k in range(lv):
            m = asg == k
            if m.any():
                cent[k] = blk[m].mean(axis=0)
    full = np.empty((CH, gd), dtype=np.float32)
    for s in range(0, n, CH):
        full[:min(CH, n-s)] = X[s:s+CH, g*gd:(g+1)*gd]
        dd2 = ((full[:min(CH, n-s), None, :] - cent[None, :, :])**2).sum(axis=2)
        codes_pq[s:s+CH, g] = dd2.argmin(axis=1).astype(np.uint8)
    cents[g] = cent
    print(f"  PQ group {g+1}/{groups}", flush=True)
codes_pq.tofile(f'{out}/pq_codes.u8')
meta = {"n": n, "d": d, "groups": groups, "group_dims": gd, "levels": lv,
        "row_bytes": groups, "codes": f"{out}/pq_codes.u8",
        "centroids": cents.reshape(-1).tolist()}
with open(f'{out}/pq_meta.json', 'w') as fh:
    json.dump(meta, fh)
print("fit prep complete", flush=True)
