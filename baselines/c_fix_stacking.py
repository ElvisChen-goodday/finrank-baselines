#!/usr/bin/env python3
"""Does the provenance header stack with score fusion on the C-class sample?
Compares, on the identical 310-record sample (110 C-class + 200 controls):
  base        : raw passage, alpha=1 (pure CE)
  meta        : [ticker|year|doc] header, alpha=1
  meta+fusion : [ticker|year|doc] header, alpha=0.5 blended with RRF
"""
import os, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
from pathlib import Path
from run_baselines import load_records, build_corpus, per_record_metrics, aggregate

BGE = Path("../runs/bge_m3")
TOPK, K_RRF = 20, 60
recs = load_records("../FinRank.jsonl")
texts, meta, index = build_corpus(recs)
golds = [{index[p["text"]] for p in r["passages"] if str(p["text"]).strip()} for r in recs]
N, M = len(recs), len(texts)
meta_arr = np.array(meta)
S_bm = np.load("../repro_sparse/score_cache.npz")["s_bm25"].astype(np.float32)
S_bge = np.load(BGE / "scores_bge_m3_1024.npy").astype(np.float32)
rrf = np.zeros((N, M), dtype=np.float32)
w = (1.0 / (K_RRF + np.arange(1, M + 1))).astype(np.float32)
for S in (S_bm, S_bge):
    rrf[np.arange(N)[:, None], np.argsort(-S, axis=1)] += w
allowed = []
for r in recs:
    key = (str(r.get("ticker", "")), str(r.get("year", "")), str(r.get("doc_type", "")))
    allowed.append(np.flatnonzero((meta_arr[:, 0] == key[0]) & (meta_arr[:, 1] == key[1]) & (meta_arr[:, 2] == key[2])))
head = [allowed[i][np.argsort(-rrf[i, allowed[i]])][:TOPK] for i in range(N)]

base = {(int(i), int(j)): float(v) for (i, j), v in
        zip(np.load(BGE / "filtered_rerank_scores.npz")["keys"],
            np.load(BGE / "filtered_rerank_scores.npz")["vals"])}
meta_s = {tuple(int(x) for x in k.split(",")): v for k, v in json.load(open(BGE / "c_fix_meta1024.json")).items()}
long_s = {tuple(int(x) for x in k.split(",")): v for k, v in json.load(open(BGE / "c_fix_long2048.json")).items()}

sample_records = sorted({i for i, _ in meta_s})
# identify C-class = base misses whose gold is inside the head
def order(i, scores, alpha):
    h = head[i]
    s = np.array([scores[(i, int(j))] for j in h], dtype=np.float32)
    if alpha >= 1.0:
        return h[np.argsort(-s, kind="stable")]
    s2 = (s - s.mean()) / (s.std() or 1)
    r = rrf[i, h].astype(np.float32)
    r2 = (r - r.mean()) / (r.std() or 1)
    return h[np.argsort(-(alpha * s2 + (1 - alpha) * r2), kind="stable")]


def hit(rk, i):
    return bool(set(rk[:10]) & golds[i])


C = [i for i in sample_records if not hit(order(i, base, 1.0), i) and set(head[i]) & golds[i]]
ctrl = [i for i in sample_records if i not in set(C)]
print(f"sample={len(sample_records)}  C-class={len(C)}  control={len(ctrl)}")
print(f"{'variant':22s} {'C hit@10':>10s} {'ctrl hit@10':>12s} {'net':>6s}")
rows = {}
for name, sc, a in (("base (raw, alpha=1)", base, 1.0),
                    ("meta header (alpha=1)", meta_s, 1.0),
                    ("meta header + fusion .5", meta_s, 0.5),
                    ("meta header + fusion .7", meta_s, 0.7),
                    ("long 2048 (alpha=1)", long_s, 1.0),
                    ("long 2048 + fusion .5", long_s, 0.5)):
    c = sum(1 for i in C if hit(order(i, sc, a), i))
    k = sum(1 for i in ctrl if hit(order(i, sc, a), i))
    rows[name] = {"C": c, "ctrl": k}
    print(f"{name:22s} {c:5d}/{len(C):<4d} {k:6d}/{len(ctrl):<5d} {c - (len(ctrl) - k):+6d}")
json.dump(rows, open(BGE / "c_fix_stacking.json", "w"), indent=1)
print("\nwrote", BGE / "c_fix_stacking.json")
