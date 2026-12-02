#!/usr/bin/env python3
"""Recall@50 and Hit@50 for every pipeline we have (cached scores, no GPU)."""
import os, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
from pathlib import Path
from run_baselines import load_records, build_corpus, per_record_metrics, aggregate

BGE = Path("../runs/bge_m3")
K_RRF = 60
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

ce20 = {(int(i), int(j)): float(v) for (i, j), v in
        zip(np.load(BGE / "filtered_rerank_scores.npz")["keys"],
            np.load(BGE / "filtered_rerank_scores.npz")["vals"])}
ce50 = ce20.copy()
z50 = np.load(BGE / "depth50_scores.npz")
for (i, j), v in zip(z50["keys"], z50["vals"]):
    ce50[(int(i), int(j))] = float(v)


def zs(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def fused(i, depth, alpha, pool_ranked):
    head = pool_ranked[:depth]
    s = zs(np.array([ce50[(i, int(j))] for j in head], dtype=np.float32))
    r = zs(rrf[i, head].astype(np.float32))
    order = np.argsort(-(alpha * s + (1 - alpha) * r), kind="stable")
    return np.concatenate([head[order], pool_ranked[depth:]])


def block(rks):
    rows = [per_record_metrics(rks[i], golds[i]) for i in range(N)]
    res = {k: aggregate(rows, k) for k in rows[0]}
    res["recall@50"] = 100 * float(np.mean(
        [np.isin(rks[i][:50], list(golds[i])).sum() / len(golds[i]) for i in range(N)]))
    for k in (10, 20, 50):
        res[f"hit@{k}"] = 100 * float(np.mean([1.0 if set(rks[i][:k]) & golds[i] else 0.0 for i in range(N)]))
    return res


pool = [allowed[i][np.argsort(-rrf[i, allowed[i]])] for i in range(N)]
unf = {}
for name, S in (("bm25 (unfiltered)", S_bm), ("bge-m3 (unfiltered)", S_bge), ("hybrid (unfiltered)", rrf)):
    unf[name] = [np.argsort(-S[i]) for i in range(N)]

pipes = {**unf,
         "filtered + RRF": pool,
         "filtered + depth20 α=0.5": [fused(i, 20, 0.5, pool[i]) for i in range(N)],
         "filtered + depth50 α=0.5": [fused(i, 50, 0.5, pool[i]) for i in range(N)],
         "filtered + depth50 α=0.6": [fused(i, 50, 0.6, pool[i]) for i in range(N)]}

out = {}
print(f"{'pipeline':28s} {'R@10':>6s} {'R@20':>6s} {'R@50':>6s} | {'Hit@10':>7s} {'Hit@20':>7s} {'Hit@50':>7s}")
for name, rks in pipes.items():
    res = block(rks)
    out[name] = res
    print(f"{name:28s} {res['recall@10']:6.2f} {res['recall@20']:6.2f} {res['recall@50']:6.2f} | "
          f"{res['hit@10']:7.2f} {res['hit@20']:7.2f} {res['hit@50']:7.2f}")
json.dump(out, open(BGE / "k50_metrics.json", "w"), indent=1)
print("\nwrote", BGE / "k50_metrics.json")
