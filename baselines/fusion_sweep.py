#!/usr/bin/env python3
"""Can score fusion stop the reranker from pushing correct passages out of the top-10?
Sweep alpha on the cached top-20 CE scores of the filtered pool:
    score = alpha * z(CE) + (1 - alpha) * z(RRF)
No GPU needed."""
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
z = np.load(BGE / "filtered_rerank_scores.npz")
ce = {(int(i), int(j)): float(v) for (i, j), v in zip(z["keys"], z["vals"])}


def zs(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def build(alpha):
    out = []
    for i in range(N):
        full = allowed[i][np.argsort(-rrf[i, allowed[i]])]
        head = full[:TOPK]
        s_ce = zs(np.array([ce[(i, int(j))] for j in head], dtype=np.float32))
        s_rr = zs(rrf[i, head].astype(np.float32))
        order = np.argsort(-(alpha * s_ce + (1 - alpha) * s_rr), kind="stable")
        out.append(np.concatenate([head[order], full[TOPK:]]))
    return out


def block(rk):
    rows = [per_record_metrics(rk[i], golds[i]) for i in range(N)]
    res = {k: aggregate(rows, k) for k in rows[0]}
    for k in (1, 5, 10, 20):
        res[f"hit@{k}"] = 100 * float(np.mean([1.0 if set(rk[i][:k]) & golds[i] else 0.0 for i in range(N)]))
    return res


print(f"{'alpha(CE权重)':>14s} {'R@1':>6s} {'R@10':>6s} {'MRR':>6s} {'nDCG@10':>8s} {'Hit@10':>7s}")
res_all = {}
for a in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
    res = block(build(a))
    res_all[str(a)] = res
    print(f"{a:14.2f} " + " ".join(f"{res[c]:6.2f}" for c in ("recall@1", "recall@10", "mrr", "ndcg@10")) + f" {res['hit@10']:7.2f}")
json.dump(res_all, open(BGE / "fusion_sweep.json", "w"), indent=1)
print("\nwrote", BGE / "fusion_sweep.json")
