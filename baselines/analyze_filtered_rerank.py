#!/usr/bin/env python3
"""Metrics for the 'filter -> top-20 -> rerank' pipeline, from the cached CE scores
(runs/bge_m3/filtered_rerank_scores.npz). No GPU. Handles ragged pools."""
import os, sys, json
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
    rk = np.argsort(-S, axis=1)
    rrf[np.arange(N)[:, None], rk] += w

allowed = []
for r in recs:
    key = (str(r.get("ticker", "")), str(r.get("year", "")), str(r.get("doc_type", "")))
    allowed.append(np.flatnonzero((meta_arr[:, 0] == key[0]) & (meta_arr[:, 1] == key[1]) & (meta_arr[:, 2] == key[2])))

z = np.load(BGE / "filtered_rerank_scores.npz")
ce = {(int(i), int(j)): float(v) for (i, j), v in zip(z["keys"], z["vals"])}
print(f"records={N} corpus={M} pairs_cached={len(ce)} mean_cand={np.mean([len(a) for a in allowed]):.1f}")


def ordered(base, i):
    a = allowed[i]
    return a[np.argsort(-base[i, a])]


def assemble(base, i):
    full = ordered(base, i)
    head = full[:TOPK]
    cs = np.array([ce[(i, int(j))] for j in head], dtype=np.float32)
    head_rer = head[np.argsort(-cs, kind="stable")]
    return np.concatenate([head_rer, full[TOPK:]])


def block(rankings):
    rows = [per_record_metrics(rankings[i], golds[i]) for i in range(N)]
    res = {k: aggregate(rows, k) for k in rows[0]}
    for k in (1, 5, 10, 20):
        res[f"hit@{k}"] = 100 * float(np.mean([1.0 if set(rankings[i][:k]) & golds[i] else 0.0 for i in range(N)]))
    return res


rk = {
    "bge_filtered": [ordered(S_bge, i) for i in range(N)],
    "hybrid_filtered": [ordered(rrf, i) for i in range(N)],
    "bge_filtered+rerank": [assemble(S_bge, i) for i in range(N)],
    "hybrid_filtered+rerank": [assemble(rrf, i) for i in range(N)],
}
out = {"n_records": N, "mean_candidates": float(np.mean([len(a) for a in allowed])), "results": {}}
print("\n==== FILTERED POOL (mean 173 candidates) ====")
print(f"{'system':24s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s} {'R@20':>6s} {'MRR':>6s} {'nDCG@10':>8s} {'Hit@10':>7s}")
for name, r in rk.items():
    res = block(r)
    out["results"][name] = res
    print(f"{name:24s} " + " ".join(f"{res[c]:6.2f}" for c in
          ("recall@1", "recall@5", "recall@10", "recall@20", "mrr", "ndcg@10")) + f" {res['hit@10']:7.2f}")

json.dump(out, open(BGE / "filtered_rerank.json", "w"), indent=1)
print("\nwrote", BGE / "filtered_rerank.json")

# Reference rows for the comparison printout are read from the shipped result files
# (results/*.json); nothing is typed in here. Absent when run outside the repo layout.
REPO_RESULTS = Path(__file__).resolve().parents[1] / "results"
ref = {}
ext_file = REPO_RESULTS / "extras_hybrid_meta_strata.json"
if ext_file.exists():
    r = json.load(ext_file.open())["retrieval"]
    ref = {"bm25_unfiltered": r["bm25"], "bge_unfiltered": r["bge"],
           "hybrid_unfiltered": r["hybrid"], "bge_unfiltered+rerank": r["bge+rerank"]}
sp_file = REPO_RESULTS / "repro_sparse.json"
if sp_file.exists():
    ref["bm25_metadata_filtered"] = json.load(sp_file.open())["metadata_filtered"]["bm25"]
if ref:
    print("\n==== reference (from results/*.json) ====")
    for name, d in ref.items():
        print(f"{name:26s} R@10 {d['recall@10']:6.2f}  MRR {d['mrr']:6.2f}")
