#!/usr/bin/env python3
"""Corrected pipeline: metadata filter FIRST, then rerank the filtered top-20.

Also reranks the RRF hybrid's filtered top-20, so we can see how much a modern
568M reranker still buys inside the narrow 173-candidate pool.

Pairs are de-duplicated across both pipelines and scored once on GPU.
Conventions identical to run_baselines.py (same gold/HN ids, -inf outside the
allowed set so golds lost by the filter count as missed, as the paper does).
"""
import os, sys, json, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from pathlib import Path
from run_baselines import load_records, build_corpus, per_record_metrics, aggregate

DATA = sys.argv[1] if len(sys.argv) > 1 else "../FinRank.jsonl"
BGE = Path("../runs/bge_m3")
TOPK = 20
K_RRF = 60
RER = "BAAI/bge-reranker-v2-m3"

recs = load_records(DATA)
texts, meta, index = build_corpus(recs)
golds = [{index[p["text"]] for p in r["passages"] if str(p["text"]).strip()} for r in recs]
queries = [r["question"] for r in recs]
N, M = len(recs), len(texts)
meta_arr = np.array(meta)
print(f"records={N} corpus={M}", flush=True)

S_bm = np.load("../repro_sparse/score_cache.npz")["s_bm25"].astype(np.float32)
S_bge = np.load(BGE / "scores_bge_m3_1024.npy").astype(np.float32)

# RRF hybrid, same as analyze_bge_extras.py
rrf = np.zeros((N, M), dtype=np.float32)
rk_bm = np.argsort(-S_bm, axis=1)
rk_bge = np.argsort(-S_bge, axis=1)
w = (1.0 / (K_RRF + np.arange(1, M + 1))).astype(np.float32)
rrf[np.arange(N)[:, None], rk_bm] += w
rrf[np.arange(N)[:, None], rk_bge] += w

allowed = []
for i, r in enumerate(recs):
    key = (str(r.get("ticker", "")), str(r.get("year", "")), str(r.get("doc_type", "")))
    allowed.append(np.flatnonzero((meta_arr[:, 0] == key[0]) & (meta_arr[:, 1] == key[1]) & (meta_arr[:, 2] == key[2])))
print(f"mean candidates per record: {np.mean([len(a) for a in allowed]):.1f}", flush=True)


def filtered_ranking(base, i):
    """order the record's allowed candidates by base score"""
    a = allowed[i]
    return a[np.argsort(-base[i, a])]


# heads to rerank: top-20 within the filtered pool, for bge-m3 and for hybrid
heads = {"bge": [], "hybrid": []}
for i in range(N):
    heads["bge"].append(filtered_ranking(S_bge, i)[:TOPK])
    heads["hybrid"].append(filtered_ranking(rrf, i)[:TOPK])

pairs = {}
for kind in heads:
    for i in range(N):
        for j in heads[kind][i]:
            pairs[(i, int(j))] = None
print(f"unique (query,passage) pairs to score: {len(pairs)}", flush=True)

import torch
from sentence_transformers import CrossEncoder

t0 = time.time()
ce = CrossEncoder(RER, max_length=1024, device="cuda" if torch.cuda.is_available() else "cpu")
keys = list(pairs.keys())
B = 16
for s in range(0, len(keys), B):
    chunk = keys[s:s + B]
    vals = ce.predict([(queries[i], texts[j]) for i, j in chunk], batch_size=B, show_progress_bar=False)
    for k, v in zip(chunk, vals):
        pairs[k] = float(v)
    if s % (B * 40) == 0:
        el = time.time() - t0
        done = min(s + B, len(keys))
        print(f"  scored {done}/{len(keys)}  {el:.0f}s  eta {el/done*(len(keys)-done):.0f}s", flush=True)
print(f"rerank done in {time.time()-t0:.0f}s", flush=True)
np.savez_compressed(BGE / "filtered_rerank_scores.npz",
                    keys=np.array(keys, dtype=np.int32),
                    vals=np.array([pairs[k] for k in keys], dtype=np.float32))


def assemble(base, i, kind):
    """filtered order: CE over the reranked head, base score elsewhere"""
    head = list(heads[kind][i])
    ce_s = np.array([pairs[(i, int(j))] for j in head], dtype=np.float32)
    order = head[np.argsort(-ce_s, kind="stable")]
    rest = [j for j in filtered_ranking(base, i) if j not in set(head)]
    return np.concatenate([order, np.array(rest, dtype=np.int64)])


def block(rk_i):
    rows = [per_record_metrics(rk_i[i], golds[i]) for i in range(N)]
    res = {k: aggregate(rows, k) for k in rows[0]}
    for k in (1, 5, 10, 20):
        res[f"hit@{k}"] = 100 * float(np.mean([1.0 if set(rk_i[i][:k]) & golds[i] else 0.0 for i in range(N)]))
    return res


rk = {}
rk["bge_filtered"] = np.stack([filtered_ranking(S_bge, i) for i in range(N)])
rk["hybrid_filtered"] = np.stack([filtered_ranking(rrf, i) for i in range(N)])
rk["bge_filtered+rerank"] = np.stack([assemble(S_bge, i, "bge") for i in range(N)])
rk["hybrid_filtered+rerank"] = np.stack([assemble(rrf, i, "hybrid") for i in range(N)])

out = {"n_records": N, "corpus_size": M, "mean_candidates": float(np.mean([len(a) for a in allowed])),
       "pairs_scored": len(pairs), "reranker": RER, "topk_reranked": TOPK, "rrf_k": K_RRF, "results": {}}
print("\n==== FILTERED POOL (mean 173 candidates), rerank order = filter -> top20 -> rerank ====")
print(f"{'system':24s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s} {'R@20':>6s} {'MRR':>6s} {'nDCG@10':>8s} {'Hit@10':>7s}")
for name, r in rk.items():
    res = block(r)
    out["results"][name] = res
    print(f"{name:24s} " + " ".join(f"{res[c]:6.2f}" for c in
          ("recall@1", "recall@5", "recall@10", "recall@20", "mrr", "ndcg@10")) + f" {res['hit@10']:7.2f}")
    json.dump(out, open(BGE / "filtered_rerank.json", "w"), indent=1)
print("\nwrote", BGE / "filtered_rerank.json")
