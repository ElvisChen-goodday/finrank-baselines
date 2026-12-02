#!/usr/bin/env python3
"""Three follow-up analyses on FinRank using cached score matrices (no GPU):

  (1) hybrid = BM25 + bge-m3 reciprocal-rank fusion (RRF, k=60)
  (2) metadata filter (ticker,year,doc_type) applied to bge-m3 and to the hybrid
  (3) stratification by provenance leakage in the query: does the question name
      the ticker / the filing year / any year?

Reuses run_baselines.py conventions (build_corpus, per_record_metrics, aggregate).
Inputs: ../FinRank.jsonl, ../repro_sparse/score_cache.npz (s_bm25),
        ../runs/bge_m3/scores_bge_m3_1024.npy, ../runs/bge_m3/rerank_head_scores.npy
"""
import os, sys, json, re
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
from pathlib import Path
from run_baselines import (load_records, build_corpus, per_record_metrics, aggregate)

DATA = sys.argv[1] if len(sys.argv) > 1 else "../FinRank.jsonl"
BGE = Path("../runs/bge_m3")

recs = load_records(DATA)
texts, meta, index = build_corpus(recs)
golds = [{index[p["text"]] for p in r["passages"] if str(p["text"]).strip()} for r in recs]
queries = [r["question"] for r in recs]
N, M = len(recs), len(texts)
meta_arr = np.array(meta)
print(f"records={N} corpus={M}", flush=True)

S_bm = np.load("../repro_sparse/score_cache.npz")["s_bm25"].astype(np.float32)
S_bge = np.load(BGE / "scores_bge_m3_1024.npy").astype(np.float32)
head_ce = np.load(BGE / "rerank_head_scores.npy").astype(np.float32)
assert S_bm.shape == S_bge.shape == (N, M), (S_bm.shape, S_bge.shape)

rk = {k: np.argsort(-s, axis=1) for k, s in (("bm25", S_bm), ("bge", S_bge))}

# ---------------- (1) RRF hybrid ----------------
K_RRF = 60
rrf = np.zeros((N, M), dtype=np.float32)
rrf[np.arange(N)[:, None], rk["bm25"]] += (1.0 / (K_RRF + np.arange(1, M + 1))).astype(np.float32)
rrf[np.arange(N)[:, None], rk["bge"]] += (1.0 / (K_RRF + np.arange(1, M + 1))).astype(np.float32)
rk["hybrid"] = np.argsort(-rrf, axis=1)

# ---------------- bge + rerank (reconstructed from cached CE scores) ----------------
TOPK = 20
rk_rer = []
for i in range(N):
    head = rk["bge"][i][:TOPK]
    order = np.argsort(-head_ce[i], kind="stable")
    rk_rer.append(np.concatenate([head[order], rk["bge"][i][TOPK:]]))
rk["bge+rerank"] = np.stack(rk_rer)


def block(rk_i):
    rows = [per_record_metrics(rk_i[i], golds[i]) for i in range(N)]
    res = {k: aggregate(rows, k) for k in rows[0]}
    for k in (1, 5, 10, 20):
        res[f"hit@{k}"] = 100 * float(np.mean(
            [1.0 if set(rk_i[i][:k]) & golds[i] else 0.0 for i in range(N)]))
    return res, rows


out = {"n_records": N, "corpus_size": M, "rrf_k": K_RRF}
summary = {}
for name in ("bm25", "bge", "hybrid", "bge+rerank"):
    summary[name], _ = block(rk[name])
for name in ("hybrid", "bge+rerank"):
    pass
out["retrieval"] = summary

print("\n==== (1) RETRIEVAL: bm25 / bge-m3 / RRF hybrid / bge+rerank ====")
print(f"{'system':14s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s} {'R@20':>6s} {'MRR':>6s} {'nDCG@10':>8s} {'Hit@10':>7s}")
for k, v in summary.items():
    print(f"{k:14s} " + " ".join(f"{v[c]:6.2f}" for c in ("recall@1", "recall@5", "recall@10", "recall@20", "mrr", "ndcg@10")) + f" {v['hit@10']:7.2f}")

# ---------------- (2) metadata filter ----------------
out["metadata_filtered"] = {}
print("\n==== (2) metadata filter (ticker,year,doc_type) ====")
for name in ("bm25", "bge", "hybrid", "bge+rerank"):
    src = S_bm if name == "bm25" else (rrf if name == "hybrid" else (S_bge if name == "bge" else None))
    elim, rows, sizes, lose_any, lose_all = [], [], [], 0, 0
    for i, r in enumerate(recs):
        key = (str(r.get("ticker", "")), str(r.get("year", "")), str(r.get("doc_type", "")))
        allowed = np.flatnonzero((meta_arr[:, 0] == key[0]) & (meta_arr[:, 1] == key[1]) & (meta_arr[:, 2] == key[2]))
        sizes.append(len(allowed))
        gids = np.array(sorted(golds[i]), dtype=int)
        kept = np.isin(gids, allowed).sum()
        lose_any += int(kept < len(gids)); lose_all += int(kept == 0)
        if name == "bge+rerank":
            # reuse cached CE scores for the head, bge score elsewhere
            s = np.full(M, -np.inf, dtype=np.float32)
            s[rk["bge"][i][:TOPK]] = head_ce[i]
            s[rk["bge"][i][TOPK:]] = S_bge[i, rk["bge"][i][TOPK:]]
        else:
            s = src[i]
        s = np.where(np.isin(np.arange(M), allowed), s, -np.inf)
        rows.append(per_record_metrics(np.argsort(-s), golds[i]))
    res = {k: aggregate(rows, k) for k in rows[0]}
    res["mean_candidates"] = float(np.mean(sizes))
    res["records_losing_any_gold"] = lose_any
    res["records_losing_all_golds"] = lose_all
    out["metadata_filtered"][name] = res
    print(f"{name:14s} R@1={res['recall@1']:.2f} R@5={res['recall@5']:.2f} R@10={res['recall@10']:.2f} "
          f"MRR={res['mrr']:.2f} nDCG@10={res['ndcg@10']:.2f} | cand={res['mean_candidates']:.0f} "
          f"gold_lost={lose_any}/{lose_all}")

# ---------------- (3) provenance leakage strata ----------------
def has_ticker(r):
    t = r["ticker"]
    return re.search(r"(?<![A-Za-z])" + re.escape(t) + r"(?![A-Za-z])", r["question"]) is not None


def has_own_year(r):
    return str(r["year"]) in r["question"]


def has_any_year(r):
    return re.search(r"\b(19|20)\d{2}\b", r["question"]) is not None


out["strata"] = {}
print("\n==== (3) provenance leakage: R@10 by whether the query names it ====")
print(f"{'group':26s} {'n':>5s} " + " ".join(f"{k:>13s}" for k in ("bm25", "bge", "hybrid", "bge+rerank")))
for gname, fn in (("query names ticker", has_ticker),
                  ("query names own year", has_own_year),
                  ("query names any year", has_any_year),
                  ("query names neither", lambda r: not has_ticker(r) and not has_own_year(r))):
    ix = [i for i, r in enumerate(recs) if fn(r)]
    if not ix:
        continue
    row = {}
    for name in ("bm25", "bge", "hybrid", "bge+rerank"):
        rows = [per_record_metrics(rk[name][i], golds[i]) for i in ix]
        row[name] = {k: aggregate(rows, k) for k in ("recall@1", "recall@10", "mrr", "ndcg@10")}
    out["strata"][gname] = {"n": len(ix), **row}
    print(f"{gname:26s} {len(ix):5d} " + " ".join(
        f"{row[k]['recall@10']:6.2f}/{row[k]['mrr']:5.2f}" for k in ("bm25", "bge", "hybrid", "bge+rerank")))

# complementary splits (each condition and its negation)
print("\n  [complement]" + " " * 17)
for gname, ix in (("no ticker", [i for i, r in enumerate(recs) if not has_ticker(r)]),
                  ("has ticker", [i for i, r in enumerate(recs) if has_ticker(r)])):
    row = {}
    for name in ("bm25", "bge", "hybrid", "bge+rerank"):
        rows = [per_record_metrics(rk[name][i], golds[i]) for i in ix]
        row[name] = {k: aggregate(rows, k) for k in ("recall@1", "recall@10", "mrr")}
    out["strata"][gname] = {"n": len(ix), **row}
    print(f"{gname:26s} {len(ix):5d} " + " ".join(f"{row[k]['recall@10']:6.2f}/{row[k]['mrr']:5.2f}" for k in ("bm25", "bge", "hybrid", "bge+rerank")))

json.dump(out, open(BGE / "extras_hybrid_meta_strata.json", "w"), indent=1)
print("\nwrote", BGE / "extras_hybrid_meta_strata.json")
