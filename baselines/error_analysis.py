#!/usr/bin/env python3
"""Error analysis: decompose Hit@10 failures of the best pipeline
(hybrid RRF -> metadata filter -> top-20 -> bge-reranker) into causes:

  A gold lost by the metadata filter   (no gold left in the 173-candidate pool)
  B gold in pool but beyond top-20     (first-stage recall failure; rerank never sees it)
  C gold inside top-20 but pushed out  (rerank failure)

Also reports the same decomposition for the unfiltered bge-m3+rerank pipeline,
how much of B would be rescued by reranking top-50 instead of top-20, and the
sector / difficulty / evidence-scope profile of the failures.
"""
import os, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import collections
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
    allowed.append(set(np.flatnonzero((meta_arr[:, 0] == key[0]) & (meta_arr[:, 1] == key[1]) & (meta_arr[:, 2] == key[2])).tolist()))

z = np.load(BGE / "filtered_rerank_scores.npz")
ce = {(int(i), int(j)): float(v) for (i, j), v in zip(z["keys"], z["vals"])}
head_ce_unf = np.load(BGE / "rerank_head_scores.npy").astype(np.float32)


def order_within(base, i, pool):
    a = np.array(sorted(pool), dtype=int)
    return a[np.argsort(-base[i, a])]


def rank_of_best_gold(ranking, i):
    for pos, j in enumerate(ranking, 1):
        if j in golds[i]:
            return pos
    return None


def analyse(kind):
    """kind: 'filtered' (best pipeline) or 'unfiltered'"""
    stats = collections.Counter()
    detail = []
    for i in range(N):
        if kind == "filtered":
            pool = allowed[i]
            pool_size = len(pool)
            if not (golds[i] & pool):
                stats["A_gold_not_in_pool"] += 1
                detail.append((i, "A", None, None, pool_size))
                continue
            first = order_within(rrf, i, pool)                    # first-stage ranking
            head = first[:TOPK]
            cs = np.array([ce[(i, int(j))] for j in head], dtype=np.float32)
            head_r = head[np.argsort(-cs, kind="stable")]
            final = np.concatenate([head_r, first[TOPK:]])
            pool_rank = rank_of_best_gold(first, i)
            final_rank = rank_of_best_gold(final, i)
        else:
            pool_size = M
            first = np.argsort(-S_bge[i])
            head = first[:TOPK]
            cs = head_ce_unf[i]
            head_r = head[np.argsort(-cs, kind="stable")]
            final = np.concatenate([head_r, first[TOPK:]])
            pool_rank = rank_of_best_gold(first, i)
            final_rank = rank_of_best_gold(final, i)

        if final_rank is not None and final_rank <= 10:
            stats["ok_hit@10"] += 1
            continue
        if pool_rank is not None and pool_rank > TOPK:
            stats["B_gold_beyond_top20"] += 1
            detail.append((i, "B", pool_rank, final_rank, pool_size))
        else:
            stats["C_gold_in_head_pushed_out"] += 1
            detail.append((i, "C", pool_rank, final_rank, pool_size))
    return stats, detail


for kind in ("filtered", "unfiltered"):
    stats, detail = analyse(kind)
    fails = sum(v for k, v in stats.items() if k != "ok_hit@10")
    print(f"\n==== {kind.upper()} pipeline: {stats['ok_hit@10']} hit / {fails} misses of {N} ====")
    for k in ("A_gold_not_in_pool", "B_gold_beyond_top20", "C_gold_in_head_pushed_out"):
        if stats[k]:
            print(f"  {k:26s} {stats[k]:4d}  ({100*stats[k]/max(fails,1):5.1f}% of misses, {100*stats[k]/N:4.1f}% of all)")
    if kind == "filtered":
        b_ranks = [d[2] for d in detail if d[1] == "B"]
        if b_ranks:
            for th in (50, 100, 200):
                print(f"    of B, best gold within pool rank <= {th:3d}: {sum(1 for r in b_ranks if r <= th):4d}")
            print(f"    B pool-rank percentiles: p25={np.percentile(b_ranks,25):.0f} median={np.median(b_ranks):.0f} p75={np.percentile(b_ranks,75):.0f} max={max(b_ranks)}")
        c = [d for d in detail if d[1] == "C"]
        if c:
            pushed = sum(1 for d in c if d[2] is not None and d[2] <= 10)
            print(f"    of C, gold was already inside top-10 before rerank (rerank pushed it out): {pushed}")
            print(f"    C final ranks: {collections.Counter([d[3] for d in c]).most_common(6)}")
        # failure profile
        fid = [d[0] for d in detail]
        print("    failure profile: "
              f"sector={dict(collections.Counter(recs[i]['industry'] for i in fid))}")
        print("                    "
              f"difficulty={dict(collections.Counter(recs[i]['difficulty'] for i in fid))}")
        print("                    "
              f"passage_type={dict(collections.Counter(recs[i]['passage_type'] for i in fid))}")
        nb = [i for i in range(N) if i not in set(fid)]
        print("    baseline profile: "
              f"sector={dict(collections.Counter(recs[i]['industry'] for i in nb))}")
        json.dump([{"record": recs[d[0]]["question_id"], "cause": d[1], "pool_rank": d[2],
                    "final_rank": d[3], "pool_size": d[4]} for d in detail],
                  open(BGE / "error_analysis.json", "w"), indent=1)
        print("    wrote", BGE / "error_analysis.json")

# how many misses are "recall-bound" vs "rerank-bound" overall
stats_f, detail_f = analyse("filtered")
b = sum(1 for d in detail_f if d[1] == "B"); c = sum(1 for d in detail_f if d[1] == "C"); a = sum(1 for d in detail_f if d[1] == "A")
print(f"\nSUMMARY (best pipeline): recall-bound(B)={b}  rerank-bound(C)={c}  filter-bound(A)={a}")
print(f"  => improving the first-stage recall (deeper rerank / better retriever) can address at most {b} misses;")
print(f"     improving the reranker can address at most {c} misses.")
