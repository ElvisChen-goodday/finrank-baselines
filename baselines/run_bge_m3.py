#!/usr/bin/env python3
"""FinRank evaluation with BAAI/bge-m3 (embedding) + BAAI/bge-reranker-v2-m3 (rerank).

Mirrors the conventions of baselines/run_baselines.py exactly (imports its
build_corpus / per_record_metrics / inrec_metrics / pairwise_acc / aggregate,
same seed-42 random negatives), so the numbers are directly comparable to the
paper's Table 4/5.

  python run_bge_m3.py ../FinRank.jsonl ../runs/bge_m3
"""
import os, sys, json
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from pathlib import Path

from run_baselines import (load_records, build_corpus, per_record_metrics,
                           inrec_metrics, pairwise_acc, aggregate, SEED)

DATA = sys.argv[1] if len(sys.argv) > 1 else "../FinRank.jsonl"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "../runs/bge_m3")
OUT.mkdir(parents=True, exist_ok=True)
EMB = "BAAI/bge-m3"
RER = "BAAI/bge-reranker-v2-m3"
TOPK_RERANK = 20

recs = load_records(DATA)
texts, meta, index = build_corpus(recs)
golds = [{index[p["text"]] for p in r["passages"] if str(p["text"]).strip()} for r in recs]
hns = [[index[h["text"]] for h in r["hard_negatives"] if str(h["text"]).strip()] for r in recs]
queries = [r["question"] for r in recs]
N = len(recs)
print(f"records={N} corpus={len(texts)}", flush=True)

# ---- seed-42 random negatives, identical to run_baselines.py ----
rng = np.random.default_rng(SEED)
rand_negs = []
for i in range(N):
    pool = np.setdiff1d(np.arange(len(texts)), np.array(sorted(golds[i]), dtype=int))
    rand_negs.append(rng.choice(pool, size=max(len(hns[i]), 1), replace=False))


def retrieval_block(ranking):
    rows = [per_record_metrics(ranking[i], golds[i]) for i in range(N)]
    res = {k: aggregate(rows, k) for k in rows[0]}
    for k in (1, 5, 10, 20):
        res[f"hit@{k}"] = 100 * float(np.mean(
            [1.0 if set(ranking[i][:k]) & golds[i] else 0.0 for i in range(N)]))
    return res


def inrec_block(score_fn, label):
    mrrs, ndcgs, hn_accs, rd_accs = [], [], [], []
    per_rec = [None] * N
    for i in range(N):
        g = sorted(golds[i])
        if not g:
            continue
        sg = score_fn(i, g)
        if hns[i]:
            sh = score_fn(i, hns[i])
            mrr, nd = inrec_metrics(sg, sh)
            mrrs.append(mrr); ndcgs.append(nd); per_rec[i] = mrr
            hn_accs.append(pairwise_acc(sg, sh)[0])
        rd_accs.append(pairwise_acc(sg, score_fn(i, list(rand_negs[i])))[0])
    res = {"inrec_mrr": 100 * float(np.mean(mrrs)),
           "inrec_ndcg@5": 100 * float(np.mean(ndcgs)),
           "hn_acc": 100 * float(np.mean(hn_accs)),
           "rand_acc": 100 * float(np.mean(rd_accs))}
    print(f"  {label} inrec " + " ".join(f"{k}={v:.2f}" for k, v in res.items()), flush=True)
    return res, per_rec


# ================= 1) embedding =================
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder

print(f"[1] loading {EMB}", flush=True)
enc = SentenceTransformer(EMB, device="cuda" if torch.cuda.is_available() else "cpu")
results = {"model_embed": EMB, "model_rerank": RER, "n_records": N, "corpus_size": len(texts),
           "torch": torch.__version__, "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "variants": {}}

score_mats = {}
for msl in (512, 1024):
    enc.max_seq_length = msl
    print(f"[1] encoding at max_seq_length={msl}", flush=True)
    E_c = enc.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    E_q = enc.encode(queries, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    S = (E_q @ E_c.T).astype(np.float32)
    score_mats[msl] = S
    rk = np.argsort(-S, axis=1)
    ret = retrieval_block(rk)
    print(f"  bge-m3@{msl} retrieval " + " ".join(f"{k}={v:.2f}" for k, v in ret.items()), flush=True)
    results["variants"][str(msl)] = {"retrieval": ret}
    if msl == 1024:
        np.save(OUT / "scores_bge_m3_1024.npy", S)
        rk_best = rk
    if msl == 512:
        rk512 = rk
del enc
torch.cuda.empty_cache() if torch.cuda.is_available() else None

# in-record (embedding only) on the 1024 variant
S = score_mats[1024]
res_inrec, per_rec = inrec_block(lambda i, ids: S[i, ids], "bge-m3@1024")
results["variants"]["1024"]["inrec"] = res_inrec
results["variants"]["1024"]["inrec_per_record"] = per_rec

# ================= 2) rerank =================
print(f"[2] loading {RER}", flush=True)
ce = CrossEncoder(RER, max_length=1024, device="cuda" if torch.cuda.is_available() else "cpu")

print("[2] global rerank of bge-m3@1024 top-20", flush=True)
head_scores = []
for i in range(N):
    head = rk_best[i][:TOPK_RERANK]
    s = ce.predict([(queries[i], texts[j]) for j in head], batch_size=16, show_progress_bar=False)
    head_scores.append(np.asarray(s, dtype=np.float32))
np.save(OUT / "rerank_head_scores.npy", np.stack(head_scores))
rk_rer = []
for i in range(N):
    head = rk_best[i][:TOPK_RERANK]
    order = np.argsort(-head_scores[i], kind="stable")
    rk_rer.append(np.concatenate([head[order], rk_best[i][TOPK_RERANK:]]))
rk_rer = np.stack(rk_rer)
ret_rer = retrieval_block(rk_rer)
print("  bge-m3+reranker retrieval " + " ".join(f"{k}={v:.2f}" for k, v in ret_rer.items()), flush=True)
results["reranked_global_top20"] = ret_rer

print("[2] in-record rerank", flush=True)
ce_cache = {}


def ce_score(i, ids):
    missing = [j for j in ids if (i, j) not in ce_cache]
    if missing:
        s = ce.predict([(queries[i], texts[j]) for j in missing], batch_size=16, show_progress_bar=False)
        for j, v in zip(missing, s):
            ce_cache[(i, j)] = float(v)
    return np.array([ce_cache[(i, j)] for j in ids])


res_inrec_ce, per_rec_ce = inrec_block(ce_score, "bge-reranker")
results["rerank_inrec"] = res_inrec_ce
results["rerank_inrec_per_record"] = per_rec_ce

json.dump(results, open(OUT / "results_bge_m3.json", "w"), indent=1)

# ================= 3) summary vs paper =================
# Paper reference: numbers transcribed from the FinRank paper's Tables 4-5 (arXiv:2608.07400).
# These are NOT measured here; this block only writes the reference file results/paper_reference.json.
paper = {"tfidf": {"recall@10": 32.82, "mrr": 23.88, "ndcg@10": 21.93, "inrec_mrr": 80.35, "inrec_ndcg@5": 77.95, "hn_acc": 77.76, "rand_acc": 91.93},
         "bm25": {"recall@10": 32.10, "mrr": 23.78, "ndcg@10": 21.77, "inrec_mrr": 78.17, "inrec_ndcg@5": 75.40, "hn_acc": 74.78, "rand_acc": 87.79},
         "mpnet": {"recall@10": 31.77, "mrr": 22.24, "ndcg@10": 20.37, "inrec_mrr": 78.57, "inrec_ndcg@5": 74.74, "hn_acc": 74.45, "rand_acc": 93.74},
         "mpnet+CE": {"recall@10": 35.19, "mrr": 26.92, "ndcg@10": 24.58, "inrec_mrr": 79.81, "inrec_ndcg@5": 76.58, "hn_acc": 76.12, "rand_acc": 92.03},
         "bge_large": {"recall@10": 35.57, "mrr": 25.90, "ndcg@10": 23.78, "inrec_mrr": 79.07, "inrec_ndcg@5": 76.49, "hn_acc": 76.33, "rand_acc": 93.81},
         "e5_mistral": {"recall@10": 44.82, "mrr": 30.95, "ndcg@10": 29.65, "inrec_mrr": 83.60, "inrec_ndcg@5": 80.54, "hn_acc": 80.19, "rand_acc": 96.20}}
json.dump(paper, open(OUT / "paper_reference.json", "w"), indent=1)

rows = []
for name, key in [("bge-m3@512", ("variants", "512", "retrieval")),
                  ("bge-m3@1024", ("variants", "1024", "retrieval")),
                  ("bge-m3+rerank", ("reranked_global_top20",))]:
    d = results
    for k in key:
        d = d[k]
    rows.append((name, d))
print("\n==== RETRIEVAL ====")
print(f"{'system':16s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s} {'R@20':>6s} {'MRR':>6s} {'nDCG@10':>8s} {'Hit@10':>7s}")
for name, d in rows + [("paper:mpnet", {"recall@1": 6.54, "recall@5": 21.50, "recall@10": 31.77, "recall@20": 42.04, "mrr": 22.24, "ndcg@10": 20.37}),
                       ("paper:mpnet+CE", {"recall@1": 9.61, "recall@5": 27.47, "recall@10": 35.19, "recall@20": 42.04, "mrr": 26.92, "ndcg@10": 24.58}),
                       ("paper:e5-7B", {"recall@1": 10.06, "recall@5": 33.14, "recall@10": 44.82, "recall@20": 54.95, "mrr": 30.95, "ndcg@10": 29.65})]:
    print(f"{name:16s} " + " ".join(f"{d.get(c, float('nan')):6.2f}" for c in ("recall@1", "recall@5", "recall@10", "recall@20", "mrr", "ndcg@10")) + f" {d.get('hit@10', float('nan')):7.2f}")
print("\n==== IN-RECORD (L_r) ====")
print(f"{'system':16s} {'MRR':>7s} {'nDCG@5':>7s} {'hn_acc':>7s} {'rand_acc':>8s}")
for name, d in [("bge-m3", res_inrec), ("bge-m3+rerank", res_inrec_ce)]:
    print(f"{name:16s} " + " ".join(f"{d[c]:7.2f}" for c in ("inrec_mrr", "inrec_ndcg@5", "hn_acc", "rand_acc")))
for name in ("mpnet", "mpnet+CE", "bge_large", "e5_mistral"):
    d = paper[name]
    print(f"paper:{name:11s}"[:16] + " " + " ".join(f"{d[c]:7.2f}" for c in ("inrec_mrr", "inrec_ndcg@5", "hn_acc", "rand_acc")))
print("\nwrote", OUT / "results_bge_m3.json")
