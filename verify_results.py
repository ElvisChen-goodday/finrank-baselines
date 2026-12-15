#!/usr/bin/env python3
"""Recompute every number quoted in README.md from results/*.json only.

No model, no dataset, no GPU: reads the shipped result files and checks that each
value shown in the README is what the file actually contains (rounded to 2 dp),
plus derived counts/deltas (error split, percentage shares, gains).

    python verify_results.py            # exit 0 if every check passes
    python verify_results.py -v         # also print the source expression

Path resolution is relative to this file, so it can be run from anywhere.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def load(name):
    with (RES / name).open(encoding="utf-8") as f:
        return json.load(f)


FILES = {}
for _name in (
    "repro_sparse.json",
    "paper_reference.json",
    "results_bge_m3.json",
    "extras_hybrid_meta_strata.json",
    "filtered_rerank.json",
    "fusion_sweep.json",
    "depth50_fusion.json",
    "header_depth_results.json",
    "reranker_swap_qwen3.json",
    "text_recall_pipeline.json",
    "k50_metrics.json",
    "error_analysis.json",
    "c_fix_experiments.json",
    "c_fix_context_meta.json",
    "c_fix_stacking.json",
    "ablations.json",
    "upstream_release_results.json",
):
    FILES[_name] = load(_name)

# (section, label, file, accessor, expected_display)
CHECKS = [
    # ---------- dataset ----------
    ("dataset", "records", "repro_sparse.json", lambda d: d["n_records"], "1185"),
    ("dataset", "corpus passages", "repro_sparse.json", lambda d: d["corpus_size"], "5230"),
    ("dataset", "n 10-K", "ablations.json", lambda d: d["doc_type"]["10-K"], "1048"),
    ("dataset", "n 10-Q", "ablations.json", lambda d: d["doc_type"]["10-Q"], "137"),
    ("dataset", "n Qualitative", "ablations.json", lambda d: d["reasoning_type"]["Qualitative"], "809"),
    ("dataset", "n Quantitative", "ablations.json", lambda d: d["reasoning_type"]["Quantitative"], "376"),
    ("dataset", "n Easy", "ablations.json", lambda d: d["difficulty"]["Easy"], "363"),
    ("dataset", "n Medium", "ablations.json", lambda d: d["difficulty"]["Medium"], "484"),
    ("dataset", "n Hard", "ablations.json", lambda d: d["difficulty"]["Hard"], "338"),
    ("dataset", "n Single-Passage", "ablations.json", lambda d: d["passage_type"]["Single-Passage"], "409"),
    ("dataset", "n Multi-Passage", "ablations.json", lambda d: d["passage_type"]["Multi-Passage"], "304"),
    ("dataset", "n Two-Passage", "ablations.json", lambda d: d["passage_type"]["Two-Passage"], "472"),

    # ---------- 1) sparse reproduction (ours) ----------
    ("sparse", "TF-IDF R@10", "repro_sparse.json", lambda d: d["models"]["tfidf"]["recall@10"], "33.01"),
    ("sparse", "TF-IDF MRR", "repro_sparse.json", lambda d: d["models"]["tfidf"]["mrr"], "23.87"),
    ("sparse", "TF-IDF nDCG@10", "repro_sparse.json", lambda d: d["models"]["tfidf"]["ndcg@10"], "22.02"),
    ("sparse", "BM25 R@10", "repro_sparse.json", lambda d: d["models"]["bm25"]["recall@10"], "32.03"),
    ("sparse", "BM25 MRR", "repro_sparse.json", lambda d: d["models"]["bm25"]["mrr"], "23.92"),
    ("sparse", "BM25 nDCG@10", "repro_sparse.json", lambda d: d["models"]["bm25"]["ndcg@10"], "21.79"),
    ("sparse", "TF-IDF inrec MRR", "repro_sparse.json", lambda d: d["models"]["tfidf"]["inrec_mrr"], "80.35"),
    ("sparse", "TF-IDF inrec nDCG@5", "repro_sparse.json", lambda d: d["models"]["tfidf"]["inrec_ndcg@5"], "77.95"),
    ("sparse", "TF-IDF hn_acc", "repro_sparse.json", lambda d: d["models"]["tfidf"]["hn_acc"], "77.76"),
    ("sparse", "TF-IDF rand_acc", "repro_sparse.json", lambda d: d["models"]["tfidf"]["rand_acc"], "91.93"),
    ("sparse", "BM25 inrec MRR", "repro_sparse.json", lambda d: d["models"]["bm25"]["inrec_mrr"], "78.17"),
    ("sparse", "BM25 inrec nDCG@5", "repro_sparse.json", lambda d: d["models"]["bm25"]["inrec_ndcg@5"], "75.40"),
    ("sparse", "BM25 hn_acc", "repro_sparse.json", lambda d: d["models"]["bm25"]["hn_acc"], "74.78"),
    ("sparse", "BM25 rand_acc", "repro_sparse.json", lambda d: d["models"]["bm25"]["rand_acc"], "87.79"),
    ("sparse", "query_rewrite n", "repro_sparse.json", lambda d: d["query_rewrite"]["n"], "819"),
    ("sparse", "rewrite TF-IDF raw R@10", "repro_sparse.json",
     lambda d: d["query_rewrite"]["tfidf"]["raw"]["recall@10"], "32.41"),
    ("sparse", "rewrite TF-IDF +rewrites R@10", "repro_sparse.json",
     lambda d: d["query_rewrite"]["tfidf"]["with_rewrites"]["recall@10"], "41.29"),
    ("sparse", "rewrite BM25 raw R@10", "repro_sparse.json",
     lambda d: d["query_rewrite"]["bm25"]["raw"]["recall@10"], "29.87"),
    ("sparse", "rewrite BM25 +rewrites R@10", "repro_sparse.json",
     lambda d: d["query_rewrite"]["bm25"]["with_rewrites"]["recall@10"], "38.80"),
    ("sparse", "oracle-filtered BM25 R@10", "repro_sparse.json",
     lambda d: d["metadata_filtered"]["bm25"]["recall@10"], "54.85"),
    ("sparse", "oracle-filtered BM25 MRR", "repro_sparse.json",
     lambda d: d["metadata_filtered"]["bm25"]["mrr"], "41.74"),
    ("sparse", "oracle mean candidates", "repro_sparse.json",
     lambda d: d["metadata_filtered"]["mean_candidates"], "172.95"),
    ("sparse", "oracle hard-neg eliminated %", "repro_sparse.json",
     lambda d: d["metadata_filtered"]["hn_eliminated_pct"], "92.87"),
    ("sparse", "oracle records losing any gold", "repro_sparse.json",
     lambda d: d["metadata_filtered"]["records_losing_any_gold"], "33"),
    ("sparse", "oracle records losing all gold", "repro_sparse.json",
     lambda d: d["metadata_filtered"]["records_losing_all_golds"], "2"),

    # ---------- paper reference table ----------
    ("paper", "TF-IDF R@10", "paper_reference.json", lambda d: d["tfidf"]["recall@10"], "32.82"),
    ("paper", "TF-IDF MRR", "paper_reference.json", lambda d: d["tfidf"]["mrr"], "23.88"),
    ("paper", "BM25 R@10", "paper_reference.json", lambda d: d["bm25"]["recall@10"], "32.10"),
    ("paper", "BM25 MRR", "paper_reference.json", lambda d: d["bm25"]["mrr"], "23.78"),
    ("paper", "mpnet R@10", "paper_reference.json", lambda d: d["mpnet"]["recall@10"], "31.77"),
    ("paper", "mpnet MRR", "paper_reference.json", lambda d: d["mpnet"]["mrr"], "22.24"),
    ("paper", "mpnet+CE R@10", "paper_reference.json", lambda d: d["mpnet+CE"]["recall@10"], "35.19"),
    ("paper", "mpnet+CE MRR", "paper_reference.json", lambda d: d["mpnet+CE"]["mrr"], "26.92"),
    ("paper", "mpnet inrec MRR", "paper_reference.json", lambda d: d["mpnet"]["inrec_mrr"], "78.57"),
    ("paper", "mpnet+CE inrec MRR", "paper_reference.json", lambda d: d["mpnet+CE"]["inrec_mrr"], "79.81"),
    ("paper", "mpnet+CE inrec nDCG@5", "paper_reference.json", lambda d: d["mpnet+CE"]["inrec_ndcg@5"], "76.58"),
    ("paper", "mpnet+CE hn_acc", "paper_reference.json", lambda d: d["mpnet+CE"]["hn_acc"], "76.12"),
    ("paper", "bge-large R@10", "paper_reference.json", lambda d: d["bge_large"]["recall@10"], "35.57"),
    ("paper", "e5-mistral R@10", "paper_reference.json", lambda d: d["e5_mistral"]["recall@10"], "44.82"),

    ("sparse", "upstream release filtered BM25 R@10", "upstream_release_results.json",
     lambda d: d["metadata_filtered"]["bm25"]["recall@10"], "55.00"),

    # ---------- 2) BGE-M3 ours ----------
    ("bge", "bge-m3@512 R@10", "results_bge_m3.json",
     lambda d: d["variants"]["512"]["retrieval"]["recall@10"], "37.41"),
    ("bge", "bge-m3@1024 R@10", "results_bge_m3.json",
     lambda d: d["variants"]["1024"]["retrieval"]["recall@10"], "38.32"),
    ("bge", "bge-m3@1024 MRR", "results_bge_m3.json",
     lambda d: d["variants"]["1024"]["retrieval"]["mrr"], "26.40"),
    ("bge", "bge-m3 rerank R@10", "results_bge_m3.json",
     lambda d: d["reranked_global_top20"]["recall@10"], "40.79"),
    ("bge", "bge-m3 rerank MRR", "results_bge_m3.json",
     lambda d: d["reranked_global_top20"]["mrr"], "29.11"),
    ("bge", "bge-m3 inrec MRR", "results_bge_m3.json",
     lambda d: d["variants"]["1024"]["inrec"]["inrec_mrr"], "82.96"),
    ("bge", "bge-m3 inrec nDCG@5", "results_bge_m3.json",
     lambda d: d["variants"]["1024"]["inrec"]["inrec_ndcg@5"], "80.29"),
    ("bge", "bge-m3 hn_acc", "results_bge_m3.json",
     lambda d: d["variants"]["1024"]["inrec"]["hn_acc"], "80.30"),
    ("bge", "bge-m3 rand_acc", "results_bge_m3.json",
     lambda d: d["variants"]["1024"]["inrec"]["rand_acc"], "94.90"),
    ("bge", "bge-m3 rerank inrec MRR", "results_bge_m3.json",
     lambda d: d["rerank_inrec"]["inrec_mrr"], "86.87"),
    ("bge", "bge-m3 rerank inrec nDCG@5", "results_bge_m3.json",
     lambda d: d["rerank_inrec"]["inrec_ndcg@5"], "84.29"),
    ("bge", "bge-m3 rerank hn_acc", "results_bge_m3.json",
     lambda d: d["rerank_inrec"]["hn_acc"], "83.69"),
    ("bge", "bge-m3 rerank rand_acc", "results_bge_m3.json",
     lambda d: d["rerank_inrec"]["rand_acc"], "95.71"),

    # ---------- 3) hybrid RRF + metadata filter ----------
    ("hybrid", "unfiltered BM25 R@10", "extras_hybrid_meta_strata.json",
     lambda d: d["retrieval"]["bm25"]["recall@10"], "32.03"),
    ("hybrid", "unfiltered hybrid MRR", "extras_hybrid_meta_strata.json",
     lambda d: d["retrieval"]["hybrid"]["mrr"], "27.79"),
    ("hybrid", "unfiltered BGE R@10", "extras_hybrid_meta_strata.json",
     lambda d: d["retrieval"]["bge"]["recall@10"], "38.32"),
    ("hybrid", "unfiltered hybrid R@10", "extras_hybrid_meta_strata.json",
     lambda d: d["retrieval"]["hybrid"]["recall@10"], "37.91"),
    ("hybrid", "unfiltered bge+rerank R@10", "extras_hybrid_meta_strata.json",
     lambda d: d["retrieval"]["bge+rerank"]["recall@10"], "40.79"),
    ("filter", "filtered BM25 R@10", "extras_hybrid_meta_strata.json",
     lambda d: d["metadata_filtered"]["bm25"]["recall@10"], "54.85"),
    ("filter", "filtered BGE R@10", "extras_hybrid_meta_strata.json",
     lambda d: d["metadata_filtered"]["bge"]["recall@10"], "57.57"),
    ("filter", "filtered hybrid R@10", "extras_hybrid_meta_strata.json",
     lambda d: d["metadata_filtered"]["hybrid"]["recall@10"], "60.94"),
    ("filter", "filtered hybrid MRR", "extras_hybrid_meta_strata.json",
     lambda d: d["metadata_filtered"]["hybrid"]["mrr"], "43.34"),
    ("filter", "filtered bge+rerank R@10", "extras_hybrid_meta_strata.json",
     lambda d: d["metadata_filtered"]["bge+rerank"]["recall@10"], "55.19"),
    ("filter", "mean candidates", "extras_hybrid_meta_strata.json",
     lambda d: d["metadata_filtered"]["hybrid"]["mean_candidates"], "172.95"),
    ("filter", "records losing any gold", "extras_hybrid_meta_strata.json",
     lambda d: d["metadata_filtered"]["hybrid"]["records_losing_any_gold"], "33"),
    ("filter", "records losing all gold", "extras_hybrid_meta_strata.json",
     lambda d: d["metadata_filtered"]["hybrid"]["records_losing_all_golds"], "2"),

    # ---------- 4) filter-first rerank, alpha fusion, depth 50 ----------
    ("filtered_rerank", "bge_filtered R@10", "filtered_rerank.json",
     lambda d: d["results"]["bge_filtered"]["recall@10"], "57.70"),
    ("filtered_rerank", "hybrid_filtered R@10", "filtered_rerank.json",
     lambda d: d["results"]["hybrid_filtered"]["recall@10"], "60.94"),
    ("filtered_rerank", "hybrid_filtered+rerank MRR", "filtered_rerank.json",
     lambda d: d["results"]["hybrid_filtered+rerank"]["mrr"], "44.47"),
    ("filtered_rerank", "bge_filtered+rerank R@10", "filtered_rerank.json",
     lambda d: d["results"]["bge_filtered+rerank"]["recall@10"], "60.05"),
    ("filtered_rerank", "hybrid_filtered+rerank R@10", "filtered_rerank.json",
     lambda d: d["results"]["hybrid_filtered+rerank"]["recall@10"], "60.87"),
    ("filtered_rerank", "hybrid_filtered+rerank hit@10", "filtered_rerank.json",
     lambda d: d["results"]["hybrid_filtered+rerank"]["hit@10"], "76.79"),
    ("fusion", "alpha=0.0 R@10", "fusion_sweep.json", lambda d: d["0.0"]["recall@10"], "60.94"),
    ("fusion", "alpha=0.4 R@10", "fusion_sweep.json", lambda d: d["0.4"]["recall@10"], "62.30"),
    ("fusion", "alpha=0.5 R@10", "fusion_sweep.json", lambda d: d["0.5"]["recall@10"], "62.34"),
    ("fusion", "alpha=0.5 hit@10", "fusion_sweep.json", lambda d: d["0.5"]["hit@10"], "77.89"),
    ("fusion", "alpha=0.5 MRR", "fusion_sweep.json", lambda d: d["0.5"]["mrr"], "44.79"),
    ("fusion", "alpha=0.75 R@10", "fusion_sweep.json", lambda d: d["0.75"]["recall@10"], "62.11"),
    ("fusion", "alpha=1.0 R@10", "fusion_sweep.json", lambda d: d["1.0"]["recall@10"], "60.87"),
    ("depth50", "20 / none R@10", "depth50_fusion.json", lambda d: d["sweeps"]["20 / none"]["recall@10"], "60.94"),
    ("depth50", "20 / 0.5 R@10", "depth50_fusion.json", lambda d: d["sweeps"]["20 / 0.5"]["recall@10"], "62.34"),
    ("depth50", "50 / 0.5 R@10", "depth50_fusion.json", lambda d: d["sweeps"]["50 / 0.5"]["recall@10"], "62.12"),
    ("depth50", "50 / 0.75 R@10", "depth50_fusion.json", lambda d: d["sweeps"]["50 / 0.75"]["recall@10"], "61.96"),
    ("depth50", "B-class n", "depth50_fusion.json", lambda d: d["B_class"]["n"], "165"),
    ("depth50", "B-class rescued", "depth50_fusion.json", lambda d: d["B_class"]["rescued"], "6"),

    # ---------- 5) provenance header + depth ----------
    ("header", "no header depth20 a=0.5 R@10", "header_depth_results.json",
     lambda d: d["no header | depth20 a=0.5"]["recall@10"], "62.34"),
    ("header", "no header depth50 a=0.5 R@10", "header_depth_results.json",
     lambda d: d["no header | depth50 a=0.5"]["recall@10"], "62.12"),
    ("header", "HEADER depth20 a=0.5 R@10", "header_depth_results.json",
     lambda d: d["HEADER | depth20 a=0.5"]["recall@10"], "64.09"),
    ("header", "HEADER depth20 a=0.5 hit@10", "header_depth_results.json",
     lambda d: d["HEADER | depth20 a=0.5"]["hit@10"], "79.41"),
    ("header", "HEADER depth50 a=0.5 R@10", "header_depth_results.json",
     lambda d: d["HEADER | depth50 a=0.5"]["recall@10"], "64.49"),
    ("header", "HEADER depth50 a=0.5 hit@10", "header_depth_results.json",
     lambda d: d["HEADER | depth50 a=0.5"]["hit@10"], "79.75"),
    ("header", "HEADER depth50 a=0.5 MRR", "header_depth_results.json",
     lambda d: d["HEADER | depth50 a=0.5"]["mrr"], "46.67"),
    ("header", "HEADER depth50 a=0.75 R@10", "header_depth_results.json",
     lambda d: d["HEADER | depth50 a=0.75"]["recall@10"], "64.94"),
    ("header", "HEADER depth50 a=0.75 hit@10", "header_depth_results.json",
     lambda d: d["HEADER | depth50 a=0.75"]["hit@10"], "80.00"),
    ("header", "HEADER depth50 a=0.75 MRR", "header_depth_results.json",
     lambda d: d["HEADER | depth50 a=0.75"]["mrr"], "47.98"),
    ("header", "HEADER depth50 a=1.0 R@10", "header_depth_results.json",
     lambda d: d["HEADER | depth50 a=1.0"]["recall@10"], "63.76"),

    # ---------- 6) Qwen3-Reranker swap ----------
    ("qwen3", "bge-reranker d50 a=.75 R@10", "reranker_swap_qwen3.json",
     lambda d: d["BGE-reranker | depth50 α=0.75"]["recall@10"], "64.94"),
    ("qwen3", "Qwen3 d50 a=.75 R@10", "reranker_swap_qwen3.json",
     lambda d: d["Qwen3-Reranker | depth50 α=0.75"]["recall@10"], "70.33"),
    ("qwen3", "Qwen3 d50 a=.75 R@1", "reranker_swap_qwen3.json",
     lambda d: d["Qwen3-Reranker | depth50 α=0.75"]["recall@1"], "20.79"),
    ("qwen3", "Qwen3 d50 a=.75 R@5", "reranker_swap_qwen3.json",
     lambda d: d["Qwen3-Reranker | depth50 α=0.75"]["recall@5"], "57.09"),
    ("qwen3", "Qwen3 d50 a=.75 MRR", "reranker_swap_qwen3.json",
     lambda d: d["Qwen3-Reranker | depth50 α=0.75"]["mrr"], "50.81"),
    ("qwen3", "Qwen3 d50 a=.75 nDCG@10", "reranker_swap_qwen3.json",
     lambda d: d["Qwen3-Reranker | depth50 α=0.75"]["ndcg@10"], "50.88"),
    ("qwen3", "Qwen3 d50 a=.75 hit@10", "reranker_swap_qwen3.json",
     lambda d: d["Qwen3-Reranker | depth50 α=0.75"]["hit@10"], "85.06"),
    ("qwen3", "Qwen3 d50 a=.50 R@10", "reranker_swap_qwen3.json",
     lambda d: d["Qwen3-Reranker | depth50 α=0.5"]["recall@10"], "68.27"),
    ("qwen3", "Qwen3 d50 a=1.0 R@10", "reranker_swap_qwen3.json",
     lambda d: d["Qwen3-Reranker | depth50 α=1.0"]["recall@10"], "70.30"),
    ("qwen3", "Qwen3 d20 a=.75 R@10", "reranker_swap_qwen3.json",
     lambda d: d["Qwen3-Reranker | depth20 α=0.75"]["recall@10"], "66.96"),

    # ---------- 7) fixed pipeline v1 ----------
    ("pipeline", "R@1", "text_recall_pipeline.json", lambda d: d["metrics"]["recall@1"], "21.44"),
    ("pipeline", "R@5", "text_recall_pipeline.json", lambda d: d["metrics"]["recall@5"], "55.47"),
    ("pipeline", "R@10", "text_recall_pipeline.json", lambda d: d["metrics"]["recall@10"], "70.30"),
    ("pipeline", "R@20", "text_recall_pipeline.json", lambda d: d["metrics"]["recall@20"], "79.60"),
    ("pipeline", "R@50", "text_recall_pipeline.json", lambda d: d["metrics"]["recall@50"], "86.03"),
    ("pipeline", "MRR", "text_recall_pipeline.json", lambda d: d["metrics"]["mrr"], "51.28"),
    ("pipeline", "nDCG@10", "text_recall_pipeline.json", lambda d: d["metrics"]["ndcg@10"], "51.18"),
    ("pipeline", "hit@10", "text_recall_pipeline.json", lambda d: d["metrics"]["hit@10"], "85.06"),
    ("pipeline", "hit@20", "text_recall_pipeline.json", lambda d: d["metrics"]["hit@20"], "91.05"),
    ("pipeline", "hit@50", "text_recall_pipeline.json", lambda d: d["metrics"]["hit@50"], "94.26"),

    # ---------- 8) R@50 / Hit@50 ceiling ----------
    ("k50", "bm25 unfiltered R@50", "k50_metrics.json",
     lambda d: d["bm25 (unfiltered)"]["recall@50"], "50.43"),
    ("k50", "bm25 unfiltered hit@50", "k50_metrics.json",
     lambda d: d["bm25 (unfiltered)"]["hit@50"], "64.22"),
    ("k50", "bge unfiltered R@50", "k50_metrics.json",
     lambda d: d["bge-m3 (unfiltered)"]["recall@50"], "61.92"),
    ("k50", "bge unfiltered hit@50", "k50_metrics.json",
     lambda d: d["bge-m3 (unfiltered)"]["hit@50"], "75.86"),
    ("k50", "hybrid unfiltered R@50", "k50_metrics.json",
     lambda d: d["hybrid (unfiltered)"]["recall@50"], "65.41"),
    ("k50", "hybrid unfiltered hit@50", "k50_metrics.json",
     lambda d: d["hybrid (unfiltered)"]["hit@50"], "78.99"),
    ("k50", "filtered+RRF R@50", "k50_metrics.json",
     lambda d: d["filtered + RRF"]["recall@50"], "86.03"),
    ("k50", "filtered+RRF hit@50", "k50_metrics.json",
     lambda d: d["filtered + RRF"]["hit@50"], "94.26"),

    # ---------- 9) C-class fixes ----------
    ("cfix", "pure CE (a=1) R@10", "c_fix_experiments.json",
     lambda d: d["variants"]["pure CE (alpha=1)"]["recall@10"], "60.87"),
    ("cfix", "fusion a=0.5 R@10", "c_fix_experiments.json",
     lambda d: d["variants"]["fusion alpha=0.5"]["recall@10"], "62.34"),
    ("cfix", "demotion cap d=0 R@10", "c_fix_experiments.json",
     lambda d: d["variants"]["demotion cap d=0"]["recall@10"], "50.40"),
    ("cfix", "demotion cap d=2 R@10", "c_fix_experiments.json",
     lambda d: d["variants"]["demotion cap d=2"]["recall@10"], "57.69"),
    ("cfix", "demotion cap d=5 R@10", "c_fix_experiments.json",
     lambda d: d["variants"]["demotion cap d=5"]["recall@10"], "60.21"),
    ("cfix", "no rerank R@10", "c_fix_experiments.json",
     lambda d: d["variants"]["no rerank (pure RRF)"]["recall@10"], "60.94"),
    ("cfix", "C-class n", "c_fix_experiments.json", lambda d: d["C_class"], "110"),
    ("cfix", "meta header C recovered", "c_fix_context_meta.json",
     lambda d: d["meta"]["C_recovered"], "45"),
    ("cfix", "meta header ctrl kept", "c_fix_context_meta.json",
     lambda d: d["meta"]["ctrl_kept"], "198"),
    ("cfix", "long 2048 C recovered", "c_fix_context_meta.json",
     lambda d: d["long"]["C_recovered"], "26"),
    ("cfix", "long 2048 ctrl kept", "c_fix_context_meta.json",
     lambda d: d["long"]["ctrl_kept"], "196"),
    ("cfix", "stacking header+fusion .5 C", "c_fix_stacking.json",
     lambda d: d["meta header + fusion .5"]["C"], "55"),
    ("cfix", "stacking header+fusion .5 ctrl", "c_fix_stacking.json",
     lambda d: d["meta header + fusion .5"]["ctrl"], "198"),
    ("cfix", "stacking base ctrl", "c_fix_stacking.json",
     lambda d: d["base (raw, alpha=1)"]["ctrl"], "200"),
    ("cfix", "stacking long2048+fusion .5 C", "c_fix_stacking.json",
     lambda d: d["long 2048 + fusion .5"]["C"], "46"),
]

# Derived checks: computed from the files, compared to the README's stated value.
ERROR = FILES["error_analysis.json"]
_ec = {"A": 0, "B": 0, "C": 0}
for row in ERROR:
    _ec[row["cause"]] += 1

DERIVED = [
    ("errors", "misses total", len(ERROR), 275),
    ("errors", "A (filter lost gold)", _ec["A"], 2),
    ("errors", "B (beyond depth 20)", _ec["B"], 163),
    ("errors", "C (rerank pushed out)", _ec["C"], 110),
    ("errors", "B share of misses %", round(100 * _ec["B"] / len(ERROR), 1), 59.3),
    ("errors", "C share of misses %", round(100 * _ec["C"] / len(ERROR), 1), 40.0),
    ("errors", "records reaching top-10", 1185 - len(ERROR), 910),
    ("errors", "hit@10 implied %", round(100 * (1185 - len(ERROR)) / 1185, 2), 76.79),
    ("errors", "C with pool_rank <= 10",
     sum(1 for r in ERROR if r["cause"] == "C" and r["pool_rank"] is not None and r["pool_rank"] <= 10), 63),
]

# Deltas quoted in README prose.
def _v(f, path):
    d = FILES[f]
    for k in path:
        d = d[k]
    return round(float(d), 2)  # compare deltas on the displayed (2 dp) values

DELTAS = [
    ("delta", "metadata filter gain (hybrid R@10)", _v("extras_hybrid_meta_strata.json", ["metadata_filtered", "hybrid", "recall@10"])
     - _v("extras_hybrid_meta_strata.json", ["retrieval", "hybrid", "recall@10"]), 23.03),
    ("delta", "metadata filter gain over BGE R@10", _v("extras_hybrid_meta_strata.json", ["metadata_filtered", "hybrid", "recall@10"])
     - _v("results_bge_m3.json", ["variants", "1024", "retrieval", "recall@10"]), 22.62),
    ("delta", "bge-m3 over BM25 R@10", _v("results_bge_m3.json", ["variants", "1024", "retrieval", "recall@10"])
     - _v("repro_sparse.json", ["models", "bm25", "recall@10"]), 6.29),
    ("delta", "bge rerank over bge-m3 R@10", _v("results_bge_m3.json", ["reranked_global_top20", "recall@10"])
     - _v("results_bge_m3.json", ["variants", "1024", "retrieval", "recall@10"]), 2.47),
    ("delta", "alpha fusion gain (0.5 vs 0.0)", _v("fusion_sweep.json", ["0.5", "recall@10"]) - _v("fusion_sweep.json", ["0.0", "recall@10"]), 1.40),
    ("delta", "header gain (depth20 a=0.5)", _v("header_depth_results.json", ["HEADER | depth20 a=0.5", "recall@10"])
     - _v("header_depth_results.json", ["no header | depth20 a=0.5", "recall@10"]), 1.75),
    ("delta", "header gain (depth50 a=0.5)", _v("header_depth_results.json", ["HEADER | depth50 a=0.5", "recall@10"])
     - _v("header_depth_results.json", ["no header | depth50 a=0.5", "recall@10"]), 2.37),
    ("delta", "Qwen3 over bge-reranker R@10", _v("reranker_swap_qwen3.json", ["Qwen3-Reranker | depth50 α=0.75", "recall@10"])
     - _v("reranker_swap_qwen3.json", ["BGE-reranker | depth50 α=0.75", "recall@10"]), 5.39),
    ("delta", "rewrite gain TF-IDF", round(_v("repro_sparse.json", ["query_rewrite", "tfidf", "with_rewrites", "recall@10"]), 2)
     - round(_v("repro_sparse.json", ["query_rewrite", "tfidf", "raw", "recall@10"]), 2), 8.88),
    ("delta", "rewrite gain BM25", round(_v("repro_sparse.json", ["query_rewrite", "bm25", "with_rewrites", "recall@10"]), 2)
     - round(_v("repro_sparse.json", ["query_rewrite", "bm25", "raw", "recall@10"]), 2), 8.93),
    ("delta", "overall best over sparse BM25", _v("reranker_swap_qwen3.json", ["Qwen3-Reranker | depth50 α=0.75", "recall@10"])
     - _v("repro_sparse.json", ["models", "bm25", "recall@10"]), 38.30),
]


def fmt(v):
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def main():
    verbose = "-v" in sys.argv
    fails = 0
    for section, label, fname, fn, want in CHECKS:
        try:
            val = fn(FILES[fname])
            got = f"{float(val):.2f}" if "." in want else str(int(val))
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {section:15s} {label:36s} raised {exc!r}")
            fails += 1
            continue
        if got != want:
            fails += 1
            print(f"[FAIL] {section:15s} {label:36s} want {want} got {got}  ({fname})")
        elif verbose:
            print(f"[ OK ] {section:15s} {label:36s} {got:>8s}  <- {fname}")

    for section, label, got, want in DERIVED:
        if isinstance(want, int):
            ok = int(got) == want
        else:
            ok = abs(float(got) - float(want)) < 1e-6
        if not ok:
            fails += 1
            print(f"[FAIL] {section:15s} {label:36s} want {want} got {got}")
        elif verbose:
            print(f"[ OK ] {section:15s} {label:36s} {got:>8}")

    for section, label, got, want in DELTAS:
        got_r = round(float(got), 2)
        if abs(got_r - want) > 0.005:
            fails += 1
            print(f"[FAIL] {section:15s} {label:36s} want {want} got {got_r}")
        elif verbose:
            print(f"[ OK ] {section:15s} {label:36s} {got_r:>8.2f}")

    total = len(CHECKS) + len(DERIVED) + len(DELTAS)
    print(f"\n{total - fails}/{total} checks passed, {fails} failed "
          f"({len(CHECKS)} values, {len(DERIVED)} error-split counts, {len(DELTAS)} deltas)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
