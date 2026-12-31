#!/usr/bin/env python3
"""Verify results/*.json and the result numbers shown in README.md.

No model, no dataset, no GPU. Three layers of checks:

1. values  — expected values are recomputed from the named results/*.json and
             compared with pinned expected values (rounded to 2 dp), plus
             derived counts/deltas (error split, percentage shares, gains).
2. tables  — result tables in README.md are parsed and row-bound: each listed
             cell must equal the value recomputed from its results/*.json source.
             The §2 headline table additionally checks its oracle column and
             rejects unregistered rows.
3. anchors — named prose claims (headline caveats, deltas and oracle wording) must
             still occur in the named README section.

Non-result numeric tokens (token counts, hashes, years, formula constants) are
outside this verifier's scope. README.md is parsed; a missing README or table
fails the run.

    python verify_results.py            # exit 0 if every check passes
    python verify_results.py -v         # also print the source expression
    python selftest_verify.py           # mutation-test the README checks

Path resolution is relative to this file, so it can be run from anywhere.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
README_PATH = ROOT / "README.md"
try:
    README = README_PATH.read_text(encoding="utf-8")
except FileNotFoundError:
    README = ""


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


# ---------------------------------------------------------------------------
# README binding layer
# ---------------------------------------------------------------------------

def _clean(cell):
    """Strip markdown emphasis/code and normalise whitespace."""
    s = cell.strip().replace("`", "").replace("**", "")
    s = s.replace("\\|", "|")
    return re.sub(r"\s+", " ", s).strip()


def _num(cell):
    """Parse a single numeric markdown cell; return None for dashes/text."""
    s = _clean(cell).replace(",", "").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _split_md_row(line):
    """Split a markdown table row on unescaped pipes."""
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    cells, cur, escaped = [], [], False
    for ch in line:
        if escaped:
            cur.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == "|":
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if escaped:
        cur.append("\\")
    cells.append("".join(cur).strip())
    return cells


def _is_sep_row(line):
    if not line.strip().startswith("|"):
        return False
    cells = _split_md_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells)


def _parse_tables(text):
    """Return README markdown tables with their nearest heading."""
    tables = []
    heading = ""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        m = re.match(r"^(#{1,4})\s+(.*)$", raw.strip())
        if m:
            heading = m.group(2).strip()
            i += 1
            continue
        if raw.strip().startswith("|") and i + 1 < len(lines) and _is_sep_row(lines[i + 1]):
            header = [_clean(c) for c in _split_md_row(raw)]
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = _split_md_row(lines[i])
                if len(cells) < len(header):
                    cells += [""] * (len(header) - len(cells))
                rows.append({header[j]: _clean(cells[j]) for j in range(len(header))})
                i += 1
            tables.append({"section": heading, "header": header, "rows": rows})
            continue
        i += 1
    return tables


def _section_text(text, prefix):
    """Return a README section headed by a heading starting with prefix."""
    lines = text.splitlines()
    start = level = None
    in_fence = False
    for i, line in enumerate(lines):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if not in_fence and m and m.group(2).startswith(prefix):
            start, level = i + 1, len(m.group(1))
            break
    if start is None:
        return ""
    out = []
    in_fence = False
    for line in lines[start:]:
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        m = re.match(r"^(#{1,6})\s+", line.strip())
        if not in_fence and m and len(m.group(1)) <= level:
            break
        out.append(re.sub(r"^\s*>\s?", "", line))
    return "\n".join(out)


def _find_table(tables, prefix, key):
    hits = [t for t in tables
            if t["section"].startswith(prefix) and t["header"] and t["header"][0] == key]
    return hits[0] if len(hits) == 1 else None


def _walk(obj, path):
    for k in path:
        obj = obj[k]
    return obj


def V(fname, *path):
    """Expected value: recompute from results/<fname> at path."""
    return ("value", fname, path)


def C(text):
    """Expected exact cell text (after markdown cleaning)."""
    return ("const", text)


def SRC(text):
    """Expected source cell: must contain this filename."""
    return ("src", text)


def SUB(text):
    """Expected cell substring."""
    return ("sub", text)


def DASH():
    return ("dash",)


def _fmt_num(v):
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, int):
        return str(v)
    return f"{float(v):.2f}"


def _cell_ok(cell, spec):
    kind = spec[0]
    if kind == "value":
        _, fname, path = spec
        try:
            val = _walk(FILES[fname], path)
        except Exception:  # noqa: BLE001
            return False
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            num = _num(cell)
            if num is None:
                return False
            if isinstance(val, int):
                return num == val
            return abs(num - round(float(val), 2)) <= 0.0051
        return _clean(cell) == str(val)
    if kind == "const":
        return _clean(cell) == _clean(spec[1])
    if kind == "src":
        return _clean(spec[1]) in _clean(cell)
    if kind == "sub":
        return _clean(spec[1]) in _clean(cell)
    if kind == "dash":
        return _clean(cell) in {"–", "-", "—"}
    return False


# Table specs.  Every cell listed here is checked against its README row; rows and
# headers must match exactly, so a new unregistered row/column fails loudly.
TABLE_SPECS = [
    {
        "prefix": "1. Dataset",
        "key": "Item",
        "columns": ["Item", "Value", "Source"],
        "rows": {
            "Queries": {"Value": SUB("1,185"), "Source": SRC("repro_sparse.json")},
            "Corpus": {"Value": SUB("5,230"), "Source": SRC("repro_sparse.json")},
            "Document type": {"Value": SUB("10-K 1,048 · 10-Q 137"), "Source": SRC("ablations.json")},
            "Reasoning type": {"Value": SUB("Qualitative 809 · Quantitative 376"), "Source": SRC("ablations.json")},
            "Difficulty": {"Value": SUB("Easy 363 · Medium 484 · Hard 338"), "Source": SRC("ablations.json")},
            "Passage type": {"Value": SUB("Single 409 · Multi 304 · Two 472"), "Source": SRC("ablations.json")},
            "Query rewrites": {"Value": SUB("819 questions"), "Source": SRC("repro_sparse.json")},
        },
    },
    {
        "prefix": "2. Results at a glance",
        "key": "Method",
        "columns": ["Method", "R@10", "MRR", "oracle", "Source file"],
        "rows": {
            "TF-IDF — paper": {"R@10": V("paper_reference.json", "tfidf", "recall@10"), "MRR": V("paper_reference.json", "tfidf", "mrr"), "oracle": C("no"), "Source file": SRC("paper_reference.json")},
            "TF-IDF — this repo's run": {"R@10": V("repro_sparse.json", "models", "tfidf", "recall@10"), "MRR": V("repro_sparse.json", "models", "tfidf", "mrr"), "oracle": C("no"), "Source file": SRC("repro_sparse.json")},
            "BM25 — paper": {"R@10": V("paper_reference.json", "bm25", "recall@10"), "MRR": V("paper_reference.json", "bm25", "mrr"), "oracle": C("no"), "Source file": SRC("paper_reference.json")},
            "BM25 — this repo's run": {"R@10": V("repro_sparse.json", "models", "bm25", "recall@10"), "MRR": V("repro_sparse.json", "models", "bm25", "mrr"), "oracle": C("no"), "Source file": SRC("repro_sparse.json")},
            "mpnet bi-encoder — paper": {"R@10": V("paper_reference.json", "mpnet", "recall@10"), "MRR": V("paper_reference.json", "mpnet", "mrr"), "oracle": C("no"), "Source file": SRC("paper_reference.json")},
            "mpnet + CE rerank top-20 — paper": {"R@10": V("paper_reference.json", "mpnet+CE", "recall@10"), "MRR": V("paper_reference.json", "mpnet+CE", "mrr"), "oracle": C("no"), "Source file": SRC("paper_reference.json")},
            "BGE-M3 @1024 (dense)": {"R@10": V("results_bge_m3.json", "variants", "1024", "retrieval", "recall@10"), "MRR": V("results_bge_m3.json", "variants", "1024", "retrieval", "mrr"), "oracle": C("no"), "Source file": SRC("results_bge_m3.json")},
            "+ bge-reranker-v2-m3 (top-20)": {"R@10": V("results_bge_m3.json", "reranked_global_top20", "recall@10"), "MRR": V("results_bge_m3.json", "reranked_global_top20", "mrr"), "oracle": C("no"), "Source file": SRC("results_bge_m3.json")},
            "Hybrid RRF (BM25 + BGE-M3)": {"R@10": V("extras_hybrid_meta_strata.json", "retrieval", "hybrid", "recall@10"), "MRR": V("extras_hybrid_meta_strata.json", "retrieval", "hybrid", "mrr"), "oracle": C("no"), "Source file": SRC("extras_hybrid_meta_strata.json")},
            "+ metadata filter (ticker / year / doc_type)": {"R@10": V("extras_hybrid_meta_strata.json", "metadata_filtered", "hybrid", "recall@10"), "MRR": V("extras_hybrid_meta_strata.json", "metadata_filtered", "hybrid", "mrr"), "oracle": C("yes"), "Source file": SRC("extras_hybrid_meta_strata.json")},
            "filter → top-20 → bge-reranker (hybrid)": {"R@10": V("filtered_rerank.json", "results", "hybrid_filtered+rerank", "recall@10"), "MRR": V("filtered_rerank.json", "results", "hybrid_filtered+rerank", "mrr"), "oracle": C("yes"), "Source file": SRC("filtered_rerank.json")},
            "+ score fusion α=0.5": {"R@10": V("fusion_sweep.json", "0.5", "recall@10"), "MRR": V("fusion_sweep.json", "0.5", "mrr"), "oracle": C("yes"), "Source file": SRC("fusion_sweep.json")},
            "+ provenance header, depth 50, α=0.5": {"R@10": V("header_depth_results.json", "HEADER | depth50 a=0.5", "recall@10"), "MRR": V("header_depth_results.json", "HEADER | depth50 a=0.5", "mrr"), "oracle": C("yes"), "Source file": SRC("header_depth_results.json")},
            "+ provenance header, depth 50, α=0.75 (best bge-reranker run)": {"R@10": V("header_depth_results.json", "HEADER | depth50 a=0.75", "recall@10"), "MRR": V("header_depth_results.json", "HEADER | depth50 a=0.75", "mrr"), "oracle": C("yes"), "Source file": SRC("header_depth_results.json")},
            "swap reranker → Qwen3-Reranker-0.6B, depth 50, α=0.75": {"R@10": V("reranker_swap_qwen3.json", "Qwen3-Reranker | depth50 α=0.75", "recall@10"), "MRR": V("reranker_swap_qwen3.json", "Qwen3-Reranker | depth50 α=0.75", "mrr"), "oracle": C("yes"), "Source file": SRC("reranker_swap_qwen3.json")},
            "fixed pipeline v1 (Qwen3, α=1, no fusion)": {"R@10": V("text_recall_pipeline.json", "metrics", "recall@10"), "MRR": V("text_recall_pipeline.json", "metrics", "mrr"), "oracle": C("yes"), "Source file": SRC("text_recall_pipeline.json")},
        },
    },
    {
        "prefix": "3.1 Sparse baselines",
        "key": "Model",
        "columns": ["Model", "R@10", "MRR", "nDCG@10", "inrec MRR", "inrec nDCG@5", "hn_acc", "rand_acc", "Source"],
        "rows": {
            "TF-IDF — this repo": {"R@10": V("repro_sparse.json", "models", "tfidf", "recall@10"), "MRR": V("repro_sparse.json", "models", "tfidf", "mrr"), "nDCG@10": V("repro_sparse.json", "models", "tfidf", "ndcg@10"), "inrec MRR": V("repro_sparse.json", "models", "tfidf", "inrec_mrr"), "inrec nDCG@5": V("repro_sparse.json", "models", "tfidf", "inrec_ndcg@5"), "hn_acc": V("repro_sparse.json", "models", "tfidf", "hn_acc"), "rand_acc": V("repro_sparse.json", "models", "tfidf", "rand_acc"), "Source": SRC("repro_sparse.json")},
            "BM25 — this repo": {"R@10": V("repro_sparse.json", "models", "bm25", "recall@10"), "MRR": V("repro_sparse.json", "models", "bm25", "mrr"), "nDCG@10": V("repro_sparse.json", "models", "bm25", "ndcg@10"), "inrec MRR": V("repro_sparse.json", "models", "bm25", "inrec_mrr"), "inrec nDCG@5": V("repro_sparse.json", "models", "bm25", "inrec_ndcg@5"), "hn_acc": V("repro_sparse.json", "models", "bm25", "hn_acc"), "rand_acc": V("repro_sparse.json", "models", "bm25", "rand_acc"), "Source": SRC("repro_sparse.json")},
            "TF-IDF — paper": {"R@10": V("paper_reference.json", "tfidf", "recall@10"), "MRR": V("paper_reference.json", "tfidf", "mrr"), "nDCG@10": V("paper_reference.json", "tfidf", "ndcg@10"), "inrec MRR": V("paper_reference.json", "tfidf", "inrec_mrr"), "inrec nDCG@5": V("paper_reference.json", "tfidf", "inrec_ndcg@5"), "hn_acc": V("paper_reference.json", "tfidf", "hn_acc"), "rand_acc": V("paper_reference.json", "tfidf", "rand_acc"), "Source": SRC("paper_reference.json")},
            "BM25 — paper": {"R@10": V("paper_reference.json", "bm25", "recall@10"), "MRR": V("paper_reference.json", "bm25", "mrr"), "nDCG@10": V("paper_reference.json", "bm25", "ndcg@10"), "inrec MRR": V("paper_reference.json", "bm25", "inrec_mrr"), "inrec nDCG@5": V("paper_reference.json", "bm25", "inrec_ndcg@5"), "hn_acc": V("paper_reference.json", "bm25", "hn_acc"), "rand_acc": V("paper_reference.json", "bm25", "rand_acc"), "Source": SRC("paper_reference.json")},
            "mpnet — paper": {"R@10": V("paper_reference.json", "mpnet", "recall@10"), "MRR": V("paper_reference.json", "mpnet", "mrr"), "nDCG@10": V("paper_reference.json", "mpnet", "ndcg@10"), "inrec MRR": V("paper_reference.json", "mpnet", "inrec_mrr"), "inrec nDCG@5": V("paper_reference.json", "mpnet", "inrec_ndcg@5"), "hn_acc": V("paper_reference.json", "mpnet", "hn_acc"), "rand_acc": V("paper_reference.json", "mpnet", "rand_acc"), "Source": SRC("paper_reference.json")},
            "mpnet + CE — paper": {"R@10": V("paper_reference.json", "mpnet+CE", "recall@10"), "MRR": V("paper_reference.json", "mpnet+CE", "mrr"), "nDCG@10": V("paper_reference.json", "mpnet+CE", "ndcg@10"), "inrec MRR": V("paper_reference.json", "mpnet+CE", "inrec_mrr"), "inrec nDCG@5": V("paper_reference.json", "mpnet+CE", "inrec_ndcg@5"), "hn_acc": V("paper_reference.json", "mpnet+CE", "hn_acc"), "rand_acc": V("paper_reference.json", "mpnet+CE", "rand_acc"), "Source": SRC("paper_reference.json")},
        },
    },
    {
        "prefix": "3.1 Sparse baselines",
        "key": "Retrieval",
        "columns": ["Retrieval", "Raw question R@10", "Question + rewrites R@10"],
        "rows": {
            "TF-IDF": {"Raw question R@10": V("repro_sparse.json", "query_rewrite", "tfidf", "raw", "recall@10"), "Question + rewrites R@10": V("repro_sparse.json", "query_rewrite", "tfidf", "with_rewrites", "recall@10")},
            "BM25": {"Raw question R@10": V("repro_sparse.json", "query_rewrite", "bm25", "raw", "recall@10"), "Question + rewrites R@10": V("repro_sparse.json", "query_rewrite", "bm25", "with_rewrites", "recall@10")},
        },
    },
    {
        "prefix": "3.2 BGE-M3",
        "key": "Configuration",
        "columns": ["Configuration", "R@10", "MRR", "inrec MRR", "inrec nDCG@5", "hn_acc", "rand_acc", "Source"],
        "rows": {
            "bge-m3 @512": {"R@10": V("results_bge_m3.json", "variants", "512", "retrieval", "recall@10"), "MRR": DASH(), "inrec MRR": DASH(), "inrec nDCG@5": DASH(), "hn_acc": DASH(), "rand_acc": DASH(), "Source": SRC("results_bge_m3.json")},
            "bge-m3 @1024": {"R@10": V("results_bge_m3.json", "variants", "1024", "retrieval", "recall@10"), "MRR": V("results_bge_m3.json", "variants", "1024", "retrieval", "mrr"), "inrec MRR": V("results_bge_m3.json", "variants", "1024", "inrec", "inrec_mrr"), "inrec nDCG@5": V("results_bge_m3.json", "variants", "1024", "inrec", "inrec_ndcg@5"), "hn_acc": V("results_bge_m3.json", "variants", "1024", "inrec", "hn_acc"), "rand_acc": V("results_bge_m3.json", "variants", "1024", "inrec", "rand_acc"), "Source": SRC("results_bge_m3.json")},
            "+ bge-reranker-v2-m3 (top-20)": {"R@10": V("results_bge_m3.json", "reranked_global_top20", "recall@10"), "MRR": V("results_bge_m3.json", "reranked_global_top20", "mrr"), "inrec MRR": V("results_bge_m3.json", "rerank_inrec", "inrec_mrr"), "inrec nDCG@5": V("results_bge_m3.json", "rerank_inrec", "inrec_ndcg@5"), "hn_acc": V("results_bge_m3.json", "rerank_inrec", "hn_acc"), "rand_acc": V("results_bge_m3.json", "rerank_inrec", "rand_acc"), "Source": SRC("results_bge_m3.json")},
        },
    },
    {
        "prefix": "3.3 Hybrid RRF",
        "key": "Ranking",
        "columns": ["Ranking", "R@10", "MRR", "Source"],
        "rows": {
            "BM25 (rerun)": {"R@10": V("extras_hybrid_meta_strata.json", "retrieval", "bm25", "recall@10"), "MRR": V("extras_hybrid_meta_strata.json", "retrieval", "bm25", "mrr"), "Source": SRC("extras_hybrid_meta_strata.json")},
            "BGE-M3 @1024": {"R@10": V("extras_hybrid_meta_strata.json", "retrieval", "bge", "recall@10"), "MRR": V("extras_hybrid_meta_strata.json", "retrieval", "bge", "mrr"), "Source": C("retrieval.bge")},
            "BGE-M3 + rerank": {"R@10": V("extras_hybrid_meta_strata.json", "retrieval", "bge+rerank", "recall@10"), "MRR": V("extras_hybrid_meta_strata.json", "retrieval", "bge+rerank", "mrr"), "Source": C("retrieval.bge+rerank")},
            "Hybrid RRF": {"R@10": V("extras_hybrid_meta_strata.json", "retrieval", "hybrid", "recall@10"), "MRR": V("extras_hybrid_meta_strata.json", "retrieval", "hybrid", "mrr"), "Source": C("retrieval.hybrid")},
        },
    },
    {
        "prefix": "3.4 Metadata filtering",
        "key": "Ranking (filtered)",
        "columns": ["Ranking (filtered)", "R@10", "Source"],
        "rows": {
            "BM25": {"R@10": V("extras_hybrid_meta_strata.json", "metadata_filtered", "bm25", "recall@10"), "Source": SRC("extras_hybrid_meta_strata.json")},
            "BGE-M3 @1024": {"R@10": V("extras_hybrid_meta_strata.json", "metadata_filtered", "bge", "recall@10"), "Source": C("metadata_filtered.bge")},
            "Hybrid RRF": {"R@10": V("extras_hybrid_meta_strata.json", "metadata_filtered", "hybrid", "recall@10"), "Source": C("metadata_filtered.hybrid")},
            "BGE-M3 + rerank †": {"R@10": V("extras_hybrid_meta_strata.json", "metadata_filtered", "bge+rerank", "recall@10"), "Source": C("metadata_filtered.bge+rerank")},
        },
    },
    {
        "prefix": "3.5 Filter-first",
        "key": "Configuration",
        "columns": ["Configuration", "R@10", "MRR / hit@10", "Source"],
        "rows": {
            "bge_filtered (no rerank)": {"R@10": V("filtered_rerank.json", "results", "bge_filtered", "recall@10"), "MRR / hit@10": DASH(), "Source": SRC("filtered_rerank.json")},
            "hybrid_filtered (no rerank)": {"R@10": V("filtered_rerank.json", "results", "hybrid_filtered", "recall@10"), "MRR / hit@10": DASH(), "Source": C("results.hybrid_filtered")},
            "bge_filtered + bge-reranker": {"R@10": V("filtered_rerank.json", "results", "bge_filtered+rerank", "recall@10"), "MRR / hit@10": DASH(), "Source": C("results.bge_filtered+rerank")},
            "hybrid_filtered + bge-reranker": {"R@10": V("filtered_rerank.json", "results", "hybrid_filtered+rerank", "recall@10"), "MRR / hit@10": SUB("hit@10 76.79"), "Source": C("results.hybrid_filtered+rerank")},
            "fusion α=0.0": {"R@10": V("fusion_sweep.json", "0.0", "recall@10"), "MRR / hit@10": DASH(), "Source": SRC("fusion_sweep.json")},
            "fusion α=0.4": {"R@10": V("fusion_sweep.json", "0.4", "recall@10"), "MRR / hit@10": DASH(), "Source": C('"0.4"')},
            "fusion α=0.5": {"R@10": V("fusion_sweep.json", "0.5", "recall@10"), "MRR / hit@10": SUB("MRR 44.79 · hit@10 77.89"), "Source": C('"0.5"')},
            "fusion α=0.75": {"R@10": V("fusion_sweep.json", "0.75", "recall@10"), "MRR / hit@10": DASH(), "Source": C('"0.75"')},
            "fusion α=1.0 (pure CE)": {"R@10": V("fusion_sweep.json", "1.0", "recall@10"), "MRR / hit@10": DASH(), "Source": C('"1.0"')},
            "hybrid, depth 20, α=0.5": {"R@10": V("depth50_fusion.json", "sweeps", "20 / 0.5", "recall@10"), "MRR / hit@10": DASH(), "Source": SRC("depth50_fusion.json")},
            "hybrid, depth 50, α=0.5": {"R@10": V("depth50_fusion.json", "sweeps", "50 / 0.5", "recall@10"), "MRR / hit@10": DASH(), "Source": C('sweeps["50 / 0.5"]')},
            "hybrid, depth 50, α=0.75": {"R@10": V("depth50_fusion.json", "sweeps", "50 / 0.75", "recall@10"), "MRR / hit@10": DASH(), "Source": C('sweeps["50 / 0.75"]')},
            "depth-50 rescue of B-class misses": {"R@10": C("6 of 165"), "MRR / hit@10": DASH(), "Source": SRC("depth50_fusion.json")},
        },
    },
    {
        "prefix": "3.6 Provenance",
        "key": "Configuration",
        "columns": ["Configuration", "R@10", "hit@10", "MRR", "Source (header_depth_results.json key)"],
        "rows": {
            "no header, depth 20, α=0.5": {"R@10": V("header_depth_results.json", "no header | depth20 a=0.5", "recall@10"), "hit@10": DASH(), "MRR": DASH(), "Source (header_depth_results.json key)": C("no header | depth20 a=0.5")},
            "no header, depth 50, α=0.5": {"R@10": V("header_depth_results.json", "no header | depth50 a=0.5", "recall@10"), "hit@10": DASH(), "MRR": DASH(), "Source (header_depth_results.json key)": C("no header | depth50 a=0.5")},
            "header, depth 20, α=0.5": {"R@10": V("header_depth_results.json", "HEADER | depth20 a=0.5", "recall@10"), "hit@10": V("header_depth_results.json", "HEADER | depth20 a=0.5", "hit@10"), "MRR": DASH(), "Source (header_depth_results.json key)": C("HEADER | depth20 a=0.5")},
            "header, depth 50, α=0.5": {"R@10": V("header_depth_results.json", "HEADER | depth50 a=0.5", "recall@10"), "hit@10": V("header_depth_results.json", "HEADER | depth50 a=0.5", "hit@10"), "MRR": DASH(), "Source (header_depth_results.json key)": C("HEADER | depth50 a=0.5")},
            "header, depth 50, α=0.75 (best)": {"R@10": V("header_depth_results.json", "HEADER | depth50 a=0.75", "recall@10"), "hit@10": V("header_depth_results.json", "HEADER | depth50 a=0.75", "hit@10"), "MRR": V("header_depth_results.json", "HEADER | depth50 a=0.75", "mrr"), "Source (header_depth_results.json key)": C("HEADER | depth50 a=0.75")},
            "header, depth 50, α=1.0": {"R@10": V("header_depth_results.json", "HEADER | depth50 a=1.0", "recall@10"), "hit@10": DASH(), "MRR": DASH(), "Source (header_depth_results.json key)": C("HEADER | depth50 a=1.0")},
        },
    },
    {
        "prefix": "3.7 Reranker swap",
        "key": "Configuration",
        "columns": ["Configuration", "R@10", "R@1", "R@5", "MRR", "nDCG@10", "hit@10", "Source"],
        "rows": {
            "bge-reranker, depth 50, α=0.75": {"R@10": V("reranker_swap_qwen3.json", "BGE-reranker | depth50 α=0.75", "recall@10"), "R@1": DASH(), "R@5": DASH(), "MRR": DASH(), "nDCG@10": DASH(), "hit@10": DASH(), "Source": SRC("reranker_swap_qwen3.json")},
            "Qwen3-Reranker, depth 20, α=0.75": {"R@10": V("reranker_swap_qwen3.json", "Qwen3-Reranker | depth20 α=0.75", "recall@10"), "R@1": DASH(), "R@5": DASH(), "MRR": DASH(), "nDCG@10": DASH(), "hit@10": DASH(), "Source": SRC("reranker_swap_qwen3.json")},
            "Qwen3-Reranker, depth 50, α=0.5": {"R@10": V("reranker_swap_qwen3.json", "Qwen3-Reranker | depth50 α=0.5", "recall@10"), "R@1": DASH(), "R@5": DASH(), "MRR": DASH(), "nDCG@10": DASH(), "hit@10": DASH(), "Source": SRC("reranker_swap_qwen3.json")},
            "Qwen3-Reranker, depth 50, α=1.0": {"R@10": V("reranker_swap_qwen3.json", "Qwen3-Reranker | depth50 α=1.0", "recall@10"), "R@1": DASH(), "R@5": DASH(), "MRR": DASH(), "nDCG@10": DASH(), "hit@10": DASH(), "Source": SRC("reranker_swap_qwen3.json")},
            "Qwen3-Reranker, depth 50, α=0.75": {"R@10": V("reranker_swap_qwen3.json", "Qwen3-Reranker | depth50 α=0.75", "recall@10"), "R@1": V("reranker_swap_qwen3.json", "Qwen3-Reranker | depth50 α=0.75", "recall@1"), "R@5": V("reranker_swap_qwen3.json", "Qwen3-Reranker | depth50 α=0.75", "recall@5"), "MRR": V("reranker_swap_qwen3.json", "Qwen3-Reranker | depth50 α=0.75", "mrr"), "nDCG@10": V("reranker_swap_qwen3.json", "Qwen3-Reranker | depth50 α=0.75", "ndcg@10"), "hit@10": V("reranker_swap_qwen3.json", "Qwen3-Reranker | depth50 α=0.75", "hit@10"), "Source": SRC("reranker_swap_qwen3.json")},
            "fixed pipeline v1 (α=1)": {"R@10": V("text_recall_pipeline.json", "metrics", "recall@10"), "R@1": V("text_recall_pipeline.json", "metrics", "recall@1"), "R@5": V("text_recall_pipeline.json", "metrics", "recall@5"), "MRR": V("text_recall_pipeline.json", "metrics", "mrr"), "nDCG@10": V("text_recall_pipeline.json", "metrics", "ndcg@10"), "hit@10": V("text_recall_pipeline.json", "metrics", "hit@10"), "Source": SRC("text_recall_pipeline.json")},
        },
    },
    {
        "prefix": "3.8 Error decomposition",
        "key": "Cause",
        "columns": ["Cause", "Meaning", "Records", "Share of misses"],
        "rows": {
            "A": {"Meaning": SUB("gold lost by the metadata filter"), "Records": C("2"), "Share of misses": C("0.7%")},
            "B": {"Meaning": SUB("gold is in the pool but beyond depth 20"), "Records": C("163"), "Share of misses": C("59.3%")},
            "C": {"Meaning": SUB("gold is in the top-20 head but pushed out by the rerank"), "Records": C("110"), "Share of misses": C("40.0%")},
        },
    },
    {
        "prefix": "3.8 Error decomposition",
        "key": "Experiment",
        "columns": ["Experiment", "Result", "Source"],
        "rows": {
            "pure CE (α=1) on the filtered pool": {"Result": SUB("R@10 60.87"), "Source": SRC("c_fix_experiments.json")},
            "fusion α=0.5": {"Result": SUB("R@10 62.34"), "Source": SRC("c_fix_experiments.json")},
            "demotion cap d=0 / d=2 / d=5": {"Result": SUB("R@10 50.40 / 57.69 / 60.21"), "Source": SRC("c_fix_experiments.json")},
            "no rerank (pure RRF)": {"Result": SUB("R@10 60.94"), "Source": SRC("c_fix_experiments.json")},
            "max_length 2048 (context)": {"Result": SUB("26 / 110 C recovered, 196 / 200 controls kept"), "Source": SRC("c_fix_context_meta.json")},
            "+ provenance header": {"Result": SUB("45 / 110 C recovered, 198 / 200 controls kept"), "Source": SRC("c_fix_context_meta.json")},
            "on the stacked sample: header + α=0.5 fusion": {"Result": SUB("55 / 110 C recovered, 198 / 200 controls kept"), "Source": SRC("c_fix_stacking.json")},
            "on the stacked sample: 2048 + α=0.5 fusion": {"Result": SUB("46 / 110 C recovered"), "Source": SRC("c_fix_stacking.json")},
        },
    },
]




README_ANCHORS = [
    ("", "Headline and table results in this README are checked against `results/*.json` by `python verify_results.py`", "README verifier scope"),
    ("", "**Headline numbers, read with their condition.** The best row of the main table (**70.33** R@10) is measured on an **oracle** candidate pool that assumes the query's filing identity `(ticker, year, doc_type)` is known (§1, §2 rows 10–16).", "headline oracle caveat"),
    ("", "The strongest **unfiltered** number in this repo is **40.79** R@10 (BGE-M3 + bge-reranker, §3.2).", "unfiltered anchor"),
    ("1. Dataset", "Every configuration in §2 that starts from this pool (rows 10–16, mean 173 candidates instead of 5,230) inherits the same oracle assumption and is an upper bound, not a deployable result.", "metadata oracle inheritance"),
    ("2. Results at a glance", "Rows 10–16 restrict the candidate pool to the query's own filing identity `(ticker, year, doc_type)` — information a deployable system would have to predict.", "oracle caption"),
    ("2. Results at a glance", "The strongest **unfiltered** configuration in this table is row 8 (**40.79** R@10).", "unfiltered row caption"),
    ("2. Results at a glance", "Rows 10–16 share one oracle pool: swapping the reranker, adding fusion, adding a provenance header or changing depth do **not** remove the oracle assumption", "oracle row note"),
    ("3.1 Sparse baselines", "Query rewrites help sparse retrieval a lot (+8.88pp TF-IDF, +8.93pp BM25).", "rewrite deltas"),
    ("3.2 BGE-M3", "Replacing BM25 (32.03) with bge-m3@1024 buys +6.29pp R@10; the cross-encoder rerank then adds only +2.47pp (38.32 → 40.79), lifting in-record MRR from 82.96 to 86.87 (+3.91pp).", "BGE deltas"),
    ("3.4 Metadata filtering", "the filter adds +23.03pp over unfiltered hybrid (37.91 → 60.94), and +22.62pp over unfiltered BGE (38.32 → 60.94).", "filter deltas"),
    ("3.4 Metadata filtering", "The oracle is doing the work here, not the ranker: with the filing identity known, the pool shrinks from 5,230 to ~173 candidates.", "oracle explanation"),
    ("3.4 Metadata filtering", "not \"+22.62pp for a deployable pipeline\"", "non-deployable claim"),
    ("3.4 Metadata filtering", "query-side cost of recovering `(ticker, year, doc_type)` is not measured in this repo.", "query-side metadata cost"),
    ("3.5 Filter-first", "via α-fusion is what works (+1.40pp at α=0.5).", "fusion delta"),
    ("3.6 Provenance", "+1.75pp at depth 20 (62.34 → 64.09), +2.37pp at depth 50 (62.12 → 64.49).", "header deltas"),
    ("3.7 Reranker swap", "improves R@10 by +5.39pp over bge-reranker-v2-m3 at the same depth and header (64.94 → 70.33)", "reranker swap delta"),
    ("3.7 Reranker swap", "That 70.33 is +38.30pp over unfiltered BM25 (32.03) — a number that mixes a ranking gain with an oracle gain and should not be quoted as an end-to-end improvement.", "oracle delta caveat"),
    ("4. Reproducing", "re-checks the result tables and listed prose anchors in this README against the shipped `results/*.json`", "README verifier scope"),
    ("7. Limitations", "including every headline best number (**60.94**, **70.33**, **70.30**) — sit on that filter's 173-candidate pool, so they are ceilings conditional on metadata being given, not end-to-end results.", "limitations oracle"),
    ("7. Limitations", "Nothing in this repo measures how much `(ticker, year, doc_type)` extraction from the raw question would cost or how often it would be wrong.", "unmeasured metadata cost"),
]


def _norm_ws(text):
    return re.sub(r"\s+", " ", text).strip()


def check_readme(text, verbose=False):
    """Return (number of README checks, number of failures)."""
    checks = 0
    fails = 0
    if not text:
        print("[FAIL] README.md missing or empty")
        return 1, 1

    tables = _parse_tables(text)
    for spec in TABLE_SPECS:
        t = _find_table(tables, spec["prefix"], spec["key"])
        if t is None:
            checks += 1
            fails += 1
            print(f"[FAIL] README table missing: {spec['prefix']} (key column {spec['key']})")
            continue
        checks += 1
        if t["header"] != spec["columns"]:
            fails += 1
            print(f"[FAIL] README table header mismatch in {spec['prefix']}: {t['header']} != {spec['columns']}")
        actual = {row[spec["key"]] for row in t["rows"]}
        expected = set(spec["rows"])
        if actual - expected:
            checks += 1
            fails += 1
            print(f"[FAIL] README table {spec['prefix']} has unregistered rows: {sorted(actual - expected)}")
        if expected - actual:
            checks += 1
            fails += 1
            print(f"[FAIL] README table {spec['prefix']} missing rows: {sorted(expected - actual)}")

        for label in sorted(expected & actual):
            row = next(r for r in t["rows"] if r[spec["key"]] == label)
            for col, cell_spec in spec["rows"][label].items():
                checks += 1
                cell = row.get(col, "")
                if not _cell_ok(cell, cell_spec):
                    fails += 1
                    print(f"[FAIL] README table {spec['prefix']} :: {label} :: {col}: got {cell!r}, expected {cell_spec}")
                elif verbose:
                    print(f"[ OK ] README table {spec['prefix']} :: {label} :: {col} = {cell}")

    for t in tables:
        if any(t["section"].startswith(s["prefix"]) and t["header"] and t["header"][0] == s["key"]
               for s in TABLE_SPECS):
            continue
        if t["section"].startswith("5. Shipped results files"):
            continue
        checks += 1
        fails += 1
        print(f"[FAIL] README table is not registered in TABLE_SPECS: {t['section']} / {t['header'][:2]}")

    for section_prefix, phrase, label in README_ANCHORS:
        checks += 1
        section = _section_text(text, section_prefix)
        if not section:
            fails += 1
            print(f"[FAIL] README section missing: {section_prefix or 'header'} ({label})")
            continue
        if _norm_ws(phrase) not in _norm_ws(section):
            fails += 1
            print(f"[FAIL] README anchor missing ({label}) in {section_prefix or 'header'}: {phrase!r}")
        elif verbose:
            print(f"[ OK ] README anchor {label} in {section_prefix or 'header'}")

    return checks, fails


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

    readme_checks, readme_fails = check_readme(README, verbose=verbose)
    fails += readme_fails

    total = len(CHECKS) + len(DERIVED) + len(DELTAS) + readme_checks
    print(f"\n{total - fails}/{total} checks passed, {fails} failed "
          f"({len(CHECKS)} values, {len(DERIVED)} error-split counts, {len(DELTAS)} deltas, "
          f"{readme_checks} README table/anchor checks)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
