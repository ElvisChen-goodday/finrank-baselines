# finrank-baselines

Independent reproduction and extension of the **FinRank** retrieval benchmark (SEC 10-K/10-Q
filings): **1,185 queries**, a pooled corpus of **5,230** unique passages (gold passages +
hard negatives), and a measurement trail from sparse/dense baselines to metadata filtering,
provenance-headed reranking and a reranker swap.

Headline and table results in this README are checked against `results/*.json` by
`python verify_results.py`: row-level bindings cover the result tables, and section-scoped
anchors cover the listed prose values. Non-result numbers such as token counts, hashes,
years and formulas are outside that check — no model, no GPU, no dataset needed.

**Headline numbers, read with their condition.** The best row of the main table (**70.33**
R@10) is measured on an **oracle** candidate pool that assumes the query's filing identity
`(ticker, year, doc_type)` is known (§1, §2 rows 10–16). The strongest **unfiltered** number
in this repo is **40.79** R@10 (BGE-M3 + bge-reranker, §3.2). The two are not comparable and
are never added together.

---

## 1. Dataset and metric conventions

| Item | Value | Source |
|---|---|---|
| Queries | 1,185 | `repro_sparse.json` (`n_records`) |
| Corpus | 5,230 unique non-empty passages (gold ∪ hard negatives, first-occurrence dedup) | `repro_sparse.json` (`corpus_size`) |
| Document type | 10-K 1,048 · 10-Q 137 | `ablations.json` (`doc_type`) |
| Reasoning type | Qualitative 809 · Quantitative 376 | `ablations.json` (`reasoning_type`) |
| Difficulty | Easy 363 · Medium 484 · Hard 338 | `ablations.json` (`difficulty`) |
| Passage type | Single 409 · Multi 304 · Two 472 | `ablations.json` (`passage_type`) |
| Query rewrites | 819 questions | `repro_sparse.json` (`query_rewrite.n`) |

Metrics, fixed once in `baselines/run_baselines.py` and imported by every later script:

- **Global retrieval** — per-record `Recall@k = hits@k / |gold|`, averaged over records;
  MRR and nDCG@10 over the full ranked corpus.
- **In-record reranking** — rank only within `L_r = gold ∪ hard_negatives`: MRR, nDCG@5 and
  pairwise accuracy `hn_acc` (fraction of gold/hard-negative pairs where gold ≥ negative;
  ties count for gold). `rand_acc` repeats this against seed-42 random negatives. `L_r` is
  the dataset's labelled candidate set (gold passages plus that record's hard negatives; no
  retrieval step), so in-record is an oracle diagnostic of ranking quality — not a pipeline
  recall metric, and not comparable to the global Recall numbers.
- **Strata** — doc_type, reasoning_type, passage_type, difficulty.
- **Metadata filter oracle** — restrict candidates to the query's own
  `(ticker, year, doc_type)`; gold passages outside the pool count as missed. Every
  configuration in §2 that starts from this pool (rows 10–16, mean 173 candidates instead of
  5,230) inherits the same oracle assumption and is an upper bound, not a deployable result.

---

## 2. Results at a glance

> **Read the `oracle` column before quoting a row.** Rows 10–16 restrict the candidate pool to
> the query's own filing identity `(ticker, year, doc_type)` — information a deployable system
> would have to predict. They are upper bounds on a ~173-candidate pool, not deployable
> results. The strongest **unfiltered** configuration in this table is row 8 (**40.79** R@10).

| Method | R@10 | MRR | oracle | Source file |
|---|---|---|---|---|
| TF-IDF — paper | 32.82 | 23.88 | no | `paper_reference.json` |
| TF-IDF — this repo's run | **33.01** | 23.87 | no | `repro_sparse.json` |
| BM25 — paper | 32.10 | 23.78 | no | `paper_reference.json` |
| BM25 — this repo's run | **32.03** | 23.92 | no | `repro_sparse.json` |
| mpnet bi-encoder — paper | 31.77 | 22.24 | no | `paper_reference.json` |
| mpnet + CE rerank top-20 — paper | 35.19 | 26.92 | no | `paper_reference.json` |
| BGE-M3 @1024 (dense) | 38.32 | 26.40 | no | `results_bge_m3.json` |
| + bge-reranker-v2-m3 (top-20) | 40.79 | 29.11 | no | `results_bge_m3.json` |
| Hybrid RRF (BM25 + BGE-M3) | 37.91 | 27.79 | no | `extras_hybrid_meta_strata.json` |
| **+ metadata filter (ticker / year / doc_type)** | **60.94** | 43.34 | **yes** | `extras_hybrid_meta_strata.json` |
| filter → top-20 → bge-reranker (hybrid) | 60.87 | 44.47 | **yes** | `filtered_rerank.json` |
| + score fusion α=0.5 | 62.34 | 44.79 | **yes** | `fusion_sweep.json` |
| + provenance header, depth 50, α=0.5 | 64.49 | 46.67 | **yes** | `header_depth_results.json` |
| + provenance header, depth 50, α=0.75 (best bge-reranker run) | 64.94 | 47.98 | **yes** | `header_depth_results.json` |
| swap reranker → Qwen3-Reranker-0.6B, depth 50, α=0.75 | **70.33** | 50.81 | **yes** | `reranker_swap_qwen3.json` |
| fixed pipeline v1 (Qwen3, α=1, no fusion) | 70.30 | 51.28 | **yes** | `text_recall_pipeline.json` |

Rows 10–16 share one oracle pool: swapping the reranker, adding fusion, adding a provenance
header or changing depth do **not** remove the oracle assumption, so they cannot be compared
with rows 1–9 as if the same information were available to both.

---

## 3. Layers, methods and conclusions

### 3.1 Sparse baselines and the reproduction gap (`run_baselines.py`)

TF-IDF (sklearn, `sublinear_tf=True`) and BM25Okapi (`\w+` tokens) score all 5,230 passages;
dense is `all-mpnet-base-v2` with normalised dot products; the cross-encoder
(`ms-marco-MiniLM-L-6-v2`) reranks the dense top-20 only. The same script also computes the
in-record metrics, strata, the query-rewrite ablation and the metadata-filter oracle.

| Model | R@10 | MRR | nDCG@10 | inrec MRR | inrec nDCG@5 | hn_acc | rand_acc | Source |
|---|---|---|---|---|---|---|---|---|
| TF-IDF — this repo | 33.01 | 23.87 | 22.02 | 80.35 | 77.95 | 77.76 | 91.93 | `repro_sparse.json` |
| BM25 — this repo | 32.03 | 23.92 | 21.79 | 78.17 | 75.40 | 74.78 | 87.79 | `repro_sparse.json` |
| TF-IDF — paper | 32.82 | 23.88 | 21.93 | 80.35 | 77.95 | 77.76 | 91.93 | `paper_reference.json` |
| BM25 — paper | 32.10 | 23.78 | 21.77 | 78.17 | 75.40 | 74.78 | 87.79 | `paper_reference.json` |
| mpnet — paper | 31.77 | 22.24 | 20.37 | 78.57 | 74.74 | 74.45 | 93.74 | `paper_reference.json` |
| mpnet + CE — paper | 35.19 | 26.92 | 24.58 | 79.81 | 76.58 | 76.12 | 92.03 | `paper_reference.json` |

Query-rewrite ablation (819 questions), from `repro_sparse.json`:

| Retrieval | Raw question R@10 | Question + rewrites R@10 |
|---|---|---|
| TF-IDF | 32.41 | 41.29 |
| BM25 | 29.87 | 38.80 |

The rewrites are annotator-authored sub-question decompositions written with the gold evidence
in view (non-empty for 819 of 1,185 records), so the `+ rewrites` column is an oracle upper
bound on decomposition-assisted retrieval, not the effect of a deployable rewriter.

Oracle metadata filter on BM25 (`repro_sparse.json` → `metadata_filtered`): R@10 54.85,
MRR 41.74, mean candidates 172.95, hard negatives removed 92.87%, records losing any gold
passage 33, losing all gold passages 2.

**Conclusion.** Re-running the shipped script on the released `FinRank.jsonl` gives TF-IDF
33.01 / BM25 32.03; the paper's published table (32.82 / 32.10) is kept separately in
`paper_reference.json` and matches the benchmark release's own results file
(`upstream_release_results.json`) to two decimals. The dense mpnet rows are quoted from that
reference file only — they were not re-run here. Query rewrites help sparse retrieval a lot
(+8.88pp TF-IDF, +8.93pp BM25).

### 3.2 BGE-M3 dense + bge-reranker-v2-m3 (`run_bge_m3.py`)

`BAAI/bge-m3` encodes the corpus and the queries at `max_seq_length` 512 and 1024; scores are
full-corpus dot products (no ANN). `BAAI/bge-reranker-v2-m3` (`max_length=1024`) reranks the
top-20 head; the tail keeps the dense order. In-record metrics reuse the same scores.

| Configuration | R@10 | MRR | inrec MRR | inrec nDCG@5 | hn_acc | rand_acc | Source |
|---|---|---|---|---|---|---|---|
| bge-m3 @512 | 37.41 | – | – | – | – | – | `results_bge_m3.json` (`variants.512`) |
| bge-m3 @1024 | 38.32 | 26.40 | 82.96 | 80.29 | 80.30 | 94.90 | `results_bge_m3.json` (`variants.1024`) |
| + bge-reranker-v2-m3 (top-20) | 40.79 | 29.11 | 86.87 | 84.29 | 83.69 | 95.71 | `results_bge_m3.json` (`reranked_global_top20`, `rerank_inrec`) |

**Conclusion.** Replacing BM25 (32.03) with bge-m3@1024 buys +6.29pp R@10; the cross-encoder
rerank then adds only +2.47pp (38.32 → 40.79), lifting in-record MRR from 82.96 to 86.87
(+3.91pp). A stronger reranker is a last-mile gain, not a recall lever.

### 3.3 Hybrid RRF — a negative result (`analyze_bge_extras.py`)

Reciprocal-rank fusion of the two full-corpus rankings (`k=60`, no weights, no training):
score = Σ 1/(60 + rank).

| Ranking | R@10 | MRR | Source |
|---|---|---|---|
| BM25 (rerun) | 32.03 | 23.92 | `extras_hybrid_meta_strata.json` → `retrieval.bm25` |
| BGE-M3 @1024 | 38.32 | 26.40 | `retrieval.bge` |
| BGE-M3 + rerank | 40.79 | 29.11 | `retrieval.bge+rerank` |
| **Hybrid RRF** | **37.91** | 27.79 | `retrieval.hybrid` |

**Conclusion.** Fusion does not move the needle: 37.91 sits below the dense single leg 38.32 —
the dense leg already dominates BM25, and unweighted RRF pulls the weaker signal back in.

### 3.4 Metadata filtering — the largest single lever

Hard filter on the query's own `(ticker, year, doc_type)`: 5,230 candidates → 172.95 on
average; 92.87% of hard negatives are eliminated; golds outside the pool count as missed
(33 records lose some gold, 2 lose all).

| Ranking (filtered) | R@10 | Source |
|---|---|---|
| BM25 | 54.85 | `extras_hybrid_meta_strata.json` → `metadata_filtered.bm25` |
| BGE-M3 @1024 | 57.57 | `metadata_filtered.bge` |
| **Hybrid RRF** | **60.94** | `metadata_filtered.hybrid` |
| BGE-M3 + rerank † | 55.19 | `metadata_filtered.bge+rerank` |

† Approximation, not filter-first reranking: its CE scores are the cached unfiltered BGE
top-20 head from §3.2, with the metadata mask applied afterwards. The proper filter-first CE
rerank is in §3.5 (`bge_filtered + bge-reranker`, 60.05).

Tie-breaking note: the same filtered-BGE configuration reads 57.57 here
(`metadata_filtered.bge`) and 57.70 in §3.5 (`results.bge_filtered`). Both files are correct:
the first masks a full-length 5,230 ranking, the second sorts only the ~173 allowed ids, and
the unstable `np.argsort` breaks exact float32 score ties differently at the two array
lengths (one top-10 item swaps in 9 of 1,185 records, 0.13pp).

**Conclusion.** On the oracle-filtered pool, structured priors beat a stronger model by an
order of magnitude: the filter adds +23.03pp over unfiltered hybrid (37.91 → 60.94), and
+22.62pp over unfiltered BGE (38.32 → 60.94). Filtered BM25 (54.85) lands on the paper's
filtered-BM25 number (55.0). The oracle is doing the work here, not the ranker: with the
filing identity known, the pool shrinks from 5,230 to ~173 candidates. What this experiment
supports is "structured priors are worth more than a better reranker when the metadata is
available", not "+22.62pp for a deployable pipeline"; the query-side cost of recovering
`(ticker, year, doc_type)` is not measured in this repo.

### 3.5 Filter-first reranking, score fusion and depth 50

- `run_filtered_rerank.py` — filter first, then rerank the pool's top-20 with bge-reranker.
- `fusion_sweep.py` — per-query z-score fusion `score = α·z(CE) + (1−α)·z(RRF)` over
  α ∈ {0, .25, .4, .5, .6, .75, 1}.
- `run_depth50.py` — same pipeline with an in-pool depth of 50 (reuses the cached depth-20
  pairs; scores 30 more pairs per record).

| Configuration | R@10 | MRR / hit@10 | Source |
|---|---|---|---|
| bge_filtered (no rerank) | 57.70 | – | `filtered_rerank.json` → `results.bge_filtered` |
| hybrid_filtered (no rerank) | 60.94 | – | `results.hybrid_filtered` |
| bge_filtered + bge-reranker | 60.05 | – | `results.bge_filtered+rerank` |
| hybrid_filtered + bge-reranker | 60.87 | hit@10 76.79 | `results.hybrid_filtered+rerank` |
| fusion α=0.0 | 60.94 | – | `fusion_sweep.json` → `"0.0"` |
| fusion α=0.4 | 62.30 | – | `"0.4"` |
| **fusion α=0.5** | **62.34** | MRR 44.79 · hit@10 77.89 | `"0.5"` |
| fusion α=0.75 | 62.11 | – | `"0.75"` |
| fusion α=1.0 (pure CE) | 60.87 | – | `"1.0"` |
| hybrid, depth 20, α=0.5 | 62.34 | – | `depth50_fusion.json` → `sweeps["20 / 0.5"]` |
| hybrid, depth 50, α=0.5 | 62.12 | – | `sweeps["50 / 0.5"]` |
| hybrid, depth 50, α=0.75 | 61.96 | – | `sweeps["50 / 0.75"]` |
| depth-50 rescue of B-class misses | 6 of 165 | – | `depth50_fusion.json` → `B_class` |

**Conclusion.** Inside the narrow 173-candidate pool, pure CE reranking is worthless for the
hybrid ranking (60.87 vs 60.94 without rerank); treating the CE score as a correction signal
via α-fusion is what works (+1.40pp at α=0.5). Deepening the rerank head to 50 does not help
without extra context.

### 3.6 Provenance header + depth 20/50 (`run_header_depth.py`)

The passage is prefixed with a compact header `[ticker | year | doc_type]` before being fed to
the reranker; 8 configurations (header on/off × depth 20/50 × α 0.5/0.75/1.0) are evaluated on
all 1,185 queries; depth-50 scores are computed once and reused for depth-20.

| Configuration | R@10 | hit@10 | MRR | Source (`header_depth_results.json` key) |
|---|---|---|---|---|
| no header, depth 20, α=0.5 | 62.34 | – | – | `no header \| depth20 a=0.5` |
| no header, depth 50, α=0.5 | 62.12 | – | – | `no header \| depth50 a=0.5` |
| header, depth 20, α=0.5 | 64.09 | 79.41 | – | `HEADER \| depth20 a=0.5` |
| header, depth 50, α=0.5 | 64.49 | 79.75 | – | `HEADER \| depth50 a=0.5` |
| **header, depth 50, α=0.75 (best)** | **64.94** | **80.00** | 47.98 | `HEADER \| depth50 a=0.75` |
| header, depth 50, α=1.0 | 63.76 | – | – | `HEADER \| depth50 a=1.0` |

**Conclusion.** A zero-cost provenance header gives the cross-encoder the filing identity it
cannot see in the passage text: +1.75pp at depth 20 (62.34 → 64.09), +2.37pp at depth 50
(62.12 → 64.49). Going from depth 20 to 50 under the best setting is worth about 0.4pp.

### 3.7 Reranker swap: Qwen3-Reranker-0.6B and the fixed pipeline

`run_qwen3_rerank.py` keeps the pool, depth 50 and header, swaps the reranker for
`Qwen/Qwen3-Reranker-0.6B` scored as P("yes") from the last-token logits over {no, yes}
(official chat template + a finance instruction). `text_recall_pipeline.py` freezes the final
recipe (α=1, no fusion).

| Configuration | R@10 | R@1 | R@5 | MRR | nDCG@10 | hit@10 | Source |
|---|---|---|---|---|---|---|---|
| bge-reranker, depth 50, α=0.75 | 64.94 | – | – | – | – | – | `reranker_swap_qwen3.json` |
| Qwen3-Reranker, depth 20, α=0.75 | 66.96 | – | – | – | – | – | `reranker_swap_qwen3.json` |
| Qwen3-Reranker, depth 50, α=0.5 | 68.27 | – | – | – | – | – | `reranker_swap_qwen3.json` |
| Qwen3-Reranker, depth 50, α=1.0 | 70.30 | – | – | – | – | – | `reranker_swap_qwen3.json` |
| **Qwen3-Reranker, depth 50, α=0.75** | **70.33** | 20.79 | 57.09 | 50.81 | 50.88 | 85.06 | `reranker_swap_qwen3.json` |
| fixed pipeline v1 (α=1) | 70.30 | 21.44 | 55.47 | 51.28 | 51.18 | 85.06 | `text_recall_pipeline.json` |

Fixed pipeline v1 also reports R@20 79.60, R@50 86.03, hit@20 91.05, hit@50 94.26.

**Conclusion.** On the oracle-filtered pool, a generative cross-encoder (Qwen3-Reranker-0.6B)
improves R@10 by +5.39pp over bge-reranker-v2-m3 at the same depth and header (64.94 → 70.33);
the simpler α=1 setting is within 0.04pp of the tuned α (70.30 vs 70.33), so fixed pipeline v1
(α=1) is what the repo recommends. That 70.33 is +38.30pp over unfiltered BM25 (32.03) — a
number that mixes a ranking gain with an oracle gain and should not be quoted as an
end-to-end improvement. The same recipe on the unfiltered pool has not been run here.

### 3.8 Error decomposition and C-class fixes

`error_analysis.py` splits the 275 misses of the best bge-reranker pipeline (910/1,185 reach
top-10 → hit@10 76.79) into three causes:

| Cause | Meaning | Records | Share of misses |
|---|---|---|---|
| A | gold lost by the metadata filter | 2 | 0.7% |
| B | gold is in the pool but beyond depth 20 | 163 | 59.3% |
| C | gold is in the top-20 head but pushed out by the rerank | 110 | 40.0% |

(63 of the 110 C cases had the best gold within the first-stage top-10.)

The follow-up scripts try to repair the C class on the 110 C records plus 200 controls:

| Experiment | Result | Source |
|---|---|---|
| pure CE (α=1) on the filtered pool | R@10 60.87 | `c_fix_experiments.json` |
| fusion α=0.5 | R@10 62.34 | `c_fix_experiments.json` |
| demotion cap d=0 / d=2 / d=5 | R@10 50.40 / 57.69 / 60.21 | `c_fix_experiments.json` |
| no rerank (pure RRF) | R@10 60.94 | `c_fix_experiments.json` |
| max_length 2048 (context) | 26 / 110 C recovered, 196 / 200 controls kept | `c_fix_context_meta.json` |
| + provenance header | 45 / 110 C recovered, 198 / 200 controls kept | `c_fix_context_meta.json` |
| on the stacked sample: header + α=0.5 fusion | 55 / 110 C recovered, 198 / 200 controls kept | `c_fix_stacking.json` |
| on the stacked sample: 2048 + α=0.5 fusion | 46 / 110 C recovered | `c_fix_stacking.json` |

**Conclusion.** Capping how far the reranker may demote a passage hurts every time; longer
context helps a little; the provenance header helps more; a header + score fusion repairs half
of the C class (55/110) at a 1% cost to the controls (198/200 kept). B-class misses are a
first-stage recall problem: the Recall@50 / Hit@50 ceiling is 86.03% / 94.26% for the filtered
RRF pool, against 50.43% / 64.22% (BM25), 61.92% / 75.86% (BGE-M3) and 65.41% / 78.99% (hybrid)
unfiltered (`k50_metrics.json`).

---

## 4. Reproducing

Data (not redistributed here):

```bash
curl -L -o FinRank.jsonl https://raw.githubusercontent.com/datanxt/FinRank/main/FinRank.jsonl
curl -L -o splits.json   https://raw.githubusercontent.com/datanxt/FinRank/main/splits.json
```

The `FinRank.jsonl` used for every run here is 34,129,228 bytes and hashes to
`sha256 e9295f680bd6085362486c90c170bce243be7f85ed18074d6ba21cb75141ac78` — byte-identical to
`datanxt/FinRank` main.

Scripts are written for a working directory of `baselines/`, with `FinRank.jsonl` one level up
and score caches under `../repro_sparse/` and `../runs/bge_m3/`:

```bash
cd baselines
pip install -r requirements.txt

python validate_release.py --data ../FinRank.jsonl     # expect: validated 1185 records: 0 violation(s)

# 1) sparse baselines (this repo's run -> results/repro_sparse.json)
python run_baselines.py --data ../FinRank.jsonl --out ../repro_sparse --skip-neural

# 2) BGE-M3 dense + bge-reranker-v2-m3  (writes ../runs/bge_m3/*)
python run_bge_m3.py ../FinRank.jsonl ../runs/bge_m3
python analyze_bge_extras.py ../FinRank.jsonl          # hybrid RRF + metadata filter + strata
python run_filtered_rerank.py ../FinRank.jsonl
python run_depth50.py
python fusion_sweep.py
python run_header_depth.py
python run_qwen3_rerank.py                             # needs Qwen3-Reranker-0.6B in ../models/
python error_analysis.py
python k50_metrics.py
python text_recall_pipeline.py --data ../FinRank.jsonl --out ../runs/bge_m3
python c_fix_experiments.py
python c_fix_context_meta.py
python c_fix_stacking.py
```

`python verify_results.py` (repo root, stdlib only) re-checks the result tables and listed
prose anchors in this README against the shipped `results/*.json`; `python selftest_verify.py`
mutation-tests those README checks. CI runs both on every push (`.github/workflows/verify.yml`).

## 5. Shipped results files

| File | Produced by | Contents |
|---|---|---|
| `results/repro_sparse.json` | `run_baselines.py --out ../repro_sparse --skip-neural` (writes `<out>/repro_sparse.json`) | this repo's sparse run: TF-IDF/BM25 global + in-record + strata + rewrite + metadata oracle |
| `results/results_bge_m3.json` | `run_bge_m3.py` | bge-m3 @512/@1024, bge-reranker top-20, in-record, per-record in-record MRR |
| `results/extras_hybrid_meta_strata.json` | `analyze_bge_extras.py` | hybrid RRF, metadata-filtered 4-way table, provenance strata |
| `results/filtered_rerank.json` | `analyze_filtered_rerank.py` | filter-first, top-20 rerank for BGE and hybrid |
| `results/fusion_sweep.json` | `fusion_sweep.py` | z-score α sweep |
| `results/depth50_fusion.json` | `run_depth50.py` | depth × α sweep, B-class rescue |
| `results/header_depth_results.json` | `run_header_depth.py` | 8 configs, header × depth × α |
| `results/reranker_swap_qwen3.json` | `run_qwen3_rerank.py` | bge-reranker vs Qwen3-Reranker at depth 20/50 and α |
| `results/text_recall_pipeline.json` | `text_recall_pipeline.py` | fixed pipeline v1 metrics (R@1–50, MRR, nDCG, hit@10–50) |
| `results/error_analysis.json` | `error_analysis.py` | 275 misses with cause A/B/C, pool rank, final rank |
| `results/c_fix_experiments.json` | `c_fix_experiments.py` | α fusion, demotion caps, no-rerank on the C sample |
| `results/c_fix_context_meta.json` | `c_fix_context_meta.py` | base vs max_length 2048 vs header (C recovered / controls kept) |
| `results/c_fix_stacking.json` | `c_fix_stacking.py` | header + fusion stacking on the C + controls sample |
| `results/k50_metrics.json` | `k50_metrics.py` | Recall@50 / Hit@50 for every pipeline |
| `results/ablations.json` | `run_baselines.py --out ../repro_sparse --skip-neural` (writes `<out>/ablations.json`) | stratum counts (doc type, reasoning, difficulty, passage type) |
| `results/paper_reference.json` | transcribed from the paper; read by `run_bge_m3.py` for its side-by-side printout | the paper's reported numbers (reference only, not measured here) |
| `results/upstream_release_results.json` | benchmark release | the FinRank release's own full results file (mpnet / mpnet+CE, strata, per-record arrays) — reference only |
| `results/upstream_extra_retrievers.json` | benchmark release | the release's extra-retriever table (bge-large, e5-mistral) — reference only |

## 6. Negative results worth keeping

- RRF hybrid 37.91 < dense single leg 38.32 (`extras_hybrid_meta_strata.json`).
- Filter-first rerank with bge-reranker: 60.87 vs 60.94 without rerank — no gain.
- Demotion caps hurt: 50.40 / 57.69 / 60.21 against 60.87 for pure CE.
- Depth 20 → 50 under the best header setting: ~0.4pp only.
- Query rewrite: sparse +8.88/+8.93pp; not a substitute for the metadata filter.

## Audit artifacts

Retrospective application of the [Financial RAG Evaluation & Audit Framework](https://github.com/ElvisChen-goodday/financial-rag-eval):

- [Evaluation Card](docs/evaluation-card.md) — claim, population, configuration, oracle conditions and boundaries
- [Claim Register](docs/claim-register.csv) — claim → artifact → verifier → limitation
- [G0–G5 Gap Audit](docs/gap-audit.md) — what is supported by shipped artifacts vs what remains partial

These documents do not change the reported results.

## 7. Limitations

- **One dense vector per passage with hard truncation.** With the bge-m3 tokenizer the pooled
  corpus has a median of 690 tokens (p90 1,541, max 8,139); 69.3% of passages exceed 512
  tokens and 26.6% exceed 1,024, so both `max_seq_length` settings in §3.2 drop the tail of
  many passages (tokens beyond the limit are not encoded into any vector — the corpus is
  passage-level, not chunked). The cross-encoders truncate too (1,024 for
  bge-reranker-v2-m3, 512 for the MiniLM in §3.1). These counts were measured on
  `FinRank.jsonl` with the bge-m3 tokenizer and are not covered by `verify_results.py`.
- **Tuning and evaluation use the same 1,185 questions.** α, depth, the provenance header and
  the reranker choice were selected on this set; no held-out tuning split and no confidence
  intervals or significance tests are reported.
- **Oracle-conditioned pieces.** The in-record pool `L_r` comes from labels, and the metadata
  filter assumes the filing identity `(ticker, year, doc_type)` of the query is known. The
  §2 rows 10–16 — including every headline best number (**60.94**, **70.33**, **70.30**) —
  sit on that filter's 173-candidate pool, so they are ceilings conditional on metadata being
  given, not end-to-end results. Nothing in this repo measures how much `(ticker, year,
  doc_type)` extraction from the raw question would cost or how often it would be wrong.

## 8. Notes on provenance

- Numbers measured by this repo come from `repro_sparse.json` and the `runs/bge_m3` result
  files listed above. The dense mpnet / mpnet+CE numbers in §3.1 come from the paper's
  reported table (`paper_reference.json`), which equals the benchmark release's own results
  file; they were not re-run here.
- `upstream_release_results.json` and `upstream_extra_retrievers.json` are the benchmark
  release's reference files (they were previously named `results.json` and
  `extra_retrievers.json`); they are kept for comparison only.
- Removed: `results/hit_at_k.json` (no shipped script produces it).

## 9. License

Code: MIT (see `LICENSE`). The FinRank dataset and paper text remain under their original
authors' terms; no benchmark data is redistributed in this repository.
