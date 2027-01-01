# Evaluation Card — FinRank retrieval baselines (retrospective)

> Public self-audit using the [Financial RAG Evaluation & Audit Framework](https://github.com/ElvisChen-goodday/financial-rag-eval). It was written after the runs, not as a pre-run contract.

## 1. Claim and scope

- **Claim:** On the 1,185 FinRank queries, an oracle metadata filter (`ticker`, `year`, `doc_type`) applied to the same Hybrid RRF ranking raises **R@10 from 37.91 to 60.94** (+23.03pp). This is an **oracle** upper bound; the strongest unfiltered result is **40.79**.
- **Primary metric:** R@10.
- **Guardrail / secondary:** MRR; in-record MRR / nDCG@5; pairwise hard-negative accuracy.
- **Decision requested:** publish as a retrieval benchmark and ceiling study; **not** a deployable open-corpus result.
- **Owner:** Ziyin Chen.
- **Date / commit:** 2027-01-01 / `3fa9346` (current main result commit; this card is a later documentation change).

## 2. Data and population

- **Dataset / version:** FinRank release, 1,185 queries and 5,230 unique non-empty passages; `FinRank.jsonl` is 34,129,228 bytes with SHA256 `e9295f680bd6085362486c90c170bce243be7f85ed18074d6ba21cb75141ac78`.
- **Corpus construction:** gold passages ∪ hard negatives; this is a labelled retrieval pool, **not an open SEC filing corpus**.
- **Split:** tuning and evaluation use the same 1,185 questions; no held-out tuning split.
- **Gold audit:** upstream release labels; no independent re-adjudication artifact is shipped.
- **Leakage check:** no gold-in-prompt path; however, the corpus contains gold by construction and configuration choices were made on the evaluation set.
- **n:** 1,185 queries; 5,230 passages; 10-K 1,048 / 10-Q 137; qualitative 809 / quantitative 376.

## 3. Configuration

- **Retriever / index:** TF-IDF, BM25, BGE-M3 dense (full-corpus dot product, no ANN); hybrid RRF k=60.
- **Router / filters:** no learned router; metadata filter is an **oracle** condition, not a prediction.
- **Reranker:** `bge-reranker-v2-m3`; Qwen3-Reranker-0.6B; probabilities over the candidate pool.
- **Generator:** N/A — retrieval-only repository.
- **Judge:** N/A.
- **K / pool size / context budget:** R@10; oracle pool mean 172.95 candidates; in-record `L_r = gold ∪ hard_negatives`.
- **Seed / environment lock:** no seed/config manifest; dense and reranker scripts are shipped; model versions are recorded in result JSONs.

## 4. Retrieval and context

| Check | Result | Oracle? | Notes |
|---|---:|---|---|
| Corpus passages | 5,230 | no | gold ∪ hard negatives; not open corpus |
| Route recall / misroute | N/A | N/A | no router |
| Candidate pool size | 5,230 unfiltered; mean 172.95 oracle | mixed | metadata rows use given filing identity |
| Metadata filter false negatives | 33 records lose some gold; 2 lose all gold | yes | filter is oracle |
| Recall@10 — unfiltered | **40.79** best | no | BGE-M3 + bge-reranker top-20 |
| Recall@10 — same-method oracle | **60.94** | **yes** | Hybrid RRF with oracle metadata |
| Recall@10 — best oracle | **70.33** | **yes** | Qwen3-Reranker, depth 50, α=0.75 |
| Hit@K / MRR / nDCG@K | reported | mixed | MRR 26.40–51.28 depending on row |
| Gold-in-context coverage | N/A | N/A | retrieval-only |
| Truncation rate | not in verifier | no | 69.3% of passages >512 tokens; 26.6% >1,024 |
| Oracle ceiling | see rows 10–16 | **yes** | not deployable |

## 5. Generation and judge

- **Numeric / table tasks:** N/A.
- **Narrative tasks:** N/A.
- **Judge:** N/A; this repository has no LLM judge.

## 6. Paired decision

- **Decision:** publish as a **descriptive benchmark/ceiling study**, not an end-to-end improvement claim.
- **Paired evidence:** no per-question paired p-values or CIs are shipped; no `fixed / broken` table; tuning and evaluation use the same questions.
- **Metric caveat:** `60.94`, `70.33` and `70.30` are oracle-conditioned; `40.79` is the strongest unfiltered row.
- **Negative results retained:** Hybrid RRF alone 37.91 < dense 38.32; metadata-filtered reranking does not beat filtered Hybrid RRF; query rewrite is not a substitute for metadata.

## 7. Cost and latency

- **Tokens / calls / latency:** not measured in the shipped artifacts; no token accounting.
- **Budget status:** N/A — offline retrieval study.

## 8. Limitations and boundaries

- Oracle metadata filter; gold ∪ hard-negatives corpus; tuning/evaluation same 1,185 questions.
- No inference tests / CIs / paired fixed-broken; no independent gold audit or sign-off.
- Dense vectors and cross-encoders truncate long passages; token counts are outside the verifier.
- Data licence: FinRank data is not redistributed; see [LICENSE](../LICENSE).

## 9. Reproduction

```bash
python verify_results.py          # 504 checks
python selftest_verify.py         # 10 mutation tests
```

- **Result artifacts:** `results/*.json`
- **Verifier / CI:** `verify_results.py`; GitHub Actions workflow
- **Claim register rows:** `FINRANK-ORACLE-01`, `FINRANK-UNFILTERED-01`

## 10. Sign-off

- **Retrieval owner:** Ziyin Chen / 2027-01-01 (self-review)
- **Evaluation owner:** Ziyin Chen / 2027-01-01 (self-review)
- **Audit owner:** not independently assigned — no third-party sign-off
