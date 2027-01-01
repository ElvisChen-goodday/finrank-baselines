# G0–G5 Gap Audit — FinRank retrieval baselines (retrospective)

This is a self-audit against the [Financial RAG Evaluation & Audit Framework](https://github.com/ElvisChen-goodday/financial-rag-eval). It does not rerun a model, change a result, or claim third-party review.

| Gate | Status | Evidence in this repo | Gap / action |
|---|---|---|---|
| **G0 Contract** | **Partial — retrospective** | Claim and oracle labels are in README; primary metric R@10 | No pre-run contract or frozen decision rule. Add a next-run contract before tuning. |
| **G1 Data & leakage** | **Partial** | Dataset SHA256 and size; 1,185 queries / 5,230 passages; oracle filter has 33 partial / 2 total gold losses | Tuning and evaluation use the same 1,185 questions; no held-out split; no independent gold audit. Corpus is gold ∪ hard negatives, not an open filing corpus. |
| **G2 Retrieval ceiling** | **Partial** | Unfiltered 40.79; same-method oracle 60.94; best oracle 70.33; 275-miss error analysis | Candidate pool is constructed from gold plus hard negatives; the oracle metadata pool is not deployable; no open-corpus ceiling. |
| **G3 Controlled A/B** | **Partial** | Many same-set comparisons; negative results retained | No paired p-values/CIs or fixed/broken counts; configuration selection and evaluation share the same 1,185 questions. |
| **G4 Generation & judge** | **N/A** | No generation or LLM judge | Not applicable to this retrieval-only repository. |
| **G5 Release & audit** | **Partial** | 504 verifier checks + 10 mutation tests + CI; README limitations; oracle column | Missing Evaluation Card / Claim Register at the time of audit; no independent sign-off or config hash. |

## Bottom line

- **Supported:** table numbers are bound to `results/*.json`; oracle and unfiltered rows are clearly separated; negative results are documented.
- **Not supported:** an open-corpus deployment claim, a held-out tuning claim, or an inferential claim that the metadata filter improves retrieval on unseen questions.
- **Next:** write the pre-run contract, separate a tuning split if more tuning is planned, and keep the oracle label attached to every `60.94` / `70.33` / `70.30` quotation.
