"""Explain the ticker-mention paradox: control for sector, and compare the
hard-negative category mix between questions that name the ticker and those
that do not. Read-only, uses cached score matrices."""
import os, sys, json, re, collections
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
from run_baselines import load_records, build_corpus, per_record_metrics, aggregate

recs = load_records("../FinRank.jsonl")
texts, meta, index = build_corpus(recs)
golds = [{index[p["text"]] for p in r["passages"] if str(p["text"]).strip()} for r in recs]
N = len(recs)
S_bge = np.load("../runs/bge_m3/scores_bge_m3_1024.npy").astype(np.float32)
rk_bge = np.argsort(-S_bge, axis=1)

tax = json.load(open("../hn_taxonomy.json", encoding="utf-8"))
cat_by_rec = collections.defaultdict(list)
for t in tax:
    cat_by_rec[t["record_id"]].append(t["category"])


def has_ticker(r):
    t = r["ticker"]
    return re.search(r"(?<![A-Za-z])" + re.escape(t) + r"(?![A-Za-z])", r["question"]) is not None


def r10(ix):
    if not ix:
        return None, 0
    rows = [per_record_metrics(rk_bge[i], golds[i]) for i in ix]
    return aggregate(rows, "recall@10"), len(ix)


print("== A) bge-m3 R@10, ticker-mention split WITHIN each sector ==")
print(f"{'sector':16s} {'ticker':>14s} {'no ticker':>14s} {'delta':>7s}")
for sec in sorted({r["industry"] for r in recs}):
    a = [i for i, r in enumerate(recs) if r["industry"] == sec and has_ticker(r)]
    b = [i for i, r in enumerate(recs) if r["industry"] == sec and not has_ticker(r)]
    ra, na = r10(a); rb, nb = r10(b)
    print(f"{sec:16s} {ra:6.2f} (n={na:3d}) {rb:6.2f} (n={nb:3d}) {ra-rb:+7.2f}" if ra and rb else f"{sec:16s} n/a ({na}/{nb})")

print("\n== B) hard-negative category mix by ticker-mention ==")
order = ["same_industry_other_company", "same_company_other_year_or_doc", "same_company_same_year_doc", "cross_industry"]
print(f"{'category':32s} {'ticker':>10s} {'no ticker':>10s}")
for c in order:
    x = sum(1 for r in recs if has_ticker(r) for t in cat_by_rec.get(r["id"], []) if t == c)
    y = sum(1 for r in recs if not has_ticker(r) for t in cat_by_rec.get(r["id"], []) if t == c)
    tx = sum(len(cat_by_rec.get(r["id"], [])) for r in recs if has_ticker(r))
    ty = sum(len(cat_by_rec.get(r["id"], [])) for r in recs if not has_ticker(r))
    print(f"{c:32s} {100*x/max(tx,1):9.1f}% {100*y/max(ty,1):9.1f}%")

print("\n== C) other confounders: ticker-mention vs question length, difficulty, passage_type ==")
for g, sel in (("has ticker", has_ticker), ("no ticker", lambda r: not has_ticker(r))):
    ix = [r for r in recs if sel(r)]
    print(f"{g:11s} n={len(ix):4d} 中位词数={np.median([len(r['question'].split()) for r in ix]):5.1f} "
          f"Hard占比={100*np.mean([r['difficulty']=='Hard' for r in ix]):5.1f}% "
          f"多段占比={100*np.mean([r['passage_type']=='Multi-Passage' for r in ix]):5.1f}% "
          f"gold均值={np.mean([len(r['passages']) for r in ix]):.2f} "
          f"sector={dict(collections.Counter(r['industry'] for r in ix))}")
