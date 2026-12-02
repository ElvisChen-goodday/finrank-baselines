#!/usr/bin/env python3
"""What to do about the 40% 'rerank pushes the gold out of top-10' failures.

Tests, all on cached CE scores (no GPU):
  1. how many of those cases does CE+RRF fusion (alpha=0.5) already fix
  2. a 'demotion cap': CE may promote freely but may demote an item by at most d
     positions relative to its first-stage rank (d = 0, 2, 5)
  3. diagnostics: are the harmed gold passages long (truncation at 1024 tokens)?
"""
import os, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, collections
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
    allowed.append(np.flatnonzero((meta_arr[:, 0] == key[0]) & (meta_arr[:, 1] == key[1]) & (meta_arr[:, 2] == key[2])))
z = np.load(BGE / "filtered_rerank_scores.npz")
ce = {(int(i), int(j)): float(v) for (i, j), v in zip(z["keys"], z["vals"])}


def zs(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def head_of(i):
    full = allowed[i][np.argsort(-rrf[i, allowed[i]])]
    return full[:TOPK], full[TOPK:]


def order_ce(i, head, alpha=1.0):
    s_ce = zs(np.array([ce[(i, int(j))] for j in head], dtype=np.float32))
    s_rr = zs(rrf[i, head].astype(np.float32))
    return np.argsort(-(alpha * s_ce + (1 - alpha) * s_rr), kind="stable")


def hit10(ranking, i):
    return bool(set(ranking[:10]) & golds[i])


def demotion_capped(i, head, tail, d):
    """CE order, but no item may fall more than d positions below its first-stage rank."""
    ce_order = order_ce(i, head)                     # indices into head
    fs_rank = {int(head[p]): p for p in range(len(head))}
    placed, out = set(), []
    for pos in range(len(head)):
        for p in ce_order:
            j = int(head[p])
            if j in placed:
                continue
            if pos - fs_rank[j] <= d:                # allowed to sit at pos
                out.append(j); placed.add(j); break
        else:                                        # nothing admissible: take best remaining by CE
            for p in ce_order:
                j = int(head[p])
                if j not in placed:
                    out.append(j); placed.add(j); break
    return np.concatenate([np.array(out, dtype=np.int64), tail])


def block(builder):
    rk = []
    for i in range(N):
        head, tail = head_of(i)
        rk.append(builder(i, head, tail))
    rows = [per_record_metrics(rk[i], golds[i]) for i in range(N)]
    res = {k: aggregate(rows, k) for k in rows[0]}
    for k in (1, 10):
        res[f"hit@{k}"] = 100 * float(np.mean([1.0 if set(rk[i][:k]) & golds[i] else 0.0 for i in range(N)]))
    return res, rk


variants = {
    "pure CE (alpha=1)":       lambda i, h, t: np.concatenate([h[order_ce(i, h, 1.0)], t]),
    "fusion alpha=0.5":        lambda i, h, t: np.concatenate([h[order_ce(i, h, 0.5)], t]),
    "demotion cap d=0":        lambda i, h, t: demotion_capped(i, h, t, 0),
    "demotion cap d=2":        lambda i, h, t: demotion_capped(i, h, t, 2),
    "demotion cap d=5":        lambda i, h, t: demotion_capped(i, h, t, 5),
    "no rerank (pure RRF)":    lambda i, h, t: np.concatenate([h, t]),
}
res, rk = {}, {}
for name, fn in variants.items():
    res[name], rk[name] = block(fn)

print(f"{'variant':24s} {'R@1':>6s} {'R@10':>6s} {'MRR':>6s} {'nDCG@10':>8s} {'Hit@10':>7s}")
for name in variants:
    r = res[name]
    print(f"{name:24s} " + " ".join(f"{r[c]:6.2f}" for c in ("recall@1", "recall@10", "mrr", "ndcg@10")) + f" {r['hit@10']:7.2f}")

# ---- how many of the 275 misses each variant fixes, and specifically the C class ----
base = rk["pure CE (alpha=1)"]
c_cases = [i for i in range(N) if not hit10(base[i], i) and set(base[i][:TOPK]) & golds[i]]
b_cases = [i for i in range(N) if not hit10(base[i], i) and not (set(base[i][:TOPK]) & golds[i])]
print(f"\nmisses under pure CE: {sum(1 for i in range(N) if not hit10(base[i], i))}  (C-class={len(c_cases)}  B-class={len(b_cases)})")
for name in ("fusion alpha=0.5", "demotion cap d=0", "demotion cap d=2", "demotion cap d=5"):
    fix_c = sum(1 for i in c_cases if hit10(rk[name][i], i))
    fix_b = sum(1 for i in b_cases if hit10(rk[name][i], i))
    print(f"  {name:22s} fixes {fix_c:3d}/{len(c_cases)} of C-class, {fix_b:2d}/{len(b_cases)} of B-class")

# ---- diagnostics: length of the harmed gold passages ----
def gold_words(i):
    return max(len(p["text"].split()) for p in recs[i]["passages"])


harm_words = [gold_words(i) for i in c_cases]
ok_words = [gold_words(i) for i in range(N) if hit10(base[i], i)]
print(f"\ngold length (words) for C-class misses: median {np.median(harm_words):.0f}, p75 {np.percentile(harm_words,75):.0f}, share>380w (=~512 tok): {100*np.mean(np.array(harm_words)>380):.0f}%")
print(f"gold length (words) for hits:            median {np.median(ok_words):.0f}, p75 {np.percentile(ok_words,75):.0f}, share>380w: {100*np.mean(np.array(ok_words)>380):.0f}%")

# ---- what pushed them out: CE score of gold vs the item that took its slot ----
drops = []
for i in c_cases:
    head, tail = head_of(i)
    ceo = order_ce(i, head, 1.0)
    pos = [p for p, idx in enumerate(ceo) if int(head[idx]) in golds[i]]
    if not pos:
        continue
    p = pos[0]
    gold_ce = min(ce[(i, int(head[idx]))] for idx in ceo[:p + 1] if int(head[idx]) in golds[i])
    intruders = [ce[(i, int(head[idx]))] for idx in ceo[:p]]
    drops.append((p + 1, gold_ce, max(intruders) if intruders else None,
                  max(len(texts[int(head[idx])].split()) for idx in ceo[:p]) if intruders else None))
print("\nC-class: where the best gold lands by CE, and the CE margin of what beat it")
print("  final CE rank histogram:", collections.Counter(d[0] for d in drops).most_common(6))
print(f"  mean |CE(gold)| = {np.mean([abs(d[1]) for d in drops]):.2f}; mean max CE(intruder) = {np.mean([d[2] for d in drops if d[2] is not None]):.2f}")
json.dump({"variants": res, "C_class": len(c_cases), "B_class": len(b_cases)}, open(BGE / "c_fix_experiments.json", "w"), indent=1)
print("\nwrote", BGE / "c_fix_experiments.json")
