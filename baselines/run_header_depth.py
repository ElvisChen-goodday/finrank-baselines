#!/usr/bin/env python3
"""Full-set (1185 records) evaluation of the two requested configs:

  A) provenance header + metadata filter + depth20 + fusion alpha=0.5
  B) provenance header + metadata filter + depth50 + fusion alpha=0.5

Scores header-prefixed pairs once at depth 50 (superset), reuses them for depth 20,
and reports record-level flips for both questions:
  1. effect of the provenance header (vs the already-cached no-header runs)
  2. effect of depth 50 vs depth 20 under the header
"""
import os, sys, json, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
from pathlib import Path
from run_baselines import load_records, build_corpus, per_record_metrics, aggregate

BGE = Path("../runs/bge_m3")
DEPTH, K_RRF = 50, 60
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
pool = [allowed[i][np.argsort(-rrf[i, allowed[i]])] for i in range(N)]
hdr = [f"[{t} | {y} | {d}] " for t, y, d in meta]

cache = BGE / "header_depth50_scores.npz"
if cache.exists():
    z = np.load(cache)
    hsc = {(int(i), int(j)): float(v) for (i, j), v in zip(z["keys"], z["vals"])}
    print(f"loaded cached header scores: {len(hsc)}", flush=True)
else:
    todo = [(i, int(j)) for i in range(N) for j in pool[i][:DEPTH]]
    print(f"scoring {len(todo)} header-prefixed pairs", flush=True)
    import torch
    from sentence_transformers import CrossEncoder
    t0 = time.time()
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=1024,
                      device="cuda" if torch.cuda.is_available() else "cpu")
    hsc, B = {}, 16
    for s in range(0, len(todo), B):
        chunk = todo[s:s + B]
        v = ce.predict([(recs[i]["question"], hdr[j] + texts[j]) for i, j in chunk],
                       batch_size=B, show_progress_bar=False)
        for k, val in zip(chunk, v):
            hsc[k] = float(val)
        if s % (B * 50) == 0:
            el = time.time() - t0
            d = min(s + B, len(todo))
            print(f"  {d}/{len(todo)}  {el:.0f}s  eta {el/d*(len(todo)-d):.0f}s", flush=True)
    np.savez_compressed(cache, keys=np.array(list(hsc.keys()), dtype=np.int32),
                        vals=np.array(list(hsc.values()), dtype=np.float32))
    print(f"scored in {time.time()-t0:.0f}s", flush=True)

# no-header CE scores (depth 50 cache holds both depth-20 and depth-50 pairs)
nsc = {}
for f in ("filtered_rerank_scores.npz", "depth50_scores.npz"):
    z = np.load(BGE / f)
    for (i, j), v in zip(z["keys"], z["vals"]):
        nsc[(int(i), int(j))] = float(v)


def zs(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def rank(i, depth, alpha, sc):
    head = pool[i][:depth]
    s = zs(np.array([sc[(i, int(j))] for j in head], dtype=np.float32))
    r = zs(rrf[i, head].astype(np.float32))
    return np.concatenate([head[np.argsort(-(alpha * s + (1 - alpha) * r), kind="stable")], pool[i][depth:]])


def block(rks):
    rows = [per_record_metrics(rks[i], golds[i]) for i in range(N)]
    res = {k: aggregate(rows, k) for k in rows[0]}
    res["recall@50"] = 100 * float(np.mean([np.isin(rks[i][:50], list(golds[i])).sum() / len(golds[i]) for i in range(N)]))
    for k in (10, 20, 50):
        res[f"hit@{k}"] = 100 * float(np.mean([1.0 if set(rks[i][:k]) & golds[i] else 0.0 for i in range(N)]))
    return res


def hit(rk, i, k):
    return bool(set(rk[:k]) & golds[i])


configs = {}
rk_store = {}
print(f"\n{'config':38s} {'R@10':>6s} {'R@20':>6s} {'MRR':>6s} {'nDCG@10':>8s} {'H@10':>6s} {'H@20':>6s} {'H@50':>6s}")
for label, depth, alpha, sc in (
        ("no header | depth20 a=0.5", 20, 0.5, nsc),
        ("no header | depth50 a=0.5", 50, 0.5, nsc),
        ("HEADER | depth20 a=0.5", 20, 0.5, hsc),
        ("HEADER | depth50 a=0.5", 50, 0.5, hsc),
        ("HEADER | depth20 a=0.75", 20, 0.75, hsc),
        ("HEADER | depth20 a=1.0", 20, 1.0, hsc),
        ("HEADER | depth50 a=0.75", 50, 0.75, hsc),
        ("HEADER | depth50 a=1.0", 50, 1.0, hsc)):
    rks = [rank(i, depth, alpha, sc) for i in range(N)]
    rk_store[label] = rks
    configs[label] = block(rks)
    r = configs[label]
    print(f"{label:38s} {r['recall@10']:6.2f} {r['recall@20']:6.2f} {r['mrr']:6.2f} {r['ndcg@10']:8.2f} "
          f"{r['hit@10']:6.2f} {r['hit@20']:6.2f} {r['hit@50']:6.2f}")

print("\n== (1) provenance header effect (same depth, same alpha) ==")
for k in (10, 20):
    for depth in (20, 50):
        a, b = rk_store[f"no header | depth{depth} a=0.5"], rk_store[f"HEADER | depth{depth} a=0.5"]
        g = sum(1 for i in range(N) if not hit(a[i], i, k) and hit(b[i], i, k))
        l = sum(1 for i in range(N) if hit(a[i], i, k) and not hit(b[i], i, k))
        print(f"  depth{depth} hit@{k}: {configs[f'no header | depth{depth} a=0.5'][f'hit@{k}']:.2f} -> "
              f"{configs[f'HEADER | depth{depth} a=0.5'][f'hit@{k}']:.2f}   (+{g} / -{l} records)")

print("\n== (2) depth 50 vs depth 20, both with header, alpha=0.5 ==")
for alpha in (0.5, 0.75, 1.0):
    a, b = rk_store[f"HEADER | depth20 a={alpha}"], rk_store[f"HEADER | depth50 a={alpha}"]
    for k in (10, 20):
        g = sum(1 for i in range(N) if not hit(a[i], i, k) and hit(b[i], i, k))
        l = sum(1 for i in range(N) if hit(a[i], i, k) and not hit(b[i], i, k))
        print(f"  alpha={alpha} hit@{k}: d20 {configs[f'HEADER | depth20 a={alpha}'][f'hit@{k}']:.2f} -> "
              f"d50 {configs[f'HEADER | depth50 a={alpha}'][f'hit@{k}']:.2f}   (+{g} / -{l})")

json.dump(configs, open(BGE / "header_depth_results.json", "w"), indent=1)
print("\nwrote", BGE / "header_depth_results.json")
