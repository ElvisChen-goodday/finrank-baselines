#!/usr/bin/env python3
"""Depth-50 rerank + score fusion on the filtered pool (173 candidates).

Pipeline: hybrid RRF -> metadata filter -> top-50 -> bge-reranker-v2-m3 (1024) -> fusion with RRF.
Reuses the depth-20 CE scores already cached, so only ~30 new pairs per record are scored.
Writes runs/bge_m3/depth50_scores.npz and depth50_fusion.json.
"""
import os, json, time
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

heads = [allowed[i][np.argsort(-rrf[i, allowed[i]])][:DEPTH] for i in range(N)]
# reuse cached depth-20 CE scores (they were computed for the same hybrid head)
zc = np.load(BGE / "filtered_rerank_scores.npz")
have = {(int(i), int(j)): float(v) for (i, j), v in zip(zc["keys"], zc["vals"])}
todo = [(i, int(j)) for i in range(N) for j in heads[i] if (i, int(j)) not in have]
print(f"records={N} depth={DEPTH} cached={len(have)} pairs_to_score={len(todo)}", flush=True)

if todo:
    import torch
    from sentence_transformers import CrossEncoder
    t0 = time.time()
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=1024,
                      device="cuda" if torch.cuda.is_available() else "cpu")
    B = 16
    new = {}
    for s in range(0, len(todo), B):
        chunk = todo[s:s + B]
        v = ce.predict([(recs[i]["question"], texts[j]) for i, j in chunk], batch_size=B, show_progress_bar=False)
        for k, val in zip(chunk, v):
            new[k] = float(val)
        if s % (B * 50) == 0:
            el = time.time() - t0
            done = min(s + B, len(todo))
            print(f"  {done}/{len(todo)}  {el:.0f}s  eta {el/done*(len(todo)-done):.0f}s", flush=True)
    have.update(new)
    keys = np.array(list(have.keys()), dtype=np.int32)
    vals = np.array([have[k] for k in have], dtype=np.float32)
    np.savez_compressed(BGE / "depth50_scores.npz", keys=keys, vals=vals)
    print(f"scored {len(todo)} new pairs in {time.time()-t0:.0f}s; total cached {len(have)}", flush=True)


def zs(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def ranking(i, depth, alpha):
    full = allowed[i][np.argsort(-rrf[i, allowed[i]])]
    head = full[:depth]
    if alpha is None:                            # pure first stage
        return full
    s_ce = zs(np.array([have[(i, int(j))] for j in head], dtype=np.float32))
    s_rr = zs(rrf[i, head].astype(np.float32))
    order = np.argsort(-(alpha * s_ce + (1 - alpha) * s_rr), kind="stable")
    return np.concatenate([head[order], full[depth:]])


def block(rks):
    rows = [per_record_metrics(rks[i], golds[i]) for i in range(N)]
    res = {k: aggregate(rows, k) for k in rows[0]}
    for k in (1, 10, 20):
        res[f"hit@{k}"] = 100 * float(np.mean([1.0 if set(rks[i][:k]) & golds[i] else 0.0 for i in range(N)]))
    return res


out = {"depth": DEPTH, "pool": float(np.mean([len(a) for a in allowed])), "sweeps": {}}
print(f"\n{'depth/alpha':>14s} {'R@1':>6s} {'R@10':>6s} {'R@20':>6s} {'MRR':>6s} {'nDCG@10':>8s} {'Hit@10':>7s} {'Hit@20':>7s}")
print(f"{'20 / none':>14s} " + " ".join(f"{v:6.2f}" for v in [17.24, 60.94, 72.79, 43.55, 42.94, 76.29, np.nan]))
for depth in (20, DEPTH):
    for alpha in (None, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        rks = [ranking(i, depth, alpha) for i in range(N)]
        res = block(rks)
        tag = f"{depth} / {'none' if alpha is None else alpha}"
        out["sweeps"][tag] = res
        print(f"{tag:>14s} " + " ".join(f"{res[c]:6.2f}" for c in ("recall@1", "recall@10", "recall@20", "mrr", "ndcg@10", "hit@10", "hit@20")))
json.dump(out, open(BGE / "depth50_fusion.json", "w"), indent=1)

# how many of the 163 B-class misses get rescued
base = [ranking(i, 20, 1.0) for i in range(N)]
Bc = [i for i in range(N) if not (set(base[i][:10]) & golds[i]) and not (set(base[i][:20]) & golds[i])]
best_tag = max(((t, r["hit@10"]) for t, r in out["sweeps"].items() if t.startswith("50")), key=lambda x: x[1])[0]
alpha_best = float(best_tag.split("/")[1])
rks50 = [ranking(i, DEPTH, alpha_best) for i in range(N)]
rescued = sum(1 for i in Bc if set(rks50[i][:10]) & golds[i])
print(f"\nB-class misses under depth-20/pure-CE: {len(Bc)}; rescued by depth-50 + fusion(alpha={alpha_best}): {rescued}")
out["B_class"] = {"n": len(Bc), "rescued": rescued, "alpha": alpha_best}
json.dump(out, open(BGE / "depth50_fusion.json", "w"), indent=1)
print("wrote", BGE / "depth50_fusion.json")
