#!/usr/bin/env python3
"""Swap the reranker to Qwen3-Reranker-0.6B, everything else unchanged:

  RRF(BM25 + BGE-M3) -> metadata filter -> pool top-50 -> rerank with
  [ticker | year | doc_type] provenance header -> alpha=0.75 fusion.

Qwen3-Reranker is a generative reranker: score = P("yes") from the last-token
logits over the {no, yes} pair, using the official chat template.
"""
import os, sys, json, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
from pathlib import Path
from run_baselines import load_records, build_corpus, per_record_metrics, aggregate

BGE = Path("../runs/bge_m3")
MODEL = "../models/Qwen3-Reranker-0.6B"
DEPTH, K_RRF = 50, 60
INSTRUCT = "Given a financial question, retrieve passages from SEC filings that answer it"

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

cache = BGE / "qwen3_header_depth50_scores.npz"
if cache.exists():
    z = np.load(cache)
    sc = {(int(i), int(j)): float(v) for (i, j), v in zip(z["keys"], z["vals"])}
    print(f"loaded cached Qwen3 scores: {len(sc)}", flush=True)
else:
    todo = [(i, int(j)) for i in range(N) for j in pool[i][:DEPTH]]
    print(f"scoring {len(todo)} pairs with Qwen3-Reranker-0.6B", flush=True)
    import torch
    from sentence_transformers import CrossEncoder

    ce = CrossEncoder(MODEL, device="cuda", max_length=1024)
    t0 = time.time()
    sc, B = {}, 8
    for s in range(0, len(todo), B):
        chunk = todo[s:s + B]
        vals = ce.predict([(recs[i]["question"], hdr[j] + texts[j]) for i, j in chunk],
                          prompt=INSTRUCT, batch_size=B, show_progress_bar=False)
        for k, val in zip(chunk, np.asarray(vals, dtype=float).ravel()):
            sc[k] = float(val)
        if s % (B * 100) == 0:
            el = time.time() - t0
            d = min(s + B, len(todo))
            print(f"  {d}/{len(todo)}  {el:.0f}s  eta {el/d*(len(todo)-d):.0f}s", flush=True)
    np.savez_compressed(cache, keys=np.array(list(sc.keys()), dtype=np.int32),
                        vals=np.array(list(sc.values()), dtype=np.float32))
    print(f"scored in {time.time()-t0:.0f}s ({len(todo)/(time.time()-t0):.1f} pairs/s)", flush=True)
    del ce
    torch.cuda.empty_cache()


def zs(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def rank(i, depth, alpha, scores):
    head = pool[i][:depth]
    s = zs(np.array([scores[(i, int(j))] for j in head], dtype=np.float32))
    r = zs(rrf[i, head].astype(np.float32))
    return np.concatenate([head[np.argsort(-(alpha * s + (1 - alpha) * r), kind="stable")], pool[i][depth:]])


def _ndcg20(rk, g):
    hits = np.flatnonzero(np.isin(rk[:20], list(g)))
    idcg = sum(1 / np.log2(p + 2) for p in range(min(len(g), 20)))
    if not idcg:
        return 0.0
    return sum(1 / np.log2(p + 2) for p in hits) / idcg


def block(rks):
    rows = [per_record_metrics(rks[i], golds[i]) for i in range(N)]
    res = {k: aggregate(rows, k) for k in rows[0]}
    res["recall@50"] = 100 * float(np.mean([np.isin(rks[i][:50], list(golds[i])).sum() / len(golds[i]) for i in range(N)]))
    for k in (10, 20, 50):
        res[f"hit@{k}"] = 100 * float(np.mean([1.0 if set(rks[i][:k]) & golds[i] else 0.0 for i in range(N)]))
    res["ndcg@20"] = 100 * float(np.mean([_ndcg20(rks[i], golds[i]) for i in range(N)]))
    return res


# bge reference (same config)
zb = np.load(BGE / "header_depth50_scores.npz")
bge_sc = {(int(i), int(j)): float(v) for (i, j), v in zip(zb["keys"], zb["vals"])}

out = {}
print(f"\n{'配置':44s} {'R@1':>6s} {'R@10':>6s} {'R@20':>6s} {'MRR':>6s} {'nDCG@10':>8s} {'nDCG@20':>8s} {'H@10':>6s} {'H@20':>6s}")
cfgs = [("BGE-reranker | depth50 α=0.75", 50, 0.75, bge_sc),
        ("Qwen3-Reranker | depth50 α=0.75", 50, 0.75, sc),
        ("Qwen3-Reranker | depth50 α=0.5", 50, 0.5, sc),
        ("Qwen3-Reranker | depth50 α=1.0", 50, 1.0, sc),
        ("Qwen3-Reranker | depth20 α=0.75", 20, 0.75, sc)]
store = {}
for label, depth, alpha, scores in cfgs:
    rks = [rank(i, depth, alpha, scores) for i in range(N)]
    store[label] = rks
    out[label] = block(rks)
    r = out[label]
    print(f"{label:44s} {r['recall@1']:6.2f} {r['recall@10']:6.2f} {r['recall@20']:6.2f} {r['mrr']:6.2f} "
          f"{r['ndcg@10']:8.2f} {r['ndcg@20']:8.2f} {r['hit@10']:6.2f} {r['hit@20']:6.2f}")

a, b = store["BGE-reranker | depth50 α=0.75"], store["Qwen3-Reranker | depth50 α=0.75"]
for k in (10, 20):
    g = sum(1 for i in range(N) if not (set(a[i][:k]) & golds[i]) and (set(b[i][:k]) & golds[i]))
    l = sum(1 for i in range(N) if (set(a[i][:k]) & golds[i]) and not (set(b[i][:k]) & golds[i]))
    print(f"  记录级 Hit@{k}: BGE→Qwen3 +{g} / -{l}   (z={(g-l)/np.sqrt(max(g+l,1)):.2f})")

json.dump(out, open(BGE / "reranker_swap_qwen3.json", "w"), indent=1)
print("\nwrote", BGE / "reranker_swap_qwen3.json")
