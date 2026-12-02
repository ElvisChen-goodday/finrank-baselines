#!/usr/bin/env python3
"""Can the C-class failures ('rerank pushes the gold out of top-10') be fixed by
giving the reranker either (b) more context or (c) the passage's provenance header?

Sample: all 110 C-class records + 200 randomly drawn records that pure-CE already
gets right (control), seed 0. Same filtered pool / same top-20 head as before.

Variants scored on identical pairs:
  base : bge-reranker-v2-m3, max_length=1024, raw passage          (cached)
  long : same model, max_length=2048, raw passage
  meta : max_length=1024, passage prefixed with [ticker | year | doc_type]
"""
import os, sys, json, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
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
zc = np.load(BGE / "filtered_rerank_scores.npz")
ce_cached = {(int(i), int(j)): float(v) for (i, j), v in zip(zc["keys"], zc["vals"])}


def head_of(i):
    return allowed[i][np.argsort(-rrf[i, allowed[i]])][:TOPK]


def hit10(ranking, i):
    return bool(set(ranking[:10]) & golds[i])


# reproduce base ordering to identify the C class
base_rk = {}
for i in range(N):
    h = head_of(i)
    s = np.array([ce_cached[(i, int(j))] for j in h], dtype=np.float32)
    base_rk[i] = h[np.argsort(-s, kind="stable")]
C = [i for i in range(N) if not hit10(base_rk[i], i) and set(base_rk[i]) & golds[i]]
hits = [i for i in range(N) if hit10(base_rk[i], i)]
rng = np.random.default_rng(0)
ctrl = sorted(rng.choice(hits, size=min(200, len(hits)), replace=False).tolist())
sample = C + ctrl
print(f"C-class={len(C)} control={len(ctrl)} sample={len(sample)} pairs={len(sample)*TOPK}", flush=True)

# passage provenance header (from the corpus meta of the passage's first occurrence)
hdr = [f"[{t} | {y} | {d}] " for t, y, d in meta]

import torch
from sentence_transformers import CrossEncoder


def run(tag, max_len, use_meta, batch):
    t0 = time.time()
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=max_len,
                      device="cuda" if torch.cuda.is_available() else "cpu")
    scores = {}
    for n, i in enumerate(sample):
        h = head_of(i)
        ps = [((hdr[j] if use_meta else "") + texts[j]) for j in h]
        v = ce.predict([(queries_i(i), p) for p in ps], batch_size=batch, show_progress_bar=False)
        for j, s in zip(h, v):
            scores[(i, int(j))] = float(s)
        if n % 25 == 0:
            print(f"  {tag}: {n}/{len(sample)}  {time.time()-t0:.0f}s", flush=True)
    del ce
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    json.dump({f"{k[0]},{k[1]}": v for k, v in scores.items()}, open(BGE / f"c_fix_{tag}.json", "w"))
    return scores


def queries_i(i):
    return recs[i]["question"]


res = {}
res["base"] = {(i, int(j)): ce_cached[(i, int(j))] for i in sample for j in head_of(i)}
res["long"] = run("long2048", 2048, False, 8)
res["meta"] = run("meta1024", 1024, True, 16)

print("\n== recovery on the 110 C-class records (Hit@10 on the filtered top-20) ==")
summary = {}
for tag in ("base", "long", "meta"):
    rec_c = sum(1 for i in C if hit10(head_of(i)[np.argsort(-np.array([res[tag][(i, int(j))] for j in head_of(i)]), kind="stable")], i))
    rec_k = sum(1 for i in ctrl if hit10(head_of(i)[np.argsort(-np.array([res[tag][(i, int(j))] for j in head_of(i)]), kind="stable")], i))
    summary[tag] = {"C_recovered": rec_c, "C_total": len(C), "ctrl_kept": rec_k, "ctrl_total": len(ctrl)}
    print(f"  {tag:5s}  C-class hit@10 {rec_c:3d}/{len(C)}   control hit@10 {rec_k:3d}/{len(ctrl)}")

# combined estimate over the full set: assume control behaves like the 800 non-sampled hits
base_total = 910
for tag in ("long", "meta"):
    gain = summary[tag]["C_recovered"] - summary["base"]["C_recovered"]
    loss = summary["base"]["ctrl_kept"] - summary[tag]["ctrl_kept"]
    print(f"  {tag:5s} net change on sample: +{gain} recovered, -{loss} lost  => full-set estimate {base_total + gain*1.0 - loss*(len(hits)-len(ctrl))/max(len(ctrl),1):.0f}/1185")
json.dump(summary, open(BGE / "c_fix_context_meta.json", "w"), indent=1)
print("\nwrote", BGE / "c_fix_context_meta.json")
