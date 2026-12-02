#!/usr/bin/env python3
"""文本召回 pipeline（v1，固定版）— TextRecallPipeline

固定流水线，无超参可调：

    BM25  ⊕  BGE-M3(1024d)                一阶段召回，全库精确打分
        → RRF(k=60) 融合排名              rank 倒数相加，无权重、无训练
        → 元数据硬过滤 (ticker,year,doc)   5,230 → 平均 173 候选
        → 池内 top-50                      depth = 50
        → Qwen3-Reranker-0.6B              cross-encoder 式一次前向，读 P(yes)
           (段落前置 provenance 头 + 金融指令)
        → 直接按重排分数排序（不做 CE+RRF 融合）

用法（读取已缓存的分数矩阵，秒级）：
    python text_recall_pipeline.py --data ../FinRank.jsonl --out ../runs/bge_m3
"""
import os, json, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
from pathlib import Path
from run_baselines import load_records, build_corpus, per_record_metrics, aggregate

NAME = "文本召回 pipeline v1"
RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"
EMBED_MODEL = "BAAI/bge-m3"
RRF_K = 60
DEPTH = 50
INSTRUCT = "Given a financial question, retrieve passages from SEC filings that answer it"


class TextRecallPipeline:
    """Fixed pipeline: RRF(BM25 + bge-m3) -> metadata filter -> top-50 -> Qwen3 rerank."""

    def __init__(self, data="../FinRank.jsonl", run_dir="../runs/bge_m3"):
        self.run_dir = Path(run_dir)
        self.recs = load_records(data)
        self.texts, self.meta, self.index = build_corpus(self.recs)
        self.N, self.M = len(self.recs), len(self.texts)
        meta_arr = np.array(self.meta)
        self.golds = [{self.index[p["text"]] for p in r["passages"] if str(p["text"]).strip()}
                      for r in self.recs]

        S_bm = np.load("../repro_sparse/score_cache.npz")["s_bm25"].astype(np.float32)
        S_bge = np.load(self.run_dir / "scores_bge_m3_1024.npy").astype(np.float32)
        self.rrf = np.zeros((self.N, self.M), dtype=np.float32)
        w = (1.0 / (RRF_K + np.arange(1, self.M + 1))).astype(np.float32)
        for S in (S_bm, S_bge):
            self.rrf[np.arange(self.N)[:, None], np.argsort(-S, axis=1)] += w

        self.allowed = []
        for r in self.recs:
            key = (str(r.get("ticker", "")), str(r.get("year", "")), str(r.get("doc_type", "")))
            self.allowed.append(np.flatnonzero(
                (meta_arr[:, 0] == key[0]) & (meta_arr[:, 1] == key[1]) & (meta_arr[:, 2] == key[2])))
        self.pool = [self.allowed[i][np.argsort(-self.rrf[i, self.allowed[i]])] for i in range(self.N)]
        self.header = [f"[{t} | {y} | {d}] " for t, y, d in self.meta]

        z = np.load(self.run_dir / "qwen3_header_depth50_scores.npz")
        self.rerank_scores = {(int(i), int(j)): float(v) for (i, j), v in zip(z["keys"], z["vals"])}

    def rerank_input(self, qid, pid):
        """exact text fed to the reranker — for reproduction against the API"""
        return self.recs[qid]["question"], self.header[pid] + self.texts[pid]

    def retrieve(self, qid, k=10):
        head = self.pool[qid][:DEPTH]
        s = np.array([self.rerank_scores[(qid, int(j))] for j in head], dtype=np.float32)
        order = head[np.argsort(-s, kind="stable")]          # pure reranker order, no fusion
        return np.concatenate([order, self.pool[qid][DEPTH:]])[:k]

    def evaluate(self):
        rks = [self.retrieve(i, k=self.M) for i in range(self.N)]
        rows = [per_record_metrics(rks[i], self.golds[i]) for i in range(self.N)]
        res = {k: aggregate(rows, k) for k in rows[0]}

        def ndcg(i, k):
            hits = np.flatnonzero(np.isin(rks[i][:k], list(self.golds[i])))
            idcg = sum(1 / np.log2(p + 2) for p in range(min(len(self.golds[i]), k)))
            return (sum(1 / np.log2(p + 2) for p in hits) / idcg) if idcg else 0.0

        out = {}
        for k in (1, 5, 10, 20, 50):
            out[f"recall@{k}"] = 100 * float(np.mean(
                [np.isin(rks[i][:k], list(self.golds[i])).sum() / len(self.golds[i]) for i in range(self.N)]))
            out[f"hit@{k}"] = 100 * float(np.mean(
                [1.0 if set(rks[i][:k]) & self.golds[i] else 0.0 for i in range(self.N)]))
            out[f"ndcg@{k}"] = 100 * float(np.mean([ndcg(i, k) for i in range(self.N)]))
        out["mrr"] = res["mrr"]
        return out, rks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../FinRank.jsonl")
    ap.add_argument("--out", default="../runs/bge_m3")
    a = ap.parse_args()
    p = TextRecallPipeline(a.data, a.out)
    print(f"{NAME}: {p.N} queries, corpus {p.M}, pool mean {np.mean([len(x) for x in p.allowed]):.1f}, "
          f"depth {DEPTH}, reranker {RERANK_MODEL}")
    res, _ = p.evaluate()
    print(f"\n{'K':>3s} {'R@K':>7s} {'Hit@K':>7s} {'nDCG@K':>7s}")
    for k in (1, 5, 10, 20, 50):
        print(f"{k:3d} {res[f'recall@{k}']:7.2f} {res[f'hit@{k}']:7.2f} {res[f'ndcg@{k}']:7.2f}")
    print(f"MRR {res['mrr']:.2f}")
    meta = {"name": NAME, "embed": EMBED_MODEL, "reranker": RERANK_MODEL, "rrf_k": RRF_K,
            "depth": DEPTH, "instruction": INSTRUCT, "fusion": None,
            "n_records": p.N, "corpus_size": p.M,
            "mean_pool": float(np.mean([len(x) for x in p.allowed])), "metrics": res}
    json.dump(meta, open(Path(a.out) / "text_recall_pipeline.json", "w"), indent=1, ensure_ascii=False)
    print("\nwrote", Path(a.out) / "text_recall_pipeline.json")


if __name__ == "__main__":
    main()
