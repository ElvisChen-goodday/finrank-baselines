# finrank-baselines

对公开基准 **FinRank**（SEC 10-K 财务文档检索，1,185 条查询 / 5,230 个 passage）的**独立复现 + 增强实验**：
从稀疏/稠密基线复现，到混合检索、元数据过滤、provenance 分层与重排器替换的全部脚本、结果与结论。

> Independent reproduction and extension of the public **FinRank** retrieval benchmark, with the full measurement
> trail: sparse/dense baselines → hybrid RRF → metadata filtering → provenance-headed reranking.

---

## 1. 结论先行（Recall@10，数字级）

| 方案 | Recall@10 | Recall@50 | Hit@50 | 说明 |
|---|---|---|---|---|
| TF-IDF（论文 32.82） | **33.01** | — | — | 复现误差 ±0.2pp |
| BM25（论文 32.10） | **32.03** | — | — | 同上 |
| BGE-M3 @1024（稠密） | **38.32** | — | — | 零训练 |
| + bge-reranker-v2-m3 | **40.79** | — | — | +2.47pp |
| Hybrid RRF（BM25 + BGE-M3） | **37.91** | — | — | 融合本身不涨 |
| **+ 元数据过滤（ticker/year/doc_type）** | **60.94** | **86.03** | **94.26** | **最大杠杆 +20pp** |
| + provenance 头 + α=0.5 融合 | **64.49** | — | — | Hit@10 79.75 |

**读法**：在这个库上，**元数据过滤的收益（+20pp）远大于换模型（+2.5pp）**；而 Hit@50 已到 94.26%，
说明"信息基本都在召回池里，问题在于能不能排进前十"——这正是后续做 provenance 头与重排的理由。

## 2. 记录级（in-record）重排指标

论文真正关心的不是全局召回，而是"给定一条记录内的 passage 池，能否把金标排到前面"：

| 指标 | 无重排 | + bge-reranker-v2-m3 |
|---|---|---|
| MRR | 82.96 | **86.87** |
| hard-negative 准确率 | 80.30 | **83.69** |

## 3. 目录

```
baselines/            全部实验脚本（复现基线 → 增强实验）
  run_baselines.py        TF-IDF / BM25 / dense 基线
  run_bge_m3.py           BGE-M3 编码与评测
  run_extra_retrievers.py 额外检索器对照
  analyze_bge_extras.py   Hybrid RRF / 元数据过滤 / provenance 分层
  run_filtered_rerank.py  过滤 + 重排
  run_header_depth.py     provenance 头 + 深度实验
  run_qwen3_rerank.py     换成 Qwen3-Reranker-0.6B
  fusion_sweep.py         α 扫描
  error_analysis.py / diag_ticker_effect.py   误差归因
  results/                所有实验的原始 JSON 结果
report/                 汇报材料（HTML）
```

## 4. 复现步骤

```bash
# 1) 取数据（不随仓库分发）
curl -L -o FinRank.jsonl https://raw.githubusercontent.com/datanxt/FinRank/main/FinRank.jsonl
curl -L -o splits.json   https://raw.githubusercontent.com/datanxt/FinRank/main/splits.json
# 国内网络可用代理：curl -x http://127.0.0.1:18081 ...

# 2) 环境
pip install -r baselines/requirements.txt

# 3) 基线
python baselines/run_baselines.py --data FinRank.jsonl

# 4) 编码 + 重排 + 过滤增强
python baselines/run_bge_m3.py --data FinRank.jsonl
python baselines/analyze_bge_extras.py --data FinRank.jsonl
python baselines/run_filtered_rerank.py --data FinRank.jsonl
```

数据校验：`python baselines/validate_release.py` 应输出 `validated 1185 records: 0 violation(s)`。

## 5. 工程结论

1. **不需要向量库**：5,230 × 1024 的暴力矩阵乘 17ms、argsort 83ms，ANN 在这个规模是负收益。
2. **融合不涨、过滤涨**：BM25 与 dense 的 RRF 融合只有 37.91（低于 dense 单路 38.32），
   但加上 ticker/year/doc_type 过滤直接跳到 60.94 —— 结构化先验 > 模型容量。
3. **重排是"最后一公里"**：Hit@50 94.26% 而 Recall@10 只有 60.94%，说明失败几乎全部发生在排序阶段。
4. **in-record 指标才是业务口径**：全局召回高不代表能把金标排进前十（MRR 82.96 → 86.87 才是重排的真实收益）。

## 6. 许可

代码 MIT。数据与论文版权归原仓库/原作者所有（`datanxt/FinRank`），本仓库不重新分发数据文件。
