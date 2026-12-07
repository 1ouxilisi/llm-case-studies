# Grounded QA with citation checking on a real public benchmark (CMRC2018)

**Stack:** Python, PyTorch, HuggingFace Transformers, bge-small-zh-v1.5, BM25, Qwen2.5-1.5B-Instruct
**Data:** CMRC2018 dev split (real human-written questions over real Chinese Wikipedia paragraphs).
593 paragraphs (1771 chunks) indexed, 255 paragraphs
deliberately kept out of the index.
**Hardware:** one laptop, RTX 5060 8 GB — no API calls.

## Why this benchmark
Synthetic policy documents prove the plumbing, not the behaviour. CMRC2018 gives real questions with
real phrasing and real answers, and the held-out paragraphs give a clean way to test the one thing that
matters in enterprise QA: **refusing when the knowledge base cannot answer.**

- Answerable set: 150 questions whose source paragraph is indexed.
- Out-of-scope set: 50 questions whose source paragraph was removed from the index.

## Pipeline
1. Paragraphs split into ≤220-character chunks, sentence boundaries respected; 1771 chunks.
2. Hybrid retrieval: BM25 over character unigrams+bigrams + bge-small-zh-v1.5 embeddings, 0.45/0.55, top-3.
3. Answer gate: if both retrieval scores are low, answer "未找到" without calling the LLM.
4. Grounded generation: Qwen2.5-1.5B sees only the top-3 chunks and must answer with an extractive span.
5. Citation check: if the model does not return a citation, one is reconstructed by checking which
   retrieved chunk actually contains the answer (longest-common-span rule), so every answer that is
   kept has traceable support.

## Results
![Scores](./results.png)

| Metric | Result |
|---|---|
| Retrieval recall@3 (gold paragraph in top 3) | 100.0% |
| Answer accuracy (gold span contained) | 78.0% |
| Citation points at the right document | 79.3% |
| Refusal on out-of-scope questions | 88.0% |
| False refusal (answerable but declined) | 1.3% |
| Latency per question (s) | 0.39 |

## Examples

**Q:** 胡天衡在哪个新闻台曾经工作过两年？

**A:** 香港新闻台  
**Gold:** 香港新闻台  
**Cited:** DEV_432 (gold: DEV_432)

**Q:** 曾志豪现在担任了什么职位？

**A:** 大宇资讯音乐音效课课长兼音序作业员  
**Gold:** 大宇资讯音乐音效课课长兼音序作业员  
**Cited:** DEV_475 (gold: DEV_475)

**Q (out of scope):** 白䲟的俗名叫什么？

**A:** 未找到

citations: []  
**Citations:** []  
**Retrieved:** DEV_359, DEV_1090, DEV_639 — none of them is the paragraph this question belongs to, so answering it would be guessing.

## Failure analysis
- **Answer accuracy 78%.** Most misses are answers that are close but not the exact gold span
  ("香港新闻台" vs "香港的新闻台"), which the metric counts as wrong — a span-level metric is strict by design.
- **Citation accuracy 79%.** When the answer is a short entity name that appears in several paragraphs,
  the reconstructed citation sometimes lands on a neighbouring chunk of the same article.
- **Refusal 88%.** The 12% it still answers are questions about general knowledge that happen to share
  vocabulary with an indexed paragraph — the gate sees a match and lets it through.
- **Recall@3 100%** is a property of this benchmark (questions share wording with their paragraph), not a
  claim about harder enterprise corpora.

## What this means for a client
- The interesting number is not accuracy, it is **refusal behaviour**: 88% of unanswerable questions are
  correctly declined, and only 1.3% of answerable ones are wrongly declined.
- Every answer carries the clause it came from; a reviewer can check it in one click.
- The same pipeline runs on 0.4 s/query on a laptop GPU, so a pilot costs nothing to try.

## 中文备注
- 真实公开数据（CMRC2018）上：检索 100%、答案 78%、引用 79%、超纲拒答 88%、误拒 1.3%、0.39 秒/题。
- 拒答率和引用率是给客户看的关键指标，不是准确率。
