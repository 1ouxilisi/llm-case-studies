# Two LLM systems, measured on public data

Working code, held-out evaluations, and the failure cases left in.

I build retrieval and extraction systems for internal documents. Both projects here start from
**real public data**, not synthetic text, and both report numbers a reviewer can re-run.

| | Case 1 — reviews → ticket fields | Case 2 — grounded QA with citations |
|---|---|---|
| Data | 1,600 real Chinese e-commerce reviews (`online_shopping_10_cats`) | CMRC2018 dev: real questions over real Wikipedia paragraphs |
| Method | QLoRA on Qwen2.5-1.5B + deterministic rule guard | BM25 + bge-small-zh hybrid retrieval, refusal gate, extractive answers |
| Headline | exact five-field match **0% → 60.3%** | refusal on unanswerable **88%**, citations **79.3%**, **0.39 s**/query |
| Hardware | one laptop, one GPU (9.7 GB peak on the v2 training run) | same laptop, no API calls |

---

## Case 1 — free-text complaints to structured ticket fields

`case1-reviews-to-tickets/`

The task: turn a messy review into five fixed fields (`product_line`, `issue_type`, `priority`, `team`,
`sla_hours`). A base model returns valid JSON in the wrong vocabulary — its own category names, its own
priority logic. Fine-tuning moves the internal policy into the weights.

**What is real and what is generated** — stated up front, because it matters:

- **Real:** every input sentence is a genuine user-written review; `product_line` is the dataset's own label.
- **Rule-generated:** the other four fields come from a deterministic policy table in
  `make_data_real.py` — keyword lists, P0 escalation on 12315 / 律师 / 假货 / 过敏, SLA 2/8/24 h.
  The table can be audited line by line. This is a *policy simulation*, not human annotation.

### Results (300 held-out tickets)

| Metric | Base | LoRA v1 | LoRA v2 + guard |
|---|---|---|---|
| All five fields match | 0.0% | 58.3% | **60.3%** |
| product_line | 20.7% | 85.3% | 85.0% |
| issue_type | 37.7% | 71.3% | 73.0% |
| priority | 42.7% | 79.3% | 82.0% |
| team | 18.7% | 70.3% | 73.3% |
| sla_hours | 11.7% | 79.3% | 82.0% |
| Valid JSON | 98.7% | 100% | 100% |
| P0 recall | 1/12 | **0/12** | **12/12** |

### The failure, and the fix

v1 never predicted the rare escalation class — 0 of 12. With 4% positives a 1.5B model learns the
majority. The stated fix was a deterministic guard rather than a bigger model; in the end both halves
were done: class oversampling during training (9/12) plus a keyword guard in front (12/12).

`results/results_v2.png` shows all three versions side by side. `results/lora_v2_guard_result.json` and
`results/lora_result.json` are the raw outputs — **the 58.3% run is kept on purpose**.

Run it:

```bash
python make_data_real.py     # builds train/test jsonl from the public CSV (deterministic)
python train_v2.py           # QLoRA, ~37 min on an 8 GB laptop GPU
python eval_v2.py            # writes results/lora_v2*.json
```

---

## Case 2 — grounded QA that refuses

`case2-grounded-qa/`

Enterprise QA fails in one specific way: it answers when it shouldn't. 593 paragraphs are indexed, 255
more are deliberately removed from the index, so 50 test questions have no answer anywhere in the corpus.

| Metric | Result |
|---|---|
| Retrieval recall@3 | 100.0% |
| Answer accuracy (gold span contained) | 78.0% |
| Citation points at the right document | 79.3% |
| Refusal on out-of-scope questions | 88.0% |
| False refusal (answerable, declined) | 1.3% |
| Latency per question | 0.39 s |

**Honest limits:** the 12% still answered are general-knowledge questions that share vocabulary with an
indexed paragraph — the gate sees a match and lets them through. Recall@3 of 100% is a property of this
benchmark (questions share wording with their source paragraph), not a claim about messier corpora.
The first evaluation run scored 2% on citations because the 1.5B model ignored the JSON instruction;
`results/results_v1.json` keeps that run, the fix was few-shot prompting plus deterministic citation
backfill.

The FAISS/embedding index (~54 MB) is **not** committed — rebuild it:

```bash
python cmrc_rag_v2.py build   # builds the index from CMRC2018 dev paragraphs
python cmrc_rag_v2.py eval    # runs the 200-question evaluation
```

---

## Rag service — the same pipeline, running

`rag-service/` is a small FastAPI app: document ingest, hybrid retrieval, refusal gate, answers with
citations, `/api/health`. Runs on CPU with a 0.5B model, so a pilot costs nothing to stand up.

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## Reproducing from scratch

- Python 3.10+, PyTorch, Transformers, PEFT, sentence-transformers, rank-bm25, fastapi
- Datasets are public and not vendored:
  - `online_shopping_10_cats` — Chinese e-commerce review corpus (`SophonPlus/ChineseNlpCorpus`)
  - CMRC2018 dev split — `hfl/cmrc2018`
- `case1/train_real.jsonl` and `test_real.jsonl` are included so the evaluation is reproducible even
  without re-downloading the CSV.

## What this is not

Not client work, not production traffic, no 95% claims. Two self-directed builds whose value is the
pipeline and the evaluation harness — both of which transfer to a real document set.

Contact: 1401360873@qq.com
