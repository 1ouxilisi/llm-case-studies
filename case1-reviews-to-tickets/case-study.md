# Real customer reviews → internal ticket JSON (Qwen2.5-1.5B + LoRA)

**Stack:** Python, PyTorch, HuggingFace Transformers, PEFT/LoRA
**Data:** 1,600 real Chinese e-commerce reviews (public dataset `online_shopping_10_cats`, 10 categories,
human-labelled sentiment); 1,300 train / 300 held-out. Only negative reviews were kept, so the text
looks like real complaints rather than praise.
**Hardware:** one laptop, RTX 5060 8 GB · **Training:** 1 epoch, 24 min

## Problem
A support desk receives short, messy user complaints ("外壳边缘有损坏", "中果挺小的…为什么这么酸")
and must file each into a fixed internal record: `product_line`, `issue_type`, `priority`, `team`,
`sla_hours`. The mapping from wording to those five fields is an internal policy, so a base model gets
the JSON shape right but fills it with its own vocabulary ("电子产品", "笔记本电脑") and its own
priority logic.

## What is real and what is rule-generated
Being explicit matters for a portfolio piece:

- **Real:** every input sentence is a genuine user-written review; `product_line` is the dataset's own
  category label.
- **Rule-generated:** `issue_type`, `priority`, `team`, `sla_hours` are produced by a deterministic
  policy table (keyword lists for quality/logistics/service issues, P0 escalation on 投诉/12315/律师/
  假货/过敏, P1 when the ticket implies an actionable defect or refund, SLA 2/8/24 h). The same table
  is in `make_data_real.py` and can be audited line by line.

## Results
![Field accuracy](./results.png)

| Metric | Base Qwen2.5-1.5B | + LoRA |
|---|---|---|
| All five fields match | 0.0% | **58.3%** |
| Valid JSON | 98.7% | 100.0% |
| product_line | 20.7% | 85.3% |
| issue_type | 37.7% | 71.3% |
| priority | 42.7% | 79.3% |
| team | 18.7% | 70.3% |
| sla_hours | 11.7% | 79.3% |
| Latency / ticket (s) | 0.78 | 1.15 |

Per-priority recall of the fine-tuned model: **P0 0/12, P1 48/85, P2 190/203.**

## Failure analysis (honest)
- **P0 is never predicted.** 12 P0 tickets in the test set (4%) and the model misses all of them:
  with ~5 P0 examples per 100 tickets, a 1.5B model simply learns the majority priorities.
  Fixes: class-weighted loss, more P0 examples, or a deterministic keyword guard in front of the model.
- **`issue_type` is the weakest field (71.3%).** Reviews often mix a quality complaint with a service
  complaint ("东西坏了，客服还不理人"), and the policy picks one by a fixed priority order. The model
  has to learn that ordering from examples — it gets the ordering right most of the time, not always.
- **`product_line` looks easy (85.3%) but is partly keyword luck.** "手机/屏幕/笔记本" leak the category;
  reviews about accessories are the ones that fail.

## What this means for a client
- On real, noisy text the same recipe gives **0% → 58.3% exact five-field match**, and 70–85% per field.
  That is the honest number a production pilot would start from — not a 95% synthetic score.
- Every remaining error is inspectable: you can point at the ticket, the gold record and the prediction.
- The pipeline (data prep → LoRA → field-level evaluation) is the deliverable; the model is replaceable.

## 中文备注
- 真数据下全字段匹配 58.3%，不是 95%；P0 一条没中，这是 1.5B + 极少样本的真实表现。
- 卖点应放在"可审计的规则 + 可复现的评测"，而不是"准确率多高"。
