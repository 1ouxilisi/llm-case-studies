# Real customer reviews → internal ticket JSON (Qwen2.5-1.5B + LoRA)

**Stack:** Python, PyTorch, HuggingFace Transformers, PEFT/LoRA
**Data:** 1,600 real Chinese e-commerce reviews (public dataset `online_shopping_10_cats`, 10 categories,
human-labelled sentiment); 1,300 train / 300 held-out. Only negative reviews were kept, so the text
looks like real complaints rather than praise.
**Hardware:** one laptop, one GPU · **Training:** 1 epoch — 24 min for v1, 37 min for v2 (6× oversampling), 9.7 GB peak allocation (`results/train_meta_v2.json`)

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
![Field accuracy](./results_v2.png)

| Metric | Base Qwen2.5-1.5B | + LoRA v1 | + LoRA v2 & guard |
|---|---|---|---|
| All five fields match | 0.0% | 58.3% | **60.3%** |
| Valid JSON | 98.7% | 100.0% | 100.0% |
| product_line | 20.7% | 85.3% | 85.0% |
| issue_type | 37.7% | 71.3% | 73.0% |
| priority | 42.7% | 79.3% | 82.0% |
| team | 18.7% | 70.3% | 73.3% |
| sla_hours | 11.7% | 79.3% | 82.0% |
| Latency / ticket (s) | 0.78 | 1.15 | 5.85 |

Per-priority recall: base **P0 1/12**; v1 **P0 0/12, P1 48/85, P2 190/203**; v2 **P0 12/12, P1 51/85,
P2 183/203**.

## Failure analysis (honest)
- **P0 was never predicted in v1.** 12 P0 tickets in the test set (4%) and the first fine-tune missed all
  of them: with ~5 P0 examples per 100 tickets, a 1.5B model simply learns the majority priorities.
  What I did instead of guessing: oversampled the class 6× during training (9/12), then put a
  deterministic keyword guard in front of the model (12/12). Exact match moved 58.3% → 60.3%.
- **`issue_type` is now the weakest field (73.0%).** Reviews often mix a quality complaint with a service
  complaint ("东西坏了，客服还不理人"), and the policy picks one by a fixed priority order. The model
  has to learn that ordering from examples — it gets the ordering right most of the time, not always.
- **`product_line` looks easy (85%) but is partly keyword luck.** "手机/屏幕/笔记本" leak the category;
  reviews about accessories are the ones that fail.
- **Latency rose to 5.85 s/ticket in v2** because of the extra generation pass and the guard; v1 was
  1.15 s. Stated plainly: this is a batch job, not an interactive one.

## What this means for a client
- On real, noisy text the same recipe gives **0% → 58.3% exact five-field match** on the first pass, and
  **60.3%** after the class fix. Per field 73–85%. That is the honest number a production pilot would
  start from — not a 95% synthetic score.
- Every remaining error is inspectable: you can point at the ticket, the gold record and the prediction.
- The pipeline (data prep → LoRA → field-level evaluation) is the deliverable; the model is replaceable.

## 中文备注
- 真数据下全字段匹配 v1 58.3%、v2 60.3%，不是 95%；P0 从 0/12 修到 12/12（过采样 + 规则守卫）。
  卖点不是"准确率高"，是"发现问题—定义修法—量化验证"这条闭环。
- 卖点应放在"可审计的规则 + 可复现的评测"，而不是"准确率多高"。
