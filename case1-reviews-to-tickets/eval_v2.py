# -*- coding: utf-8 -*-
"""案例一 v2 评测：P0 过采样后的 adapter，以及“模型 + P0 关键词兜底”两种口径。
   用法：python eval_v2.py
"""
import json, os, time, re, collections
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = r"C:\Users\ASUS\qlora-demo\models\Qwen2.5-1.5B-Instruct"
ADAPTER = os.path.join(HERE, "lora-out-v2")
TEST = os.path.join(HERE, "test_real.jsonl")
FIELDS = ["product_line", "issue_type", "priority", "team", "sla_hours"]
P0 = ["12315", "315", "律师", "起诉", "法院", "曝光", "欺诈", "假货", "过敏", "受伤", "举报", "消协"]
BATCH = 8

tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, trust_remote_code=True,
                                             attn_implementation="sdpa").to("cuda")
model = PeftModel.from_pretrained(model, ADAPTER).to("cuda").eval()

rows = [json.loads(l) for l in open(TEST, encoding="utf-8") if l.strip()]

def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None

def eq(a, b):
    return str(a).strip() == str(b).strip()

def guard(pred, text):
    """P0 关键词兜底：命中即改派 P0 / 2 小时 / 客诉组（服务类仍归售后组）。"""
    p = dict(pred)
    if any(k in text for k in P0):
        p["priority"] = "P0"
        p["sla_hours"] = 2
        p["team"] = "售后组" if p.get("issue_type") == "服务问题" else "客诉组"
    return p

recs = []
t0 = time.time()
for s in range(0, len(rows), BATCH):
    batch = rows[s:s + BATCH]
    texts = [tok.apply_chat_template([{"role": "system", "content": r["instruction"]},
                                      {"role": "user", "content": r["input"]}],
                                     tokenize=False, add_generation_prompt=True) for r in batch]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
    dec = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    for r, raw in zip(batch, dec):
        gold = json.loads(r["output"])
        pred = parse(raw)
        recs.append({"input": r["input"], "gold": gold, "pred": pred, "raw": raw.strip()[:200],
                     "latency_s": round((time.time() - t0) / (len(recs) + 1), 2)})
    print(f"  {len(recs)}/{len(rows)} {time.time()-t0:.0f}s", flush=True)

def metrics(getpred, tag):
    full = sum(1 for r in recs if getpred(r) and all(eq(getpred(r).get(f), r["gold"][f]) for f in FIELDS))
    per = {f: round(sum(1 for r in recs if getpred(r) and eq(getpred(r).get(f), r["gold"][f])) / len(recs), 4) for f in FIELDS}
    pri = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        g = r["gold"]["priority"]
        pri[g][1] += 1
        if getpred(r) and eq(getpred(r).get("priority"), g):
            pri[g][0] += 1
    res = {"tag": tag, "n": len(recs), "full_match": full, "full_acc": round(full / len(recs), 4),
           "field_acc": per, "valid_json_rate": round(sum(1 for r in recs if isinstance(getpred(r), dict) and set(getpred(r)) >= set(FIELDS)) / len(recs), 4),
           "priority_recall": {k: f"{v[0]}/{v[1]}" for k, v in sorted(pri.items())},
           "avg_latency_s": round(sum(r["latency_s"] for r in recs) / len(recs), 2),
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}
    return res

res_model = metrics(lambda r: r["pred"], "lora_v2")
res_guard = metrics(lambda r: guard(r["pred"], r["input"]) if r["pred"] else r["pred"], "lora_v2+guard")

json.dump(res_model, open(os.path.join(HERE, "lora_v2_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
json.dump(res_guard, open(os.path.join(HERE, "lora_v2_guard_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
with open(os.path.join(HERE, "lora_v2_predictions.jsonl"), "w", encoding="utf-8") as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
for res in (res_model, res_guard):
    print(json.dumps(res, ensure_ascii=False, indent=2))

