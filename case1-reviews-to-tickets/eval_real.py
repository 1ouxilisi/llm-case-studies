# -*- coding: utf-8 -*-
"""真实评论测试集上的基座 vs LoRA 对比评测。
   用法：python eval_real.py base|lora [N]
"""
import json, os, sys, time, re, collections
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = r"C:\Users\ASUS\qlora-demo\models\Qwen2.5-1.5B-Instruct"
ADAPTER = os.path.join(HERE, "lora-out")
TEST = os.path.join(HERE, "test_real.jsonl")
FIELDS = ["product_line", "issue_type", "priority", "team", "sla_hours"]

mode = sys.argv[1] if len(sys.argv) > 1 else "base"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
BATCH = 4

tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, trust_remote_code=True,
                                             attn_implementation="sdpa").to("cuda")
if mode == "lora":
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER).to("cuda")
model.eval()

rows = [json.loads(l) for l in open(TEST, encoding="utf-8") if l.strip()][:N]

def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None

recs = []
t0 = time.time()
for s in range(0, len(rows), BATCH):
    batch = rows[s:s + BATCH]
    texts = [tok.apply_chat_template([{"role": "system", "content": r["instruction"]},
                                      {"role": "user", "content": r["input"]}],
                                     tokenize=False, add_generation_prompt=True) for r in batch]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
    dec = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    for r, raw in zip(batch, dec):
        gold = json.loads(r["output"])
        pred = parse(raw)
        recs.append({"input": r["input"], "gold": gold, "pred": pred, "raw": raw.strip()[:200],
                     "latency_s": round((time.time() - t0) / (len(recs) + 1), 2)})

def eq(a, b):
    return str(a).strip() == str(b).strip()

full = sum(1 for r in recs if r["pred"] and all(eq(r["pred"].get(f), r["gold"][f]) for f in FIELDS))
per = {f: sum(1 for r in recs if r["pred"] and eq(r["pred"].get(f), r["gold"][f])) for f in FIELDS}
valid = sum(1 for r in recs if isinstance(r["pred"], dict) and set(r["pred"]) >= set(FIELDS))
pri = collections.defaultdict(lambda: [0, 0])
for r in recs:
    g = r["gold"]["priority"]
    pri[g][1] += 1
    if r["pred"] and eq(r["pred"].get("priority"), g):
        pri[g][0] += 1

res = {"mode": mode, "n": len(recs),
       "full_match": full, "full_acc": round(full / len(recs), 4),
       "field_acc": {f: round(per[f] / len(recs), 4) for f in FIELDS},
       "valid_json_rate": round(valid / len(recs), 4),
       "priority_recall": {k: f"{v[0]}/{v[1]}" for k, v in sorted(pri.items())},
       "avg_latency_s": round(sum(r["latency_s"] for r in recs) / len(recs), 2),
       "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}
json.dump(res, open(os.path.join(HERE, f"{mode}_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
with open(os.path.join(HERE, f"{mode}_predictions.jsonl"), "w", encoding="utf-8") as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps(res, ensure_ascii=False, indent=2))
print("\n--- 错例 ---")
for r in recs:
    if not (r["pred"] and all(eq(r["pred"].get(f), r["gold"][f]) for f in FIELDS)):
        print(json.dumps({"input": r["input"][:70], "gold": r["gold"], "pred": r["pred"]}, ensure_ascii=False))
        if sum(1 for x in recs[:recs.index(r) + 1] if not (x["pred"] and all(eq(x["pred"].get(f), x["gold"][f]) for f in FIELDS))) >= 5:
            break
