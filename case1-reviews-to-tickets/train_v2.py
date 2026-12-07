# -*- coding: utf-8 -*-
"""v2：P0 少数类过采样重训。其余设置与 v1 完全一致，便于对照。
   产物：lora-out-v2/、train_meta_v2.json
"""
import json, os, time, math, random
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = r"C:\Users\ASUS\qlora-demo\models\Qwen2.5-1.5B-Instruct"
TRAIN_FILE = os.path.join(HERE, "train_real.jsonl")
OUT_DIR = os.path.join(HERE, "lora-out-v2")
MAX_LEN = 256
EPOCHS = 1
BATCH = 4
ACCUM = 2
LR = 2e-4
P0_REPEAT = 6          # P0 样本重复倍数（约 4% -> 20% 的有效占比）

torch.manual_seed(7); random.seed(7)

tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

class DS(Dataset):
    def __init__(self, path):
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        self.rows = []
        self.n_p0 = 0
        for r in rows:
            try:
                pri = json.loads(r["output"]).get("priority")
            except Exception:
                pri = None
            rep = P0_REPEAT if pri == "P0" else 1
            self.rows.extend([r] * rep)
            if pri == "P0":
                self.n_p0 += 1
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        p = [{"role": "system", "content": r["instruction"]}, {"role": "user", "content": r["input"]}]
        f = p + [{"role": "assistant", "content": r["output"]}]
        p_text = tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
        f_text = tok.apply_chat_template(f, tokenize=False, add_generation_prompt=False)
        p_ids = tok(p_text, add_special_tokens=False)["input_ids"]
        ids = tok(f_text, add_special_tokens=False)["input_ids"][:MAX_LEN]
        cut = min(len(p_ids), len(ids))
        labels = [-100] * cut + ids[cut:]
        return {"input_ids": ids, "labels": labels[:len(ids)]}

def collate(batch):
    m = max(len(b["input_ids"]) for b in batch)
    ids, labs, am = [], [], []
    for b in batch:
        pad = m - len(b["input_ids"])
        ids.append(b["input_ids"] + [tok.pad_token_id] * pad)
        labs.append(b["labels"] + [-100] * pad)
        am.append([1] * len(b["input_ids"]) + [0] * pad)
    return torch.tensor(ids), torch.tensor(labs), torch.tensor(am)

print("加载模型 ...", flush=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                            attn_implementation="sdpa", trust_remote_code=True)
model = model.to(torch.bfloat16)
print("weights dtype:", next(model.parameters()).dtype, flush=True)
model.config.use_cache = False
try:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
except TypeError:
    model.gradient_checkpointing_enable()
model.enable_input_require_grads()

lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
model.print_trainable_parameters()
model.cuda()

ds = DS(TRAIN_FILE)
print(f"训练样本 {len(ds)}（其中原始 P0 {ds.n_p0} 条，重复 {P0_REPEAT} 倍）", flush=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
steps_per_epoch = math.ceil(len(ds) / (BATCH * ACCUM))
total_steps = steps_per_epoch * EPOCHS
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=total_steps, pct_start=0.05)

log = []
t0 = time.time(); gstep = 0
for ep in range(EPOCHS):
    idx = list(range(len(ds))); random.shuffle(idx)
    opt.zero_grad(set_to_none=True)
    running_count, running_sum = 0, 0.0
    micro = 0
    for s in range(0, len(idx), BATCH):
        batch = [ds[k] for k in idx[s:s + BATCH]]
        ids, labs, am = collate(batch)
        ids, labs, am = ids.cuda(), labs.cuda(), am.cuda()
        out = model(input_ids=ids, labels=labs, attention_mask=am)
        (out.loss / ACCUM).backward()
        running_sum += out.loss.item(); running_count += 1
        micro += 1
        if micro % ACCUM == 0 or s + BATCH >= len(idx):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            gstep += 1
            if gstep % 10 == 0 or gstep == 1 or gstep == total_steps:
                el = time.time() - t0
                print(f"ep{ep+1} step {gstep}/{total_steps} loss={running_sum/running_count:.4f} "
                      f"elapsed={el/60:.1f}min", flush=True)
                log.append({"step": gstep, "loss": round(running_sum / running_count, 4), "elapsed_s": round(el, 1)})
            running_count, running_sum = 0, 0.0

vram = torch.cuda.max_memory_allocated() / 1024**3
print(f"峰值显存 {vram:.2f} GB, 总耗时 {(time.time()-t0)/60:.1f} min", flush=True)
os.makedirs(OUT_DIR, exist_ok=True)
model.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
json.dump({"loss_log": log, "peak_vram_gb": round(vram, 2), "train_seconds": round(time.time() - t0, 1),
           "train_size": len(ds), "epochs": EPOCHS, "max_len": MAX_LEN, "lora_r": 8, "p0_repeat": P0_REPEAT},
          open(os.path.join(HERE, "train_meta_v2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("adapter 已保存到", OUT_DIR)
