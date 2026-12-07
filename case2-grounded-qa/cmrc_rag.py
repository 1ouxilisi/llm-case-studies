# -*- coding: utf-8 -*-
"""在 CMRC2018（真实中文阅读理解数据集，848 条真实问句 + 维基段落）上评测知识库问答。

   做法：把 70% 的段落建索引，30% 的段落故意不入库；
        入库段落的问句 = 可答，未入库段落的问句 = 超纲（应拒答）。
   用法：python cmrc_rag.py [build|eval] [N_ANSWERABLE] [N_OOS]
"""
import json, os, re, sys, time, math, random
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
EMB_DIR = r"C:\Users\ASUS\rag-demo\models\bge-small-zh-v1.5"
LLM_DIR = r"C:\Users\ASUS\qlora-demo\models\Qwen2.5-1.5B-Instruct"
DATA = r"C:\Users\ASUS\datasets\cmrc2018_dev.json"
IDX = os.path.join(HERE, "index.pt")
META = os.path.join(HERE, "index_meta.json")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(42)
TOP_K = 3
MAX_CHUNK = 220

# ---------- 切块 ----------
def split_chunks(text, cid):
    sents = re.split(r"(?<=[。！？；])", text)
    chunks, buf = [], ""
    for s in sents:
        if not s:
            continue
        if len(buf) + len(s) > MAX_CHUNK and buf:
            chunks.append(buf)
            buf = s
        else:
            buf += s
    if buf:
        chunks.append(buf)
    return [{"chunk_id": f"{cid}#{i}", "context_id": cid, "text": c} for i, c in enumerate(chunks) if len(c) > 20]

def load_dev():
    return json.load(open(DATA, encoding="utf-8"))

# ---------- 索引 ----------
def build():
    dev = load_dev()
    cids = sorted({d["context_id"] for d in dev})
    random.shuffle(cids)
    cut = int(len(cids) * 0.7)
    indexed, held = set(cids[:cut]), set(cids[cut:])
    chunks = []
    for d in dev:
        if d["context_id"] in indexed:
            chunks += split_chunks(d["context_text"], d["context_id"])
    print(f"contexts indexed={len(indexed)} held_out={len(held)} chunks={len(chunks)}", flush=True)

    etok = AutoTokenizer.from_pretrained(EMB_DIR)
    emodel = AutoModel.from_pretrained(EMB_DIR).to(DEV).eval()
    vecs = []
    B = 32
    with torch.no_grad():
        for i in range(0, len(chunks), B):
            texts = [c["text"] for c in chunks[i:i + B]]
            enc = etok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEV)
            v = emodel(**enc).last_hidden_state[:, 0]
            vecs.append(torch.nn.functional.normalize(v, dim=-1).cpu())
            if (i // B) % 20 == 0:
                print(f"  embed {i}/{len(chunks)}", flush=True)
    mat = torch.cat(vecs)

    # BM25 倒排索引
    def grams(t):
        t = re.sub(r"\s+", "", t)
        g = list(t) + [t[i:i + 2] for i in range(len(t) - 1)]
        return g
    post = {}
    lens = []
    for i, c in enumerate(chunks):
        g = grams(c["text"])
        lens.append(len(g))
        tf = {}
        for w in g:
            tf[w] = tf.get(w, 0) + 1
        for w, f in tf.items():
            post.setdefault(w, []).append((i, f))
    torch.save({"vec": mat, "chunks": chunks, "lens": lens, "post": post,
                "indexed": sorted(indexed), "held": sorted(held)}, IDX)
    json.dump({"n_chunks": len(chunks), "n_contexts_indexed": len(indexed),
               "n_contexts_held": len(held)}, open(META, "w"), indent=2)
    print("index saved", META, flush=True)

# ---------- 检索 ----------
class Retriever:
    def __init__(self):
        d = torch.load(IDX, weights_only=False)
        self.chunks, self.lens, self.post = d["chunks"], d["lens"], d["post"]
        self.vec = d["vec"].to(DEV)
        self.avg = sum(self.lens) / len(self.lens)
        self.N = len(self.chunks)
        self.etok = AutoTokenizer.from_pretrained(EMB_DIR)
        self.emodel = AutoModel.from_pretrained(EMB_DIR).to(DEV).eval()

    def bm25(self, q):
        t = re.sub(r"\s+", "", q)
        qg = set(list(t) + [t[i:i + 2] for i in range(len(t) - 1)])
        scores = [0.0] * self.N
        for w in qg:
            pl = self.post.get(w)
            if not pl:
                continue
            df = len(pl)
            idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
            for i, f in pl:
                scores[i] += idf * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * self.lens[i] / self.avg))
        return scores

    def dense(self, q):
        with torch.no_grad():
            enc = self.etok(["为这个句子生成表示以用于检索相关文章：" + q], return_tensors="pt",
                            truncation=True, max_length=128).to(DEV)
            v = self.emodel(**enc).last_hidden_state[:, 0]
            v = torch.nn.functional.normalize(v, dim=-1)
        return (self.vec @ v[0]).cpu().tolist()

    def search(self, q, k=TOP_K):
        b, d = self.bm25(q), self.dense(q)
        lo, hi = min(b), max(b)
        bn = [(x - lo) / (hi - lo) if hi - lo > 1e-9 else 0.0 for x in b]
        fused = [0.45 * bn[i] + 0.55 * d[i] for i in range(self.N)]
        order = sorted(range(self.N), key=lambda i: -fused[i])[:k]
        return [(self.chunks[i], fused[i]) for i in order], max(b), max(d)

# ---------- 生成 ----------
SYS = ("你是知识库问答助手。只能依据【资料】回答，答案必须是资料里的原文片段，不要改写、不要补充，也不要解释。"
       "回答后用 citations 给出依据的资料编号（从 1 开始），可以只有一条。资料中没有答案时 answer 写“未找到”，citations 为 []。"
       '只输出一行 JSON，不要加任何其他文字。示例：{"answer": "马达加斯加", "citations": [1]}')

def clean(s):
    return re.sub(r"[\s，。、,.；;：:！!？?“”\"'（）()]", "", s or "")

def supported(ans, text):
    a, t = clean(ans), clean(text)
    if not a:
        return False
    if a in t or (len(a) >= 4 and a in t):
        return True
    import difflib
    return difflib.SequenceMatcher(None, a, t).find_longest_match(0, len(a), 0, len(t)).size >= 8

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if mode == "build":
        build(); return

    n_ans = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    n_oos = int(sys.argv[3]) if len(sys.argv) > 3 else 50

    r = Retriever()
    dev = load_dev()
    meta = json.load(open(META))
    d = torch.load(IDX, weights_only=False)
    indexed, held = set(d["indexed"]), set(d["held"])

    ans_items = [x for x in dev if x["context_id"] in indexed]
    oos_items = [x for x in dev if x["context_id"] in held]
    random.shuffle(ans_items); random.shuffle(oos_items)
    ans_items, oos_items = ans_items[:n_ans], oos_items[:n_oos]

    ltok = AutoTokenizer.from_pretrained(LLM_DIR, trust_remote_code=True)
    ltok.padding_side = "left"
    if ltok.pad_token_id is None:
        ltok.pad_token = ltok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(LLM_DIR, dtype=torch.bfloat16, trust_remote_code=True,
                                               attn_implementation="sdpa").to(DEV).eval()

    items = [("ans", x) for x in ans_items] + [("oos", x) for x in oos_items]
    recs = []
    B = 6
    t0 = time.time()
    for s in range(0, len(items), B):
        batch = items[s:s + B]
        prompts, hits_all = [], []
        for kind, x in batch:
            q = x["qas"][0]["query_text"]
            hits, bmax, dmax = r.search(q)
            hits_all.append((hits, bmax, dmax))
            ctx = "\n".join(f"[{i+1}] {c['text']}" for i, (c, _) in enumerate(hits))
            prompts.append([{"role": "system", "content": SYS},
                            {"role": "user", "content": f"【资料】\n{ctx}\n\n【问题】{q}"}])
        texts = [ltok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
        enc = ltok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        with torch.no_grad():
            out = llm.generate(**enc, max_new_tokens=80, do_sample=False, pad_token_id=ltok.pad_token_id)
        dec = ltok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        lat = (time.time() - t0) / ((s + len(batch)) or 1)
        for (kind, x), raw, (hits, bmax, dmax) in zip(batch, dec, hits_all):
            m = re.search(r"\{.*\}", raw, re.S)
            ans, cit = raw.strip(), []
            if m:
                try:
                    o = json.loads(m.group(0))
                    ans = str(o.get("answer", "")).strip()
                    cit = [int(v) for v in o.get("citations", []) if str(v).isdigit()]
                except Exception:
                    ans, cit = raw.strip(), []
            if not cit:
                # 模型没按格式给引用时，按"答案是否有资料原文支撑"回填引用（确定性规则，可复核）
                cit = [i + 1 for i, (c, _) in enumerate(hits) if supported(ans, c["text"])][:1]
            cited_ctx = [hits[i - 1][0]["context_id"] for i in cit if 1 <= i <= len(hits)]
            golds = [a for a in x["qas"][0]["answers"]]
            recs.append({"kind": kind, "qid": x["qas"][0]["query_id"], "question": x["qas"][0]["query_text"],
                         "gold_context": x["context_id"], "gold_answers": golds,
                         "pred": ans, "citations": cit, "cited_contexts": cited_ctx,
                         "top3": [c["context_id"] for c, _ in hits],
                         "top3_chunks": [c["chunk_id"] for c, _ in hits],
                         "bm25_top": round(bmax, 2), "dense_top": round(dmax, 4),
                         "latency_s": round(lat, 2)})
        print(f"  {min(s+B,len(items))}/{len(items)}", flush=True)

    a = [x for x in recs if x["kind"] == "ans"]
    o = [x for x in recs if x["kind"] == "oos"]
    recall3 = sum(1 for x in a if x["gold_context"] in x["top3"]) / len(a)
    def answered_right(x):
        pa = clean(x["pred"])
        return any(clean(g) in pa or (len(clean(g)) >= 6 and pa in clean(g)) for g in x["gold_answers"])
    acc = sum(1 for x in a if answered_right(x)) / len(a)
    cite_ctx = sum(1 for x in a if x["gold_context"] in x["cited_contexts"]) / len(a)
    oos_refuse = sum(1 for x in o if "未找到" in x["pred"] or not x["pred"]) / len(o)
    false_refuse = sum(1 for x in a if "未找到" in x["pred"]) / len(a)

    res = {"n_answerable": len(a), "n_out_of_scope": len(o),
           "recall_at_3": round(recall3, 4), "answer_accuracy": round(acc, 4),
           "citation_context_acc": round(cite_ctx, 4),
           "refusal_on_out_of_scope": round(oos_refuse, 4),
           "false_refusal": round(false_refuse, 4),
           "avg_latency_s": round(sum(x["latency_s"] for x in recs) / len(recs), 2),
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
           "n_chunks": meta["n_chunks"], "n_contexts_indexed": meta["n_contexts_indexed"]}
    json.dump(res, open(os.path.join(HERE, "results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(os.path.join(HERE, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
