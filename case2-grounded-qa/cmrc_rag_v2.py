# -*- coding: utf-8 -*-
"""案例二 v2：更大评测集（500 题）+ bge-reranker-base 交叉编码器重排 + 重排分数门控。

  build  建索引：CMRC2018 训练集全部段落 + dev 70% 段落入库，dev 30% 段落作超纲来源
  tune   在 100 题调参集上选拒答阈值
  eval   在 500 题（380 可答 + 120 超纲）上评测

用法：python cmrc_rag_v2.py build|tune|eval
"""
import json, os, re, sys, time, math, random
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification

HERE = os.path.dirname(os.path.abspath(__file__))
EMB_DIR = r"C:\Users\ASUS\rag-demo\models\bge-small-zh-v1.5"
RERANK_DIR = r"C:\Users\ASUS\rag-demo\models\bge-reranker-base"
LLM_DIR = r"C:\Users\ASUS\qlora-demo\models\Qwen2.5-1.5B-Instruct"
DEV_FILE = r"C:\Users\ASUS\datasets\cmrc2018_dev.json"
TRAIN_FILE = r"C:\Users\ASUS\datasets\cmrc2018_train.json"

IDX = os.path.join(HERE, "index_v2.pt")
META = os.path.join(HERE, "index_meta_v2.json")
SEL = os.path.join(HERE, "eval_set_v2.json")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(42)
TOP_K = 3
CAND = 10          # 重排候选数
MAX_CHUNK = 220
N_ANS, N_OOS = 380, 120
N_TUNE_ANS, N_TUNE_OOS = 60, 40


def split_chunks(text, cid):
    sents = re.split(r"(?<=[。！？；])", text)
    chunks, buf = [], ""
    for s in sents:
        if not s:
            continue
        if len(buf) + len(s) > MAX_CHUNK and buf:
            chunks.append(buf); buf = s
        else:
            buf += s
    if buf:
        chunks.append(buf)
    return [{"chunk_id": f"{cid}#{i}", "context_id": cid, "text": c} for i, c in enumerate(chunks) if len(c) > 20]


def build():
    dev = json.load(open(DEV_FILE, encoding="utf-8"))
    tr = json.load(open(TRAIN_FILE, encoding="utf-8"))
    cids = sorted({d["context_id"] for d in dev})
    random.shuffle(cids)
    cut = int(len(cids) * 0.7)
    dev_in, dev_held = set(cids[:cut]), set(cids[cut:])
    corpus = [d for d in tr] + [d for d in dev if d["context_id"] in dev_in]
    chunks = []
    for d in corpus:
        chunks += split_chunks(d["context_text"], d["context_id"])
    print(f"contexts indexed={len(corpus)} (train {len(tr)} + dev {len(dev_in)}), held={len(dev_held)}, chunks={len(chunks)}", flush=True)

    etok = AutoTokenizer.from_pretrained(EMB_DIR)
    emodel = AutoModel.from_pretrained(EMB_DIR).to(DEV).eval()
    vecs = []
    B = 64
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(chunks), B):
            texts = [c["text"] for c in chunks[i:i + B]]
            enc = etok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEV)
            v = emodel(**enc).last_hidden_state[:, 0]
            vecs.append(torch.nn.functional.normalize(v, dim=-1).cpu())
            if (i // B) % 40 == 0:
                print(f"  embed {i}/{len(chunks)} {time.time()-t0:.0f}s", flush=True)
    mat = torch.cat(vecs)

    def grams(t):
        t = re.sub(r"\s+", "", t)
        return list(t) + [t[i:i + 2] for i in range(len(t) - 1)]

    post, lens = {}, []
    for i, c in enumerate(chunks):
        g = grams(c["text"]); lens.append(len(g))
        tf = {}
        for w in g:
            tf[w] = tf.get(w, 0) + 1
        for w, f in tf.items():
            post.setdefault(w, []).append((i, f))
    torch.save({"vec": mat, "chunks": chunks, "lens": lens, "post": post,
                "indexed": sorted({d["context_id"] for d in corpus}), "held": sorted(dev_held)}, IDX)
    json.dump({"n_chunks": len(chunks), "n_contexts_indexed": len(corpus),
               "n_contexts_held": len(dev_held)}, open(META, "w"), indent=2)
    print("index saved", META, f"{time.time()-t0:.0f}s", flush=True)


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

    def candidates(self, q, k=CAND):
        b, d = self.bm25(q), self.dense(q)
        lo, hi = min(b), max(b)
        bn = [(x - lo) / (hi - lo) if hi - lo > 1e-9 else 0.0 for x in b]
        fused = [0.45 * bn[i] + 0.55 * d[i] for i in range(self.N)]
        order = sorted(range(self.N), key=lambda i: -fused[i])[:k]
        return [(self.chunks[i], fused[i]) for i in order], max(b), max(d)


class Reranker:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(RERANK_DIR)
        self.m = AutoModelForSequenceClassification.from_pretrained(RERANK_DIR).to(DEV).eval()

    def scores(self, q, cands, B=16):
        out = []
        with torch.no_grad():
            for i in range(0, len(cands), B):
                pairs = [[q, c["text"]] for c, _ in cands[i:i + B]]
                enc = self.tok(pairs, padding=True, truncation=True, max_length=384, return_tensors="pt").to(DEV)
                logits = self.m(**enc).logits.view(-1)
                out += torch.sigmoid(logits).float().cpu().tolist()
        return out


SYS = ("你是知识库问答助手。只能依据【资料】回答，答案必须是资料里的原文片段，不要改写、不要补充，也不要解释。"
       "回答后用 citations 给出依据的资料编号（从 1 开始），可以只有一条。资料中没有答案时 answer 写“未找到”，citations 为 []。"
       '只输出一行 JSON，不要加任何其他文字。示例：{"answer": "马达加斯加", "citations": [1]}')


def clean(s):
    return re.sub(r"[\s，。、,.；;：:！!？?“”\"'（）()]", "", s or "")


def supported(ans, text):
    a, t = clean(ans), clean(text)
    if not a:
        return False
    if a in t:
        return True
    import difflib
    return difflib.SequenceMatcher(None, a, t).find_longest_match(0, len(a), 0, len(t)).size >= 8


def make_sets():
    """固定抽样并落盘，保证 tune 与 eval 不重叠。"""
    if os.path.exists(SEL):
        return json.load(open(SEL, encoding="utf-8"))
    dev = json.load(open(DEV_FILE, encoding="utf-8"))
    tr = json.load(open(TRAIN_FILE, encoding="utf-8"))
    held = set(torch.load(IDX, weights_only=False)["held"])
    dev_in = [d for d in dev if d["context_id"] not in held]
    dev_held = [d for d in dev if d["context_id"] in held]
    random.shuffle(tr); random.shuffle(dev_in); random.shuffle(dev_held)
    ans_pool = [(x["context_id"], x["qas"][0]["query_text"], x["qas"][0]["answers"]) for x in tr]
    oos_pool = [(x["context_id"], x["qas"][0]["query_text"]) for x in dev_held]
    tune_ans = [(c, q, a) for c, q, a in ans_pool[:N_TUNE_ANS]]
    tune_oos = [(c, q) for c, q in oos_pool[:N_TUNE_OOS]]
    ev_ans = [(c, q, a) for c, q, a in ans_pool[N_TUNE_ANS:N_TUNE_ANS + N_ANS]]
    ev_oos = [(c, q) for c, q in oos_pool[N_TUNE_OOS:N_TUNE_OOS + N_OOS]]
    sel = {"tune_ans": tune_ans, "tune_oos": tune_oos, "eval_ans": ev_ans, "eval_oos": ev_oos}
    json.dump(sel, open(SEL, "w", encoding="utf-8"), ensure_ascii=False)
    return sel


def run_retrieval(rk, sel, items):
    """返回每题候选、重排分数。"""
    recs = []
    t0 = time.time()
    for i, (cid, q, *rest) in enumerate(items):
        cands, bmax, dmax = rk_r.candidates(q)
        sc = rk_r2.scores(q, cands)
        order = sorted(range(len(cands)), key=lambda j: -sc[j])
        recs.append({"gold_context": cid, "question": q, "gold_answers": rest[0] if rest else None,
                     "cands": [(cands[j][0]["chunk_id"], cands[j][0]["context_id"], cands[j][0]["text"]) for j in order],
                     "scores": [sc[j] for j in order],
                     "bm25_max": round(bmax, 2), "dense_max": round(dmax, 4)})
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(items)} {time.time()-t0:.0f}s", flush=True)
    return recs


def tune():
    sel = make_sets()
    rk = Retriever()
    rk2 = Reranker()
    globals()["rk_r"], globals()["rk_r2"] = rk, rk2
    a = run_retrieval(rk, sel, sel["tune_ans"])
    o = run_retrieval(rk, sel, sel["tune_oos"])
    best = None
    for th in [i / 100 for i in range(5, 96, 5)]:
        tpr = sum(1 for x in a if x["scores"][0] >= th) / len(a)
        tnr = sum(1 for x in o if x["scores"][0] < th) / len(o)
        f1 = 2 * tpr * tnr / (tpr + tnr) if tpr + tnr else 0
        print(f"th={th:.2f} answer_rate={tpr:.3f} refusal={tnr:.3f} balanced={f1:.3f}", flush=True)
        if best is None or f1 > best[1]:
            best = (th, f1, tpr, tnr)
    print("best", best, flush=True)
    json.dump({"best_threshold": best[0], "balanced": round(best[1], 4),
               "answer_rate": round(best[2], 4), "refusal": round(best[3], 4),
               "n_tune": len(a) + len(o)}, open(os.path.join(HERE, "tune_v2.json"), "w"), indent=2)


def eval_main():
    th = json.load(open(os.path.join(HERE, "tune_v2.json")))["best_threshold"]
    sel = make_sets()
    rk = Retriever(); rk2 = Reranker()
    globals()["rk_r"], globals()["rk_r2"] = rk, rk2
    a = run_retrieval(rk, sel, sel["eval_ans"])
    o = run_retrieval(rk, sel, sel["eval_oos"])

    lt = AutoTokenizer.from_pretrained(LLM_DIR, trust_remote_code=True)
    lt.padding_side = "left"
    if lt.pad_token_id is None:
        lt.pad_token = lt.eos_token
    llm = AutoModelForCausalLM.from_pretrained(LLM_DIR, dtype=torch.bfloat16, trust_remote_code=True,
                                               attn_implementation="sdpa").to(DEV).eval()

    recs = []
    items = [("ans", x) for x in a] + [("oos", x) for x in o]
    B = 6
    t0 = time.time()
    for s in range(0, len(items), B):
        batch = items[s:s + B]
        prompts, meta_b = [], []
        for kind, x in batch:
            picked = x["cands"][:TOP_K]
            if x["scores"][0] < th:          # 门控：重排最高分过低 -> 不调模型
                meta_b.append((kind, x, None)); prompts.append(None); continue
            ctx = "\n".join(f"[{i+1}] {t}" for i, (_, _, t) in enumerate(picked))
            prompts.append([{"role": "system", "content": SYS},
                            {"role": "user", "content": f"【资料】\n{ctx}\n\n【问题】{x['question']}"}])
            meta_b.append((kind, x, picked))
        live = [(i, p) for i, p in enumerate(prompts) if p]
        decs = {}
        if live:
            texts = [lt.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for _, p in live]
            enc = lt(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
            with torch.no_grad():
                out = llm.generate(**enc, max_new_tokens=80, do_sample=False, pad_token_id=lt.pad_token_id)
            d = lt.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            decs = {i: t for (i, _), t in zip(live, d)}
        lat = (time.time() - t0) / ((s + len(batch)) or 1)
        for i, (kind, x, picked) in enumerate(meta_b):
            if picked is None:
                recs.append({"kind": kind, "question": x["question"], "gold_context": x["gold_context"],
                             "gold_answers": x["gold_answers"], "pred": "未找到", "citations": [],
                             "cited_contexts": [], "top3": [c for _, c, _ in x["cands"][:TOP_K]],
                             "gold_in_10": any(c == x["gold_context"] for _, c, _ in x["cands"]),
                             "rerank_top": round(x["scores"][0], 4), "refused_by": "gate",
                             "latency_s": round(lat, 2)})
                continue
            raw = decs[i]
            m = re.search(r"\{.*\}", raw, re.S)
            ans, cit = raw.strip(), []
            if m:
                try:
                    ob = json.loads(m.group(0))
                    ans = str(ob.get("answer", "")).strip()
                    cit = [int(v) for v in ob.get("citations", []) if str(v).isdigit()]
                except Exception:
                    ans, cit = raw.strip(), []
            if not cit and "未找到" not in ans:
                cit = [i + 1 for i, (_, _, t) in enumerate(picked) if supported(ans, t)][:1]
            recs.append({"kind": kind, "question": x["question"], "gold_context": x["gold_context"],
                         "gold_answers": x["gold_answers"], "pred": ans, "citations": cit,
                         "cited_contexts": [picked[j - 1][1] for j in cit if 1 <= j <= len(picked)],
                         "top3": [c for _, c, _ in picked], "rerank_top": round(x["scores"][0], 4),
                         "gold_in_10": any(c == x["gold_context"] for _, c, _ in x["cands"]),
                         "refused_by": None, "latency_s": round(lat, 2)})
        print(f"  {min(s+B,len(items))}/{len(items)}", flush=True)

    A = [x for x in recs if x["kind"] == "ans"]
    O = [x for x in recs if x["kind"] == "oos"]

    def ok(x):
        pa = clean(x["pred"])
        return any(clean(g) in pa or (len(clean(g)) >= 6 and pa in clean(g)) for g in x["gold_answers"])
    res = {
        "n_answerable": len(A), "n_out_of_scope": len(O),
        "recall_at_10": round(sum(1 for x in A if x["gold_in_10"]) / len(A), 4),
        "recall_at_3": round(sum(1 for x in A if x["gold_context"] in x["top3"]) / len(A), 4),
        "answer_accuracy": round(sum(1 for x in A if ok(x)) / len(A), 4),
        "citation_context_acc": round(sum(1 for x in A if x["gold_context"] in x["cited_contexts"]) / len(A), 4),
        "refusal_on_out_of_scope": round(sum(1 for x in O if "未找到" in x["pred"] or not x["pred"]) / len(O), 4),
        "false_refusal": round(sum(1 for x in A if "未找到" in x["pred"]) / len(A), 4),
        "gate_share_oos": round(sum(1 for x in O if x["refused_by"] == "gate") / len(O), 4),
        "avg_latency_s": round(sum(x["latency_s"] for x in recs) / len(recs), 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "rerank_threshold": th,
    }
    json.dump(res, open(os.path.join(HERE, "results_v2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(os.path.join(HERE, "predictions_v2.jsonl"), "w", encoding="utf-8") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if mode == "build":
        build()
    elif mode == "tune":
        tune()
    else:
        eval_main()
