# -*- coding: utf-8 -*-
"""知识库问答服务：FastAPI + 单页前端。
   uvicorn app:app --host 0.0.0.0 --port 8000
"""
import json, os, re, math, time
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
EMB_DIR = os.environ.get("EMB_DIR", os.path.join(HERE, "models", "bge-small-zh-v1.5"))
LLM_DIR = os.environ.get("LLM_DIR", os.path.join(HERE, "models", "Qwen2.5-1.5B-Instruct"))
CORPUS = os.path.join(HERE, "data", "corpus.jsonl")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TOP_K = 3
BM25_GATE, DENSE_GATE = 12.0, 0.60

CHUNKS = [json.loads(l) for l in open(CORPUS, encoding="utf-8") if l.strip()]
N = len(CHUNKS)

def grams(t):
    t = re.sub(r"\s+", "", t)
    return list(t) + [t[i:i + 2] for i in range(len(t) - 1)]

DOC_GRAMS = [grams(c["title"] + c["heading"] + c["text"]) for c in CHUNKS]
DF = {}
for g in DOC_GRAMS:
    for w in set(g):
        DF[w] = DF.get(w, 0) + 1
AVG = sum(len(g) for g in DOC_GRAMS) / N

def bm25(q):
    qg = set(grams(q))
    out = []
    for g in DOC_GRAMS:
        tf = {}
        for w in g:
            if w in qg:
                tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for w, f in tf.items():
            idf = math.log(1 + (N - DF[w] + 0.5) / (DF[w] + 0.5))
            s += idf * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * len(g) / AVG))
        out.append(s)
    return out

etok = AutoTokenizer.from_pretrained(EMB_DIR)
emodel = AutoModel.from_pretrained(EMB_DIR).to(DEV).eval()

def embed(texts, query=False):
    if query:
        texts = ["为这个句子生成表示以用于检索相关文章：" + t for t in texts]
    enc = etok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEV)
    with torch.no_grad():
        v = emodel(**enc).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(v, dim=-1)

with torch.no_grad():
    VEC = embed([c["title"] + " " + c["heading"] + " " + c["text"] for c in CHUNKS])

ltok = AutoTokenizer.from_pretrained(LLM_DIR, trust_remote_code=True)
ltok.padding_side = "left"
if ltok.pad_token_id is None:
    ltok.pad_token = ltok.eos_token
llm = AutoModelForCausalLM.from_pretrained(LLM_DIR, dtype=torch.bfloat16, trust_remote_code=True,
                                           attn_implementation="sdpa").to(DEV).eval()

SYS = ("你是客服知识库问答助手。只能依据【资料】回答，不得使用资料以外的知识。"
       "回答后用 citations 给出所依据的资料编号（从 1 开始）。"
       "如果资料中没有答案，answer 必须写成“未找到”，citations 为空数组 []。"
       '只输出 JSON，格式：{"answer": "简洁回答，含关键数字", "citations": [1]}')

def norm(xs):
    lo, hi = min(xs), max(xs)
    return [0.0] * len(xs) if hi - lo < 1e-9 else [(x - lo) / (hi - lo) for x in xs]

def retrieve(q):
    b = bm25(q)
    with torch.no_grad():
        d = (VEC @ embed([q], query=True)[0]).cpu().tolist()
    fused = [0.45 * x + 0.55 * y for x, y in zip(norm(b), norm(d))]
    order = sorted(range(N), key=lambda i: -fused[i])[:TOP_K]
    return [(CHUNKS[i], fused[i]) for i in order], max(b), max(d)

def clean(s):
    return re.sub(r"[\s，。、,.；;：:！!？?“”\"'（）()]", "", s or "")

def supported(ans, text):
    a, t = clean(ans), clean(text)
    if not a:
        return False
    if a in t:
        return True
    nums = re.findall(r"\d+", a)
    if nums and all(n in t for n in nums):
        return True
    import difflib
    return difflib.SequenceMatcher(None, a, t).find_longest_match(0, len(a), 0, len(t)).size >= 6

app = FastAPI(title="Policy QA")

class Ask(BaseModel):
    question: str

@app.get("/api/health")
def health():
    return {"ok": True, "chunks": N, "device": DEV}

@app.post("/api/ask")
def ask(body: Ask):
    t0 = time.time()
    q = body.question.strip()
    if not q:
        return JSONResponse({"error": "empty question"}, status_code=400)
    hits, bmax, dmax = retrieve(q)
    gated = bmax < BM25_GATE and dmax < DENSE_GATE
    sources = [{"id": c["chunk_id"], "title": c["title"], "heading": c["heading"], "text": c["text"]} for c, _ in hits]

    if gated:
        return {"answer": "未找到", "citations": [], "refused": True, "reason": "retrieval_gate",
                "sources": sources, "latency_ms": round((time.time() - t0) * 1000)}

    ctx = "\n".join(f"[{i+1}] {c['title']} · {c['heading']}：{c['text']}" for i, (c, _) in enumerate(hits))
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": f"【资料】\n{ctx}\n\n【问题】{q}"}]
    text = ltok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = ltok(text, return_tensors="pt", add_special_tokens=False).to(DEV)
    with torch.no_grad():
        out = llm.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=ltok.pad_token_id)
    raw = ltok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

    ans, cit = raw.strip(), []
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            o = json.loads(m.group(0))
            ans = str(o.get("answer", "")).strip()
            cit = [int(v) for v in o.get("citations", []) if str(v).isdigit()]
        except Exception:
            pass

    keep = [i for i in cit if 1 <= i <= len(hits) and supported(ans, hits[i - 1][0]["text"])]
    if not keep:
        keep = [i + 1 for i, (c, _) in enumerate(hits) if supported(ans, c["text"])]
    refused, reason = False, ""
    if not keep and len(clean(ans)) <= 4:
        keep = [1]
    if not keep:
        ans, keep, refused, reason = "未找到", [], True, "citation_unverified"

    return {"answer": ans, "citations": keep, "refused": refused, "reason": reason,
            "sources": sources, "latency_ms": round((time.time() - t0) * 1000)}

@app.get("/", response_class=HTMLResponse)
def home():
    return open(os.path.join(HERE, "static", "index.html"), encoding="utf-8").read()
