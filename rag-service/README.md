# 政策知识库问答服务（FastAPI + 单页前端）

一个可以直接跑起来给客户看的 RAG 服务：只依据知识库作答，每条回答带条款引用，查不到就拒答。

## 结构

```
rag-service/
├── app.py                 # FastAPI：混合检索 + 答案门控 + 引用校验 + 生成
├── static/index.html      # 单页界面（无构建、无外部依赖）
├── data/corpus.jsonl      # 示例知识库：16 份制度文档 / 48 条条款
├── requirements.txt
└── Dockerfile
```

## 本机启动（Windows / Linux 都一样）

```powershell
# 1) 装依赖（GPU 机器上把 torch 换成 cu12x 版本更快）
pip install -r requirements.txt

# 2) 放模型（或者用环境变量指定绝对路径）
#    models/bge-small-zh-v1.5/      ~95 MB
#    models/Qwen2.5-1.5B-Instruct/  ~3.1 GB
#    也可以：set EMB_DIR=...  set LLM_DIR=...

# 3) 起服务
uvicorn app:app --host 127.0.0.1 --port 8000
```

打开 http://127.0.0.1:8000 就是问答界面。

## 接口

```bash
curl -s http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"退货审核通过后几天到账？\"}"
```

```json
{
  "answer": "3 个工作日",
  "citations": [1, 2],
  "refused": false,
  "sources": [{"id": "KB-01#1", "title": "退货退款到账时效", "heading": "到账时效", "text": "..."}],
  "latency_ms": 2140
}
```

超纲问题返回 `{"answer": "未找到", "refused": true, "reason": "retrieval_gate"}`，不调用大模型。

## 设计要点

- **混合检索**：BM25（字符一元+二元，免分词依赖）+ bge-small-zh-v1.5 向量，0.45 / 0.55 融合，top-3。
- **答案门控**：BM25 与向量分数同时低于阈值 → 直接拒答，省一次模型调用，也避免编造。
- **引用校验**：生成后逐条核对引用条款是否真的支持这句话（数字一致或有 ≥6 字连续片段），撑不住的引用删掉；删光就改口“未找到”。

## 换客户自己的知识库

`data/corpus.jsonl` 每行一条条款：

```json
{"chunk_id": "KB-01#1", "doc_id": "KB-01", "title": "退货退款到账时效", "heading": "到账时效", "text": "退款审核通过后 3 个工作日内原路退回至支付账户。"}
```

替换后重启即可，不需要重训任何模型。
