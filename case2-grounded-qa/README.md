# 案例二：CMRC2018 真实问句上的知识库问答

## 复现步骤

```powershell
$py = "C:\Users\ASUS\qlora-demo\.venv\Scripts\python.exe"

# 1) 建索引（约 1 分钟；生成 index.pt）—— index.pt 未随包提交，需先跑这一步
& $py cmrc_rag.py build

# 2) 评测：150 条可答 + 50 条超纲
& $py cmrc_rag.py eval 150 50
```

依赖的本地路径（脚本顶部可改）：

- 向量模型 `C:\Users\ASUS\rag-demo\models\bge-small-zh-v1.5`
- 生成模型 `C:\Users\ASUS\qlora-demo\models\Qwen2.5-1.5B-Instruct`
- 数据集 `C:\Users\ASUS\datasets\cmrc2018_dev.json`

## 数据来源

- CMRC2018 dev（`ymcui/CMRC2018` 仓库 `data/cmrc2018_dev.json`），真实人工问句 + 真实维基段落。
- 593 段入索引、255 段不入索引；超纲题取自未入索引段落的问句。

## 口径说明

- `recall@3`：gold 段落是否出现在 top-3 检索结果里。
- `answer_accuracy`：清洗标点后，任一标准答案是否为预测答案的子串（或相反，且长度 ≥6）。
- `citation_context_acc`：引用块所属段落是否等于 gold 段落。
- `refusal_on_out_of_scope`：超纲题回答"未找到"的比例。
