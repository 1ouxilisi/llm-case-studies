# -*- coding: utf-8 -*-
"""把真实电商评论（online_shopping_10_cats，6.2 万条，10 个品类，人工标注情感）
   变成"用户反馈 → 内部工单 JSON"的训练/测试集。

   真实字段：product_line（数据集品类标签）、文本（真实用户写的评语）
   规则字段：issue_type / priority / team / sla_hours —— 按下面这份内部规则表确定性生成，
            规则同时会写进 case-study，客户可以逐条核对。
"""
import csv, json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = r"C:\Users\ASUS\datasets\reviews\online_shopping_10_cats.csv"
random.seed(42)

# ---------- 内部规则表（这就是"公司口径"）----------
QUALITY = ["坏", "破损", "破洞", "裂", "漏", "掉色", "异味", "过期", "变质", "发霉", "做工", "瑕疵",
           "开胶", "起球", "缩水", "褪色", "生锈", "碎", "少件", "缺件", "不新鲜", "腐烂", "假货"]
LOGISTICS = ["物流", "快递", "发货", "配送", "包装", "到货", "送货", "签收", "邮费", "运费", "慢"]
SERVICE = ["客服", "态度", "售后", "退货", "退款", "换货", "发票", "回复", "处理", "投诉"]
P0 = ["12315", "315", "律师", "起诉", "法院", "曝光", "欺诈", "假货", "过敏", "受伤", "举报", "消协"]
P1 = ["退货", "退款", "换货", "坏", "破损", "漏", "过期", "发霉", "异味", "变质", "发错", "迟迟不发货", "缺件"]

def classify(text, cat):
    t = text
    issue = []
    if any(k in t for k in QUALITY):
        issue.append("质量问题")
    if any(k in t for k in LOGISTICS):
        issue.append("物流问题")
    if any(k in t for k in SERVICE):
        issue.append("服务问题")
    if not issue:
        issue = ["使用体验"]
    if "质量问题" in issue:
        issue_type = "质量问题"
    elif "物流问题" in issue:
        issue_type = "物流问题"
    elif "服务问题" in issue:
        issue_type = "服务问题"
    else:
        issue_type = "使用体验"

    if any(k in t for k in P0):
        priority = "P0"
    elif (issue_type in ("质量问题", "物流问题")) or any(k in t for k in ("退货", "退款", "换货")):
        priority = "P1"
    else:
        priority = "P2"

    if issue_type == "质量问题":
        team = "品控组"
    elif issue_type == "物流问题":
        team = "仓配组"
    elif issue_type == "服务问题":
        team = "售后组"
    else:
        team = "运营组"
    if priority == "P0" and team != "售后组":
        team = "客诉组"

    sla = {"P0": 2, "P1": 8, "P2": 24}[priority]
    return {"product_line": cat, "issue_type": issue_type, "priority": priority,
            "team": team, "sla_hours": sla}

def clean(t):
    t = re.sub(r"\s+", " ", t).strip()
    t = t.replace("\ufeff", "")
    return t

rows = []
with open(SRC, encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        cat = (r["cat"] or "").strip()
        text = clean(r["review"] or "")
        label = (r["label"] or "").strip()
        if len(text) < 12 or len(text) > 300:
            continue
        if label != "0":          # 只取负面评语，接近真实工单语气
            continue
        rows.append((cat, text))

random.shuffle(rows)
rows = rows[:1600]
train, test = rows[:1300], rows[1300:]

INSTR = ("你是电商客服工单分类助手。把用户反馈转成内部工单 JSON，字段固定为 "
         "product_line（商品品类）、issue_type（质量问题/物流问题/服务问题/使用体验）、"
         "priority（P0/P1/P2）、team（品控组/仓配组/售后组/运营组/客诉组）、sla_hours（2/8/24）。"
         "只输出 JSON，不要解释。")

def dump(pairs, name):
    p = os.path.join(HERE, name)
    with open(p, "w", encoding="utf-8") as f:
        for cat, text in pairs:
            f.write(json.dumps({"instruction": INSTR, "input": text,
                                "output": json.dumps(classify(text, cat), ensure_ascii=False)},
                               ensure_ascii=False) + "\n")
    return p

p1 = dump(train, "train_real.jsonl")
p2 = dump(test, "test_real.jsonl")

import collections
c = collections.Counter(json.loads(json.loads(l)["output"])["priority"] for l in open(p2, encoding="utf-8"))
cats = collections.Counter(json.loads(l)["output"] and json.loads(json.loads(l)["output"])["product_line"] for l in open(p2, encoding="utf-8"))
print("train", len(train), "test", len(test))
print("priority dist", dict(c))
print("product_line dist", dict(cats))
print("sample:", test[0][1][:60], "->", classify(test[0][1], test[0][0]))
