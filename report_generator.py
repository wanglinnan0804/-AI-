"""
report_generator.py  —  C 部分：教学复盘报告渲染

对外接口：
    build_markdown(result)      -> str
    score_card_html(result)     -> str
    dimension_rows(result)      -> list[list]
    issue_rows(result)          -> list[list]
    checklist_text(result)      -> str
    render_for_gradio(result)   -> dict
    save_report(result, path)   -> str

单独看效果：
    python report_generator.py
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List, Optional

SEV_LABEL = {"high": "高危", "medium": "中等", "low": "轻微"}
GRADE_COLOR = {"A": "#16a34a", "B+": "#0d9488", "B": "#d97706",
               "C": "#ea580c", "D": "#dc2626"}


def score_card_html(r: Dict[str, Any]) -> str:
    color = GRADE_COLOR.get(r.get("grade", "B"), "#666")
    warn = "" if r.get("reliable", True) else (
        '<div style="color:#dc2626;font-size:12px;margin-top:6px">'
        '⚠ 检测结果解析失败，本分数不计入对比实验</div>')
    return f"""
<div style="border:1px solid #e5e5e5;border-radius:12px;padding:16px 20px;
            display:flex;gap:24px;align-items:center;background:#fff">
  <div style="font-size:46px;font-weight:700;color:{color};line-height:1">{r['score']:.1f}</div>
  <div>
    <div style="font-size:13px;color:#888">综合质量分 / 100</div>
    <div style="font-size:20px;font-weight:600;color:{color}">等级 {r['grade']}</div>
    <div style="font-size:13px;color:#555;margin-top:6px;line-height:1.6">{r.get('summary', '')}</div>
    {warn}
  </div>
</div>
"""


def dimension_rows(r: Dict[str, Any]) -> List[List[Any]]:
    rows = []
    for _, d in r["dimensions"].items():
        rows.append([d["name"], round(d["score"], 1), d["deduction"], f"{d['weight']:.0%}"])
    return rows


def issue_rows(r: Dict[str, Any]) -> List[List[Any]]:
    rows = []
    for i, it in enumerate(r["items"], 1):
        rows.append([i, it["category_name"], SEV_LABEL.get(it["severity"], it["severity"]),
                     it["where"], it["problem"], it["fix"]])
    return rows


def checklist_text(r: Dict[str, Any]) -> str:
    if not r["checklist"]:
        return "本轮没有发现需要修改的地方。"
    return "\n".join(f"- [ ] {s}" for s in r["checklist"])


def build_markdown(r: Dict[str, Any], meta: Optional[Dict[str, Any]] = None) -> str:
    meta = meta or {}
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    L: List[str] = []

    L.append("# 提示词质量复盘报告\n")
    L.append(f"- 生成时间：{ts}")
    if meta.get("prompt"):
        L.append(f"- 被测提示词：`{meta['prompt']}`")
    if meta.get("image_path"):
        L.append(f"- 生成图片：`{meta['image_path']}`")
    L.append("")

    L.append("## 一、总分\n")
    L.append(f"**{r['score']:.1f} / 100　等级 {r['grade']}**\n")
    L.append(f"{r['summary']}\n")
    if r.get("grade_reason"):
        L.append("调级说明：" + "；".join(r["grade_reason"]) + "\n")

    L.append("## 二、四维得分\n")
    L.append("| 维度 | 得分 | 扣分 | 权重 |")
    L.append("|---|---|---|---|")
    for _, d in r["dimensions"].items():
        L.append(f"| {d['name']} | {d['score']:.0f} | {d['deduction']} | {d['weight']:.0%} |")
    L.append("")

    L.append("## 三、扣分明细\n")
    if r["items"]:
        L.append("| # | 类别 | 严重度 | 位置 | 问题 | 建议 |")
        L.append("|---|---|---|---|---|---|")
        for i, it in enumerate(r["items"], 1):
            L.append(f"| {i} | {it['category_name']} | {SEV_LABEL.get(it['severity'])} | "
                     f"{it['where']} | {it['problem']} | {it['fix']} |")
    else:
        L.append("未检出问题。")
    L.append("")

    L.append("## 四、提示词本身的问题\n")
    if r["prompt_issues"]:
        L.append("| 级别 | 问题 | 改法 |")
        L.append("|---|---|---|")
        for p in r["prompt_issues"]:
            L.append(f"| {SEV_LABEL.get(p['level'], p['level'])} | {p['problem']} | {p['suggestion']} |")
    else:
        L.append("提示词结构完整。")
    L.append("")

    L.append("## 五、改写骨架\n")
    L.append("```text")
    L.append(r["prompt_scaffold"])
    L.append("```\n")

    L.append("## 六、下一轮检查清单\n")
    L.append(checklist_text(r) + "\n")

    L.append("---\n")
    L.append("## 附：评分口径\n")
    L.append("- 四个维度加权：事实一致性 35%、属性与计数 25%、指令覆盖度 25%、设计规范 15%")
    L.append("- 扣分：高危 15 分 / 中等 7 分 / 轻微 3 分，单维度最多扣 55 分")
    L.append("- 硬性降级：存在事实性高危问题最高评 B；高危 ≥3 条最高评 C")
    L.append("- 检测结果解析失败时标记不可靠，不参与对照统计")

    return "\n".join(L)


def render_for_gradio(r: Dict[str, Any]) -> Dict[str, Any]:
    """给 D 用：一次性返回 Gradio 需要的各个块。"""
    return {
        "score_card": score_card_html(r),
        "dimension_table": dimension_rows(r),
        "issue_table": issue_rows(r),
        "checklist": checklist_text(r),
        "markdown": build_markdown(r),
    }


def save_report(r: Dict[str, Any], path: str, meta: Optional[Dict[str, Any]] = None) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_markdown(r, meta))
    return path


if __name__ == "__main__":
    from evaluator import evaluate

    demo_report = {
        "image_path": "outputs/demo.png",
        "issues": [
            {"category": "factual", "severity": "high",
             "where": "人物服饰", "problem": "明代书生画成了清代长辫",
             "fix": "改为「束发、交领右衽、无辫」"},
            {"category": "attribute", "severity": "medium",
             "where": "画面左侧", "problem": "书案上出现了 3 支笔，提示词只要求 1 支",
             "fix": "数量单独成句：'exactly one brush on the desk'"},
            {"category": "design", "severity": "low",
             "where": "整体构图", "problem": "主体贴边，留白不足",
             "fix": "补充「主体居中，四周留白 20%」"},
        ],
    }
    demo_prompt = "画一个好看的古风书生在书房里写字，不要有太多细节"
    result = evaluate(demo_report, demo_prompt, meta={"prompt": demo_prompt})
    print(build_markdown(result, {"prompt": demo_prompt, "image_path": "outputs/demo.png"}))
