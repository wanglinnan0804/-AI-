"""
evaluator.py  —  C 部分：打分与复盘生成器

对外接口：
    evaluate(report, prompt) -> dict
    evaluate_batch(pairs)    -> list[dict]
    compare_runs(baseline, optimized) -> dict

设计原则：
1. 分数可解释：每一个扣分都能追溯到具体问题。
2. 分数不被单一维度绑架：单维度最多扣 55 分。
3. 检测失败不装成功：报告解析不出来时 reliable=False，不参与对比实验。
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

# ============================================================
# 一、配置区：调分数只改这里
# ============================================================

DIM_ORDER = ["factual", "attribute", "adherence", "design"]

DIM_META = {
    "factual": {
        "name": "事实一致性",
        "weight": 0.35,
        "why": "提示词里一旦出现具体的人名、年代、数据、专有名词，模型就容易编。",
        "tip": "把不确定的信息删掉，或改成「示意性」「风格化」的表述。",
    },
    "attribute": {
        "name": "属性与计数",
        "weight": 0.25,
        "why": "数量、颜色、左右位置、材质，是生图崩溃率最高的四件事。",
        "tip": "关键属性单独成句，用「数字 + 单位 + 位置」写死。",
    },
    "adherence": {
        "name": "指令覆盖度",
        "weight": 0.25,
        "why": "提示词越长，后半段越容易被模型忽略。",
        "tip": "最重要的要求放最前面，超过 5 条就拆成两轮生成。",
    },
    "design": {
        "name": "设计规范",
        "weight": 0.15,
        "why": "构图、留白、配色数量不加约束就会失控。",
        "tip": "明确画幅比例、主体占比、主色数量上限。",
    },
}

SEVERITY_POINTS = {"high": 15, "medium": 7, "low": 3}
DEDUCTION_CAP = 55                      # 单维度最多扣 55 分
GRADE_BANDS = [(90, "A"), (80, "B+"), (70, "B"), (60, "C"), (0, "D")]
GRADE_ORDER = ["A", "B+", "B", "C", "D"]
GRADE_CEILING = {"A": 100.0, "B+": 89.9, "B": 79.9, "C": 69.9, "D": 59.9}

CATEGORY_ALIASES = {
    "factual": "factual", "fact": "factual", "事实": "factual", "事实性": "factual",
    "事实一致性": "factual", "真实性": "factual",
    "attribute": "attribute", "attr": "attribute", "属性": "attribute",
    "属性与计数": "attribute", "计数": "attribute", "细节": "attribute",
    "adherence": "adherence", "instruction": "adherence", "指令": "adherence",
    "指令遵循": "adherence", "覆盖度": "adherence", "一致性": "adherence",
    "design": "design", "spec": "design", "设计": "design", "规范": "design",
    "设计规范": "design", "构图": "design", "美学": "design",
}

SEVERITY_ALIASES = {
    "high": "high", "critical": "high", "严重": "high", "高": "high", "重大": "high",
    "medium": "medium", "mid": "medium", "中": "medium", "中等": "medium", "一般": "medium",
    "low": "low", "minor": "low", "低": "low", "轻微": "low", "提示": "low",
}

VAGUE_WORDS = ["好看", "高级感", "大气", "有氛围", "美感", "质感", "精致",
               "震撼", "唯美", "意境", "氛围感", "舒服", "艺术感"]
NEG_WORDS = ["不要", "避免", "不能", "别出现", "禁止", "切勿"]

CAPTION_PAT = re.compile(r"(16:9|9:16|4:3|3:4|1:1|21:9|横版|竖版|方图|宽幅|画幅|比例)")
STYLE_PAT = re.compile(r"(风格|写实|插画|水彩|油画|摄影|胶片|3D|赛博|国潮|扁平|卡通|素描|水墨|赛璐璐)")
LIGHT_PAT = re.compile(r"(光|影|逆光|侧光|柔光|硬光|打光|色调|冷色|暖色)")


# ============================================================
# 二、输入归一化
# ============================================================

def _as_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt.strip()
    if isinstance(prompt, dict):
        for k in ("text", "prompt", "content", "value"):
            v = prompt.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return str(prompt or "").strip()


def _pick(d: Dict[str, Any], keys: List[str], default: str = "") -> str:
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
        if isinstance(v, (int, float)):
            return str(v)
    return default


def _norm_category(raw: Any, default: str = "adherence") -> str:
    if not isinstance(raw, str):
        return default
    k = raw.strip().lower()
    for alias, cat in CATEGORY_ALIASES.items():
        if alias in k:
            return cat
    return default


def _norm_severity(raw: Any, default: str = "medium") -> str:
    if not isinstance(raw, str):
        return default
    k = raw.strip().lower()
    for alias, sev in SEVERITY_ALIASES.items():
        if alias in k:
            return sev
    return default


def _coerce_issues(report: Any) -> Tuple[List[Dict[str, Any]], bool]:
    """把任意形态的 report 归一成问题列表。返回 (issues, 是否为非结构化输入)。"""
    if report is None:
        return [], True

    if isinstance(report, str):
        try:
            report = json.loads(report)
        except Exception:
            return [], True

    if not isinstance(report, dict):
        return [], True

    raw = None
    for k in ("issues", "problems", "items", "findings", "hallucinations"):
        if isinstance(report.get(k), list):
            raw = report[k]
            break

    if raw is None:
        # 兼容 {"factual": [...], "attribute": [...]} 的按类归组结构
        grouped: List[Dict[str, Any]] = []
        for k, v in report.items():
            if isinstance(v, list) and isinstance(k, str) and k.lower() in CATEGORY_ALIASES:
                for item in v:
                    if isinstance(item, dict):
                        item = dict(item)
                        item.setdefault("category", k)
                        grouped.append(item)
        if grouped:
            raw = grouped
        else:
            return [], True

    issues: List[Dict[str, Any]] = []
    seen = set()
    for it in raw:
        if not isinstance(it, dict):
            continue
        problem = _pick(it, ["problem", "issue", "description", "desc", "detail", "问题", "描述"])
        if not problem:
            continue
        key = problem[:60]
        if key in seen:
            continue
        seen.add(key)
        issues.append({
            "category": _norm_category(_pick(it, ["category", "type", "kind", "dimension", "类别"])),
            "severity": _norm_severity(_pick(it, ["severity", "level", "risk", "严重程度", "等级"])),
            "where": _pick(it, ["where", "location", "region", "position", "位置"]),
            "problem": problem,
            "fix": _pick(it, ["fix", "suggestion", "advice", "recommendation", "建议", "修改建议"]),
        })
    return issues, False


# ============================================================
# 三、打分
# ============================================================

def _deductions(issues: List[Dict[str, Any]]) -> Tuple[Dict[str, int], Dict[str, int]]:
    raw = {c: 0 for c in DIM_ORDER}
    counts = {"high": 0, "medium": 0, "low": 0}
    for it in issues:
        raw[it["category"]] += SEVERITY_POINTS[it["severity"]]
        counts[it["severity"]] += 1
    capped = {c: min(raw[c], DEDUCTION_CAP) for c in DIM_ORDER}
    return capped, counts


def _grade(total: float, issues: List[Dict[str, Any]], counts: Dict[str, int]) -> Tuple[str, List[str], float]:
    base = next(g for th, g in GRADE_BANDS if total >= th)
    reasons: List[str] = []
    idx = GRADE_ORDER.index(base)

    factual_high = any(i["category"] == "factual" and i["severity"] == "high" for i in issues)

    if factual_high:
        idx = max(idx, GRADE_ORDER.index("B"))
        reasons.append("存在事实性高危问题，按硬性规则最高评 B")
    if counts["high"] >= 3:
        idx = max(idx, GRADE_ORDER.index("C"))
        reasons.append("高危问题达到 3 条及以上，按硬性规则最高评 C")

    final = GRADE_ORDER[idx]
    if final != base:
        total = min(total, GRADE_CEILING[final])
        reasons.append(f"原始得分对应 {base}，已降级为 {final}")
    if not issues:
        reasons.append("未检出问题，但这不等于没问题——建议人工抽查一遍")
    return final, reasons, round(total, 1)


def evaluate(report: Any, prompt: Any, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """主入口。report 来自 B，prompt 是这一版提示词。"""
    prompt_text = _as_text(prompt)
    issues, unstructured = _coerce_issues(report)

    # 检测结果解析失败：不能给高分，也不能假装正常
    if unstructured:
        return {
            "score": 60.0,
            "grade": "C",
            "reliable": False,
            "dimensions": {
                c: {"name": DIM_META[c]["name"], "score": 60.0,
                    "deduction": 0, "weight": DIM_META[c]["weight"]}
                for c in DIM_ORDER
            },
            "items": [],
            "prompt_issues": diagnose_prompt(prompt_text),
            "prompt_scaffold": build_scaffold(prompt_text),
            "checklist": ["检查 B 的 verifier 是否返回了结构化 JSON"],
            "summary": "检测结果无法解析，本次分数仅供参考，不应计入对比实验。",
            "grade_reason": ["report 不是结构化结果，已按不参与统计处理"],
            "stats": {"n_issues": 0, "high": 0, "medium": 0, "low": 0},
            "meta": meta or {},
        }

    capped, counts = _deductions(issues)
    dim_scores = {c: 100 - capped[c] for c in DIM_ORDER}

    total = sum(DIM_META[c]["weight"] * dim_scores[c] for c in DIM_ORDER)
    grade, reasons, total = _grade(round(total, 1), issues, counts)

    items = []
    for it in issues:
        m = DIM_META[it["category"]]
        items.append({
            "category": it["category"],
            "category_name": m["name"],
            "severity": it["severity"],
            "points": SEVERITY_POINTS[it["severity"]],
            "where": it["where"] or "未指明",
            "problem": it["problem"],
            "fix": it["fix"] or m["tip"],
            "why": m["why"],
        })
    items.sort(key=lambda x: -x["points"])

    prompt_issues = diagnose_prompt(prompt_text)

    return {
        "score": total,
        "grade": grade,
        "reliable": True,
        "dimensions": {
            c: {"name": DIM_META[c]["name"], "score": dim_scores[c],
                "deduction": capped[c], "weight": DIM_META[c]["weight"]}
            for c in DIM_ORDER
        },
        "items": items,
        "prompt_issues": prompt_issues,
        "prompt_scaffold": build_scaffold(prompt_text),
        "checklist": build_checklist(items, prompt_issues),
        "summary": build_summary(total, grade, dim_scores, counts),
        "grade_reason": reasons,
        "stats": {"n_issues": len(issues), "high": counts["high"],
                  "medium": counts["medium"], "low": counts["low"]},
        "meta": meta or {},
    }


def build_summary(total: float, grade: str, dim_scores: Dict[str, float],
                  counts: Dict[str, int]) -> str:
    if counts["high"] == 0 and counts["medium"] == 0 and counts["low"] == 0:
        return f"本次得分 {total}（{grade}），未检出明显问题。"
    worst = min(DIM_ORDER, key=lambda c: dim_scores[c])
    return (f"本次得分 {total}（{grade}）。"
            f"主要失分在「{DIM_META[worst]['name']}」，共扣 {100 - dim_scores[worst]:.0f} 分；"
            f"高危 {counts['high']} 条、中等 {counts['medium']} 条、轻微 {counts['low']} 条。")


# ============================================================
# 四、提示词层面的诊断（不依赖 B，纯规则可复现）
# ============================================================

def diagnose_prompt(text: str) -> List[Dict[str, str]]:
    t = (text or "").strip()
    out: List[Dict[str, str]] = []

    if not t:
        return [{"code": "empty", "level": "high",
                 "problem": "提示词为空", "suggestion": "先写清主体、场景、风格三件事"}]

    n = len(t)
    if n < 15:
        out.append({"code": "too_short", "level": "medium",
                    "problem": f"提示词过短（{n} 字）",
                    "suggestion": "补充主体动作、场景环境、风格参考"})
    if n > 180:
        out.append({"code": "too_long", "level": "high",
                    "problem": f"提示词过长（{n} 字），后半段大概率被模型忽略",
                    "suggestion": "压到 120 字以内，或拆成两轮生成"})

    hit = [w for w in VAGUE_WORDS if w in t]
    if hit:
        out.append({"code": "vague", "level": "medium",
                    "problem": "出现抽象形容词：" + "、".join(hit),
                    "suggestion": "换成可观察的具体描述，例如「高级感」→ 低饱和、大面积留白、单一光源"})

    if any(w in t for w in NEG_WORDS):
        out.append({"code": "negation", "level": "medium",
                    "problem": "使用了否定式描述（如「不要…」）",
                    "suggestion": "生图模型对否定词不敏感、常反向执行，改为正面描述你要什么"})

    if not CAPTION_PAT.search(t):
        out.append({"code": "no_frame", "level": "low",
                    "problem": "没有指定画幅比例",
                    "suggestion": "补上 16:9 / 4:3 / 1:1 等比例"})
    if not STYLE_PAT.search(t):
        out.append({"code": "no_style", "level": "medium",
                    "problem": "没有风格锚点",
                    "suggestion": "补一个风格参照：写实摄影 / 国潮插画 / 3D 渲染"})
    if not LIGHT_PAT.search(t):
        out.append({"code": "no_light", "level": "low",
                    "problem": "没有光影描述",
                    "suggestion": "补一句光源方向与色调，如「侧逆光、暖色调」"})
    return out


def build_scaffold(text: str) -> str:
    core = (text or "").strip() or "（在这里写主体与动作）"
    return (
        f"【主体】{core}\n"
        "【场景】\n"
        "【风格】\n"
        "【光影与色调】\n"
        "【构图与画幅】如 16:9，主体居中，大量留白\n"
        "【避免】只写一两条最关键的反向约束"
    )


def build_checklist(items: List[Dict[str, Any]], prompt_issues: List[Dict[str, str]],
                    limit: int = 8) -> List[str]:
    buf: List[str] = []
    for it in items:
        if it["fix"]:
            buf.append(f"复检：{it['fix']}")
    for p in prompt_issues:
        if p["level"] in ("high", "medium"):
            buf.append(f"改写：{p['suggestion']}")
    seen, out = set(), []
    for s in buf:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out[:limit]


# ============================================================
# 五、批量与对照实验（给「原始 vs 优化」那组数据用）
# ============================================================

def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def evaluate_batch(pairs: List[Tuple[Any, Any]]) -> List[Dict[str, Any]]:
    return [evaluate(r, p) for r, p in pairs]


def compare_runs(baseline: List[Dict[str, Any]],
                 optimized: List[Dict[str, Any]]) -> Dict[str, Any]:
    """两组 evaluate() 结果做对照。自动剔除 reliable=False 的样本。"""
    b = [r for r in baseline if r.get("reliable", True)]
    o = [r for r in optimized if r.get("reliable", True)]
    n = min(len(b), len(o))

    rows = []
    for c in DIM_ORDER:
        bm = _mean([r["dimensions"][c]["score"] for r in b])
        om = _mean([r["dimensions"][c]["score"] for r in o])
        rows.append({"维度": DIM_META[c]["name"],
                     "原始提示词": round(bm, 1),
                     "优化后": round(om, 1),
                     "提升": round(om - bm, 1)})

    bt, ot = _mean([r["score"] for r in b]), _mean([r["score"] for r in o])
    win = sum(1 for x, y in zip(b, o) if y["score"] > x["score"])

    return {
        "rows": rows,
        "baseline_mean": round(bt, 1),
        "optimized_mean": round(ot, 1),
        "delta": round(ot - bt, 1),
        "win_rate": round(win / n, 3) if n else 0.0,
        "n": n,
        "dropped": (len(baseline) - len(b)) + (len(optimized) - len(o)),
    }
