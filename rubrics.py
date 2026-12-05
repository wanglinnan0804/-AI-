# -*- coding: utf-8 -*-
"""
rubrics.py —— B 模块：四类幻觉检测量规（Rubrics）

职责
----
1. 定义四类幻觉 factual / attribute / adherence / design 的判定标准；
2. 定义严重度 high / medium / low 的判定标准；
3. 生成喂给多模态模型的结构化检测指令；
4. 把模型返回的原始结果归一化成 C 约定的 ``report["issues"]`` 结构（纯函数）；
5. 提供 ``validate_report`` 供自测与 C 联调时校验契约。

设计原则
--------
* 本文件**不调用模型、不发网络请求、不读写文件**，方便单测和组内评审。
* 模型输出一律视为不可信：所有字段都要过 ``normalize_issues()`` 兜底。
* 严格满足 C 提出的三条要求：
    1) ``issues`` 必须是数组，无问题返回 ``[]``，绝不返回 "未发现问题" 之类的字符串；
    2) ``problem`` 必填，缺失/为空的条目直接丢弃；
    3) ``severity`` 只用 high/medium/low，不输出 1-5 分制。

C 需要的 report 结构（字段名严格一致，B 会在后面附加若干额外键，C 可忽略）::

    {
        "image_path": str,
        "issues": [
            {"category": "factual|attribute|adherence|design",
             "severity": "high|medium|low",
             "where": str,
             "problem": str,
             "fix": str}
        ]
    }
"""

from __future__ import annotations

from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# 1. 四类幻觉量规
# ---------------------------------------------------------------------------

CATEGORIES: Dict[str, Dict[str, Any]] = {
    "factual": {
        "label": "事实性幻觉",
        "definition": (
            "画面出现与现实世界事实、常识或物理规律相矛盾的内容，"
            "且该内容并非提示词刻意要求的虚构 / 艺术设定。"
        ),
        "signals": [
            "史实、时代、地理、地标错误，出现不存在的建筑或品牌标识",
            "物理不可能：重力、反射、阴影、透视、水体流向自相矛盾",
            "文字乱码、错别字、伪造的招牌 / 票据 / 公式",
            "物种组合或人体解剖结构错误",
        ],
        "examples": [
            "要求画「唐代街景」却出现现代汽车与玻璃幕墙",
            "画面中的招牌文字为无意义乱码",
            "水面倒影与实物方向相反且无艺术化说明",
        ],
    },
    "attribute": {
        "label": "属性幻觉",
        "definition": (
            "画面中某个已存在实体的属性（数量、颜色、材质、尺寸、位置、状态、部件）"
            "与提示词描述不一致，或同一实体内部属性自相矛盾。"
        ),
        "signals": [
            "数量不符（要求 3 个却画 5 个）",
            "颜色 / 材质 / 形状 / 尺寸与提示词冲突",
            "多余或缺失的部件（六根手指、三条腿、多出的门窗）",
            "同一物体在不同区域呈现互相矛盾的属性",
        ],
        "examples": [
            "提示词写「红色陶瓷杯」，画面为蓝色玻璃杯",
            "人物一只手有 6 根手指",
            "要求「两只猫」，画面出现三只",
        ],
    },
    "adherence": {
        "label": "指令遵循 / 贴合度",
        "definition": (
            "未执行提示词中明确提出的要求，或违背了负面词（negative prompt）的约束。"
            "这是与「提示词优化」最相关的一类，直接反映优化后的提示词是否被生图模型正确理解。"
        ),
        "signals": [
            "关键主体、场景、动作或风格缺失",
            "明确指定的风格 / 光影 / 画质未体现",
            "负面词中禁止的元素仍然出现（水印、文字、多余人物等）",
            "把提示词里的否定修饰错误地当成主体（「不要」被当成「要」）",
        ],
        "examples": [
            "提示词含 no text, no watermark，画面右下角仍有水印",
            "要求「俯视构图」，实际为平视",
            "要求「赛博朋克夜景」，画面为白天写实街景",
        ],
    },
    "design": {
        "label": "设计与构图缺陷",
        "definition": (
            "既不违反事实也不违背指令，但从视觉设计与可用性角度看存在明显缺陷，"
            "影响成图作为交付物的质量。"
        ),
        "signals": [
            "主体被裁切、过小、被遮挡或重心严重偏移",
            "光影方向冲突、过曝 / 死黑、色彩脏乱",
            "留白与排版不适合后续使用（如海报无文字区）",
            "明显畸变、接缝、重复纹理、局部崩坏、低分辨率",
        ],
        "examples": [
            "主体人物头部被画面边缘切掉一半",
            "同一画面出现两个互相矛盾的主光源",
            "背景纹理出现明显拼接重复",
        ],
    },
}

CATEGORY_KEYS = tuple(CATEGORIES.keys())  # ('factual', 'attribute', 'adherence', 'design')
SEVERITY_LEVELS = ("high", "medium", "low")

SEVERITY_GUIDE: Dict[str, str] = {
    "high": "直接破坏核心语义或使成图不可用：主体错误、关键指令完全未执行、明显事实错误、严重结构崩坏。",
    "medium": "明显可见、影响观感或需重跑一次才能交付：属性偏差、局部多余元素、构图失衡、次要指令遗漏。",
    "low": "细微瑕疵，不影响整体可用性：轻微纹理不自然、边缘小瑕疵、可选修饰未完全体现。",
}

REQUIRED_ISSUE_FIELDS = ("category", "severity", "where", "problem", "fix")

# ---------------------------------------------------------------------------
# 2. 容错映射表（模型输出不可信，统一在此收敛）
# ---------------------------------------------------------------------------

CATEGORY_ALIASES: Dict[str, str] = {
    "factual": "factual", "fact": "factual", "facts": "factual",
    "hallucination": "factual", "knowledge": "factual",
    "事实": "factual", "事实性": "factual", "事实性幻觉": "factual",
    "事实错误": "factual", "常识错误": "factual",
    "attribute": "attribute", "attr": "attribute", "attributes": "attribute",
    "属性": "attribute", "属性幻觉": "attribute", "属性错误": "attribute",
    "adherence": "adherence", "alignment": "adherence", "instruction": "adherence",
    "instruction_following": "adherence", "prompt_adherence": "adherence",
    "compliance": "adherence", "following": "adherence",
    "遵循": "adherence", "指令遵循": "adherence", "指令遵循/贴合度": "adherence",
    "贴合度": "adherence", "一致性": "adherence", "提示词遵循": "adherence",
    "design": "design", "composition": "design", "aesthetic": "design",
    "aesthetics": "design", "layout": "design", "visual": "design",
    "设计": "design", "构图": "design", "设计构图": "design", "美学": "design", "排版": "design",
}

SEVERITY_ALIASES: Dict[str, str] = {
    "high": "high", "h": "high", "severe": "high", "critical": "high",
    "major": "high", "严重": "high", "高": "high", "高危": "high",
    "medium": "medium", "mid": "medium", "moderate": "medium", "m": "medium",
    "normal": "medium", "中": "medium", "中等": "medium", "一般": "medium",
    "low": "low", "l": "low", "minor": "low", "slight": "low", "trivial": "low",
    "轻微": "low", "低": "low",
    # 仅用于兜底：C 明确要求不要用 1-5 分制（归一化会失真），
    # 但模型偶尔会输出分制，这里统一收敛成三档，绝不再往外抛分制。
    "5": "high", "4": "high", "3": "medium", "2": "low", "1": "low",
}

# 兜底归类用的关键词（按优先级从上到下匹配）
_CATEGORY_HINTS = (
    ("factual", ("乱码", "错字", "错别字", "史实", "地标", "物理", "解剖", "不真实",
                 "不存在", "文字错误", "招牌文字", "反重力", "倒影")),
    ("attribute", ("颜色", "数量", "尺寸", "材质", "手指", "多余", "部件", "形状",
                   "大小", "只", "个数", "肢体")),
    ("design", ("构图", "裁切", "留白", "畸变", "重复纹理", "过曝", "光影冲突",
                "接缝", "美观", "排版", "崩坏")),
)

DEFAULT_WHERE = "整体画面"
_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


# ---------------------------------------------------------------------------
# 3. 检测指令（喂给多模态模型）
# ---------------------------------------------------------------------------

def build_detection_instruction(prompt: str) -> Dict[str, str]:
    """生成多模态审核指令，返回 ``{"system": ..., "user": ...}``。

    verifier.py 会把这两段拼成一条 user 消息 + 一张图片（OpenAI 兼容 content 格式），
    这样对不支持 system 角色的多模态端点也能直接用。
    """
    categories_text = "\n".join(
        "- {k}（{label}）：{definition}\n  典型信号：{signals}".format(
            k=k,
            label=v["label"],
            definition=v["definition"],
            signals="；".join(v["signals"][:3]),
        )
        for k, v in CATEGORIES.items()
    )
    severity_text = "\n".join(f"- {k}：{v}" for k, v in SEVERITY_GUIDE.items())

    schema = """{
  "issues": [
    {
      "category": "factual | attribute | adherence | design",
      "severity": "high | medium | low",
      "where": "问题在画面中的位置，例如 左上 / 主体面部 / 背景建筑 / 整体画面",
      "problem": "必填：具体描述你在这张图里看到了什么问题",
      "fix": "必填：可直接写进下一轮提示词的修复建议"
    }
  ],
  "repaired_prompt": "合并全部修复建议后、可直接用于重新生图的完整提示词；若无问题则原样返回原提示词"
}"""

    system = (
        "你是文生图结果的质量审核员。你会同时收到「生成时使用的提示词」和「生成的图片」，"
        "任务是按给定的四类幻觉量规找出画面中真实存在的问题，并给出可执行的提示词修复建议。"
        "你只输出一个 JSON 对象，不输出任何解释、前后缀或 Markdown 代码块。"
    )
    user = f"""请审核这张由下面提示词生成的图片。

【原始提示词】
{prompt}

【四类幻觉检测量规】
{categories_text}

【严重度判定标准】
{severity_text}

【输出格式】严格输出如下 JSON：
{schema}

【硬性要求】
1. 只报告图中确实可见的问题；不要臆测，不要为了凑数编造问题。
2. 若完全没有发现问题，"issues" 必须是空数组 []，绝对不要写 "未发现问题" 之类的字符串。
3. 每一条 issue 都必须有非空的 "problem"；没有 problem 的条目会被下游直接丢弃。
4. "severity" 只能取 high / medium / low，不要用 1-5 分制，也不要输出中文档位。
5. "category" 只能取上面四个英文枚举值之一。
6. "where" 描述问题在画面中的位置，便于后续写教学复盘报告。
7. "fix" 要写成可执行的提示词修改建议，例如：
   「明确指定主体为 two white cats，并在负面词中加入 extra cats, orange fur」。
8. "repaired_prompt" 必须是完整、可直接复制去重新生图的提示词，不是修改说明。
"""
    return {"system": system, "user": user}


# ---------------------------------------------------------------------------
# 4. 结果归一化（核心：保证 C 拿到的结构一定合法）
# ---------------------------------------------------------------------------

def _clean(value: Any) -> str:
    """把任意值转成去空白的字符串；None / 容器一律视为空。"""
    if value is None or isinstance(value, (dict, list, tuple, set, bool)):
        return ""
    return str(value).strip()


def _normalize_category(value: Any, problem: str = "") -> str:
    raw = _clean(value).lower()
    if raw in CATEGORY_KEYS:
        return raw
    if raw in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[raw]
    for alias, target in CATEGORY_ALIASES.items():
        if len(alias) >= 2 and alias in raw:
            return target
    # 模型没给合法类别时，用问题文本做一次启发式归类
    for target, keywords in _CATEGORY_HINTS:
        if any(k in problem for k in keywords):
            return target
    # 最宽泛的一类：与提示词要求不符
    return "adherence"


def _normalize_severity(value: Any) -> str:
    raw = _clean(value).lower()
    if raw in SEVERITY_LEVELS:
        return raw
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        n = int(value)
        return "high" if n >= 4 else ("medium" if n == 3 else "low")
    if raw in SEVERITY_ALIASES:
        return SEVERITY_ALIASES[raw]
    for alias, target in SEVERITY_ALIASES.items():
        if len(alias) >= 2 and alias in raw:
            return target
    return "medium"


def _fallback_fix(problem: str) -> str:
    return f"在提示词中明确排除该问题并补充对应约束：{problem}"


def normalize_issues(raw: Any) -> List[Dict[str, str]]:
    """把模型返回的任意形态结果归一化成 ``issues`` 列表。

    保证：一定返回 list（最差是 ``[]``）；每条都含 5 个约定字段；
    ``problem`` 非空；``category`` / ``severity`` 一定落在枚举内；按严重度排序。

    :param raw: 模型返回的 issues（list / dict / str / None 均可）
    """
    if isinstance(raw, dict):
        # 有些模型会把单条问题直接当成对象返回
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []

    result: List[Dict[str, str]] = []
    seen = set()
    for item in raw:
        # 容忍模型只给出一句话（此时把它当作 problem）
        if isinstance(item, str):
            item = {"problem": item}
        if not isinstance(item, dict):
            continue

        problem = (
            _clean(item.get("problem"))
            or _clean(item.get("issue"))
            or _clean(item.get("description"))
            or _clean(item.get("desc"))
        )
        if not problem:  # C 的第 2 条要求：没有 problem 的条目会被丢弃
            continue

        key = problem[:80]
        if key in seen:  # 去重
            continue
        seen.add(key)

        where = (
            _clean(item.get("where"))
            or _clean(item.get("location"))
            or _clean(item.get("position"))
            or DEFAULT_WHERE
        )
        fix = (
            _clean(item.get("fix"))
            or _clean(item.get("suggestion"))
            or _clean(item.get("repair"))
            or _fallback_fix(problem)
        )
        result.append({
            "category": _normalize_category(item.get("category"), problem),
            "severity": _normalize_severity(item.get("severity")),
            "where": where,
            "problem": problem,
            "fix": fix,
        })

    result.sort(key=lambda x: _SEVERITY_ORDER.get(x["severity"], 9))
    return result


def build_repaired_prompt(original_prompt: str, issues: List[Dict[str, str]]) -> str:
    """规则兜底：把 issues 里的修复建议合并成一份可重新生图的提示词。

    正常情况下 repaired_prompt 由多模态模型一次性给出；模型漏给 / 解析失败时，
    用本函数保证 B 仍然产出「修复提示词」，不会让下游拿到空值。
    """
    base = _clean(original_prompt)
    if not issues:
        return base  # 无问题时不做无意义改写

    high_medium = [i for i in issues if i["severity"] in ("high", "medium")]
    low = [i for i in issues if i["severity"] == "low"]
    picked = high_medium or issues

    lines = [base, "", "【修复约束 / Repair constraints】"]
    for idx, issue in enumerate(picked, 1):
        lines.append(f"{idx}. [{issue['category']}] {issue['fix']}")
    if low and high_medium:
        lines.append("【可选优化 / Optional】")
        for issue in low:
            lines.append(f"- {issue['fix']}")

    # 从 fix 里抽不出结构化负面词时，给一条通用兜底，避免水印 / 文字类问题复发
    joined = " ".join(i["fix"] for i in picked)
    if any(k in joined for k in ("水印", "文字", "watermark", "text", "logo", "签名")):
        lines.append("【负面词 / Negative prompt】watermark, signature, logo, text, extra objects")
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# 5. 契约校验（自测 / C 联调时直接用）
# ---------------------------------------------------------------------------

def validate_report(report: Any) -> List[str]:
    """校验 report 是否满足 C 的接口约定，返回错误列表（空列表表示合格）。"""
    errors: List[str] = []
    if not isinstance(report, dict):
        return ["report 必须是 dict"]

    if not isinstance(report.get("image_path"), str):
        errors.append("image_path 必须是 str")
    issues = report.get("issues")
    if not isinstance(issues, list):
        return errors + ["issues 必须是数组（无问题时应为 []，不能是字符串）"]

    for idx, item in enumerate(issues):
        tag = f"issues[{idx}]"
        if not isinstance(item, dict):
            errors.append(f"{tag} 必须是 dict")
            continue
        for field in REQUIRED_ISSUE_FIELDS:
            if field not in item:
                errors.append(f"{tag} 缺少字段 {field}")
        if not _clean(item.get("problem")):
            errors.append(f"{tag}.problem 不能为空（该条会被 C 丢弃）")
        if item.get("category") not in CATEGORY_KEYS:
            errors.append(f"{tag}.category 必须是 {CATEGORY_KEYS} 之一")
        if item.get("severity") not in SEVERITY_LEVELS:
            errors.append(f"{tag}.severity 必须是 {SEVERITY_LEVELS} 之一")
    return errors


__all__ = [
    "CATEGORIES", "CATEGORY_KEYS", "SEVERITY_LEVELS", "SEVERITY_GUIDE",
    "REQUIRED_ISSUE_FIELDS", "build_detection_instruction",
    "normalize_issues", "build_repaired_prompt", "validate_report",
]
