"""A 模块：提示词结构化优化引擎。

对外接口（D 只需要认这一个函数）：
    optimize(raw_prompt: str) -> list[dict]
    返回：[{"key": "standard", "version": "标准版", "text": "...", "negative": "..."}, ...]

设计要点：
1. 优先调用大模型做智能拆解与补全；
2. 任何异常（没配 Key、网络失败、JSON 解析失败）都自动降级到规则模板，
   保证 D 联调时界面永远不会因为 A 崩掉；
3. 三版固定为 标准版 / 艺术增强版 / 极简干净版。

作者：成员 A
"""

import json
import re
import urllib.error
import urllib.request

import config
from prompts.templates import (
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    STYLE_KEYWORDS,
    BASE_NEGATIVE,
    DEFAULT_SCENE,
    DEFAULT_COMPOSITION,
    DEFAULT_QUALITY,
    STOP_WORDS,
    VERSION_NAMES,
    SCORE_DETECTORS,
)


# ---------------------------------------------------------------------------
# 对外主函数
# ---------------------------------------------------------------------------
def optimize(raw_prompt: str) -> list[dict]:
    """把学生口语化输入优化成三版结构化提示词。

    Args:
        raw_prompt: 学生原始输入，例如 "画一个古风湖边亭子，好看一点"

    Returns:
        长度固定为 3 的列表，每版包含 key / version / text / negative。
    """
    raw_prompt = (raw_prompt or "").strip()
    if not raw_prompt:
        return _empty_versions("请输入设计想法")

    # 强制规则模式（调试用）
    if config.FORCE_RULE_MODE:
        return _with_scores(_rule_based_optimize(raw_prompt), raw_prompt)

    # 有 Key 才尝试调用大模型
    if config.API_KEY:
        try:
            return _with_scores(_llm_optimize(raw_prompt), raw_prompt)
        except Exception as exc:  # 任何异常都降级
            print(f"[A-optimizer] LLM 调用失败，降级到规则模式：{exc}")

    return _with_scores(_rule_based_optimize(raw_prompt), raw_prompt)


def score_prompt(prompt: str, negative: str = "") -> dict:
    """A 模块自研：提示词质量加权打分算法。

    对任意一条提示词，按 config.SCORE_WEIGHTS 的六个维度加权求总分（0~100）。
    每个维度按"命中的信号词数 / 达标命中数"计算覆盖率，再乘权重求和。
    权重与信号词表都可配置，不是写死的 if-else。

    Args:
        prompt:   提示词正文
        negative: 负面词（可选，参与"负面词"维度检测）

    Returns:
        {"总分": 82, "等级": "良好", "维度": {...}, "命中详情": {...}}
    """
    text = (prompt or "") + "，" + (negative or "")

    dim_scores = {}
    hit_details = {}
    total = 0.0
    weight_sum = 0.0

    for dim, detector in SCORE_DETECTORS.items():
        signals = detector["signals"]
        full_hits = detector["full_hits"]
        # 命中几个不同的信号词
        hits = [s for s in signals if s in text]
        coverage = min(len(hits) / full_hits, 1.0)
        weight = float(config.SCORE_WEIGHTS.get(dim, 0))

        dim_scores[dim] = round(coverage * 100, 1)
        hit_details[dim] = hits[:6]
        total += coverage * 100 * weight
        weight_sum += weight

    # 权重归一化：用户把权重改成任意数字都能正确工作
    final = round(total / weight_sum, 1) if weight_sum else 0.0
    grade = "待改进"
    for threshold, name in config.SCORE_GRADE:
        if final >= threshold:
            grade = name
            break

    return {"总分": final, "等级": grade, "维度": dim_scores, "命中详情": hit_details}


def _with_scores(versions: list[dict], raw_prompt: str) -> list[dict]:
    """给三版结果附上质量分（向后兼容：只加字段，不改原有字段）。"""
    for v in versions:
        v["质量分"] = score_prompt(v.get("text", ""), v.get("negative", ""))
    return versions


def compare_quality(raw_prompt: str, versions: list[dict]) -> dict:
    """对照实验用：原始提示词 vs 优化后各版的打分对比。D 可直接展示。"""
    before = score_prompt(raw_prompt)
    after = []
    for v in versions:
        s = v.get("质量分") or score_prompt(v.get("text", ""), v.get("negative", ""))
        after.append({
            "version": v.get("version", ""),
            "总分": s["总分"],
            "等级": s["等级"],
        })
    best = max((a["总分"] for a in after), default=0)
    return {
        "原始提示词": {"总分": before["总分"], "等级": before["等级"]},
        "优化后各版": after,
        "最高提升": round(best - before["总分"], 1),
    }


def analyze(raw_prompt: str) -> dict:
    """可选接口：只返回需求分析，不生成三版。

    D 若想在界面上展示"你的输入缺了什么"，可以调这个。
    """
    raw_prompt = (raw_prompt or "").strip()
    if not raw_prompt:
        return {"主体": "", "已有信息": [], "缺失维度": [], "补全策略": ""}

    if config.API_KEY and not config.FORCE_RULE_MODE:
        try:
            data = _request_llm(raw_prompt)
            return data.get("analysis", {})
        except Exception:
            pass

    return _rule_based_analysis(raw_prompt)


# ---------------------------------------------------------------------------
# 大模型路径
# ---------------------------------------------------------------------------
def _llm_optimize(raw_prompt: str) -> list[dict]:
    data = _request_llm(raw_prompt)
    versions = data.get("versions", [])
    if not isinstance(versions, list) or len(versions) < 3:
        raise ValueError("模型返回的 versions 不足 3 版")

    result = []
    for item in versions[:3]:
        key = str(item.get("key", "")).strip()
        if key not in VERSION_NAMES:
            key = ["standard", "artistic", "minimal"][len(result)]
        result.append({
            "key": key,
            "version": str(item.get("version", VERSION_NAMES[key])),
            "text": str(item.get("text", "")).strip(),
            "negative": str(item.get("negative", BASE_NEGATIVE)).strip(),
        })

    # 若模型少给了某版，用规则模式补齐
    if len(result) < 3:
        fallback = _rule_based_optimize(raw_prompt)
        have = {v["key"] for v in result}
        result.extend(v for v in fallback if v["key"] not in have)

    return result[:3]


def _request_llm(raw_prompt: str) -> dict:
    """调用 OpenAI 兼容接口，返回解析后的 JSON。"""
    payload = {
        "model": config.MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(raw_prompt=raw_prompt)},
        ],
        "temperature": config.TEMPERATURE,
        "max_tokens": config.MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }

    last_error = None
    for _ in range(config.MAX_RETRY + 1):
        try:
            response = _http_post(f"{config.BASE_URL.rstrip('/')}/chat/completions", payload)
            content = response["choices"][0]["message"]["content"]
            return _parse_json(content)
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"调用大模型失败（重试 {config.MAX_RETRY} 次）：{last_error}")


def _http_post(url: str, payload: dict) -> dict:
    """用标准库发 POST，避免额外依赖。"""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.API_KEY}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=config.TIMEOUT) as response:
        return json.loads(response.read().decode("utf-8"))


def _parse_json(text: str) -> dict:
    """清理模型输出，提取 JSON。"""
    if not text:
        raise ValueError("模型返回空内容")

    cleaned = text.strip()
    # 去掉 ```json ... ``` 包裹
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # 退而求其次：截取第一个 { 到最后一个 }
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start:end + 1])
        raise


# ---------------------------------------------------------------------------
# 规则降级路径（无 API Key 也能跑通）
# ---------------------------------------------------------------------------
def _rule_based_optimize(raw_prompt: str) -> list[dict]:
    analysis = _rule_based_analysis(raw_prompt)
    subject = analysis["主体"]
    style = analysis.get("风格", "自然写实风格")

    # 检测是否是古风/传统题材，用于补充"避免时代错乱"的负面词
    is_traditional = any(k in raw_prompt for k in ("古风", "国风", "中式", "山水", "工笔", "非遗", "纹样"))
    extra_negative = "，现代物体，时代错乱" if is_traditional else ""

    standard = (
        f"{subject}，{DEFAULT_SCENE}，{DEFAULT_COMPOSITION}，"
        f"{style}，{DEFAULT_QUALITY}"
    )
    artistic = (
        f"{subject}，{style}，氛围感强烈，光影层次丰富，"
        f"色彩和谐，电影级质感，构图讲究，8K，超细节，意境深远"
    )
    minimal = f"{subject}，{style}，主体清晰"

    return [
        {
            "key": "standard",
            "version": VERSION_NAMES["standard"],
            "text": standard,
            "negative": BASE_NEGATIVE,
        },
        {
            "key": "artistic",
            "version": VERSION_NAMES["artistic"],
            "text": artistic,
            "negative": BASE_NEGATIVE + extra_negative,
        },
        {
            "key": "minimal",
            "version": VERSION_NAMES["minimal"],
            "text": minimal,
            "negative": "畸形，多余物体，模糊",
        },
    ]


def _rule_based_analysis(raw_prompt: str) -> dict:
    """简单规则：提取主体 + 匹配风格 + 标记缺失维度。"""
    subject = raw_prompt
    for word in STOP_WORDS:
        subject = subject.replace(word, "")
    subject = re.sub(r"[，,。！!？?\s]+", " ", subject).strip()
    if not subject:
        subject = raw_prompt.strip()

    matched_style = ""
    matched_keywords = []
    for keyword, style_desc in STYLE_KEYWORDS.items():
        if keyword in raw_prompt:
            matched_style = style_desc
            matched_keywords.append(keyword)

    existing = list(matched_keywords)
    if subject and subject != raw_prompt.strip():
        existing.insert(0, subject)

    all_dims = ["时间", "天气", "构图", "风格", "光影", "画质", "负面词"]
    missing = [d for d in all_dims if d not in raw_prompt]

    return {
        "主体": subject,
        "风格": matched_style,
        "已有信息": existing,
        "缺失维度": missing,
        "补全策略": "保留原始主题，补全场景、构图、光影与画质参数，并添加负面词约束",
    }


def _empty_versions(reason: str) -> list[dict]:
    return [
        {
            "key": key,
            "version": VERSION_NAMES[key],
            "text": reason,
            "negative": "",
        }
        for key in ("standard", "artistic", "minimal")
    ]


# ---------------------------------------------------------------------------
# 自测
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test = "画一个古风湖边亭子，好看一点"
    print("输入：", test)
    print("需求分析：", json.dumps(analyze(test), ensure_ascii=False, indent=2))
    versions = optimize(test)
    print("三版优化结果：")
    print(json.dumps(versions, ensure_ascii=False, indent=2))
    print("\n质量对比（原始 vs 优化后）：")
    print(json.dumps(compare_quality(test, versions), ensure_ascii=False, indent=2))
