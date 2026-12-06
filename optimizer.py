"""A 模块：通用对话式提示词优化引擎。

不再只面向"画画"，也不做没有意义的数字打分。
核心流程：
    用户说一句想法 → A 识别任务类型 → A 追问关键空白 →
    用户回答 → 生成三版结构化提示词 → 用户用大白话继续改 →
    改槽位、对比、合并、撤销，全程保留操作轨迹。

对外接口（D 只需认这两个）：
    analyze(raw_prompt) -> dict               诊断
    optimize(raw_prompt, answers=None) -> list[dict]   三版提示词

版本字典字段：
    key / version / slots / text / negative / 任务 / 检查 / 轨迹

作者：成员 A
"""

import copy
import json
import re
import sys
import urllib.request

import config
from prompts.templates import (
    TASK_SCHEMAS,
    DEFAULT_PROFILE,
    STYLE_KEYWORDS,
    BASE_NEGATIVE,
    STOP_WORDS,
    PROFILE_SYSTEM,
    PROFILE_USER,
    CLARIFY_V2_SYSTEM,
    CLARIFY_V2_USER,
    GENERATE_V2_SYSTEM,
    GENERATE_V2_USER,
    REVISE_V2_SYSTEM,
    REVISE_V2_USER,
    VAGUE_WORDS,
    VAGUE_WORDS_V2,
    CONFLICT_PAIRS,
    CONFLICT_PAIRS_V2,
)

VERSION_NAMES = {
    "standard": "标准版",
    "pro": "专业增强版",
    "minimal": "极简版",
}

# 三版不是"多几条少几条"，而是三种不同用法
VERSION_PURPOSE = {
    "standard": "完整稳妥版：每一项都写清楚，适合直接用",
    "pro": "严格可执行版：换成执行要求 + 验收标准，适合正式任务",
    "minimal": "一句话极简版：所有要求压成一句，适合快速试跑",
}


# ---------------------------------------------------------------------------
# 底层：模型调用与降级
# ---------------------------------------------------------------------------
def _http_post(url: str, payload: dict) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {config.API_KEY}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=config.TIMEOUT) as response:
        return json.loads(response.read().decode("utf-8"))


def _parse_json(text: str) -> dict:
    if not text:
        raise ValueError("模型返回空内容")
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start:end + 1])
        raise


def _ask(system: str, user: str, temperature: float = 0.3) -> dict:
    """统一的大模型请求入口；没配 Key 时由调用方降级。"""
    payload = {
        "model": config.MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": config.MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }
    last_error = None
    for _ in range(config.MAX_RETRY + 1):
        try:
            response = _http_post(f"{config.BASE_URL.rstrip('/')}/chat/completions", payload)
            return _parse_json(response["choices"][0]["message"]["content"])
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"模型调用失败：{last_error}")


def _llm_ready() -> bool:
    return bool(config.API_KEY) and not config.FORCE_RULE_MODE


# ---------------------------------------------------------------------------
# 任务识别：不预设任务类型
# ---------------------------------------------------------------------------
def normalize_profile(profile: dict | None, raw_prompt: str = "") -> dict:
    """前端可能只传任务和槽位，这里补齐必需字段，避免接口报错。"""
    if not profile or not profile.get("槽位"):
        return detect_profile(raw_prompt)
    result = dict(profile)
    result.setdefault("任务", "通用任务")
    result.setdefault("来源", "前端传入")
    if not result.get("核心槽位"):
        result["核心槽位"] = list(result["槽位"])[:1]
    return result


def detect_profile(raw_prompt: str) -> dict:
    """识别用户想做什么，并给出这个任务该补哪些信息。"""
    raw_prompt = (raw_prompt or "").strip()
    lower = raw_prompt.lower()

    # 优先用模型动态识别，能覆盖没见过的任务
    if _llm_ready():
        try:
            data = _ask(PROFILE_SYSTEM, PROFILE_USER.format(raw_prompt=raw_prompt))
            task = str(data.get("任务类型", "")).strip()
            slots = data.get("槽位") or {}
            normalized = {}
            for name, info in slots.items():
                if isinstance(info, dict):
                    normalized[str(name)] = {
                        "说明": str(info.get("说明", "")),
                        "选项": [str(x) for x in (info.get("选项") or [])][:4],
                    }
                else:
                    normalized[str(name)] = {"说明": str(info), "选项": []}
            if len(normalized) >= 3:
                core = [str(x) for x in (data.get("核心槽位") or []) if str(x) in normalized]
                return {
                    "任务": task or "通用任务",
                    "槽位": normalized,
                    "核心槽位": core or list(normalized)[:1],
                    "来源": "模型识别",
                }
        except Exception as exc:
            print(f"[A-optimizer] 任务识别失败，改用内置规则：{exc}")

    # 规则兜底：按命中词的"分量"选任务，避免一个"写"字把编程误判成写作
    best_key, best_score = None, 0
    for key, schema in TASK_SCHEMAS.items():
        score = 0
        for word in schema["识别词"]:
            if word in raw_prompt or word.lower() in lower:
                score += max(1, len(word))
        if score > best_score:
            best_key, best_score = key, score
    if best_key:
        schema = TASK_SCHEMAS[best_key]
        return {
            "任务": schema["名称"],
            "槽位": {name: {"说明": info[0], "选项": list(info[1])}
                    for name, info in schema["槽位"].items()},
            "核心槽位": list(schema["核心槽位"]),
            "来源": "内置任务库",
        }

    return {
        "任务": DEFAULT_PROFILE["名称"],
        "槽位": {name: {"说明": info[0], "选项": list(info[1])}
                for name, info in DEFAULT_PROFILE["槽位"].items()},
        "核心槽位": list(DEFAULT_PROFILE["核心槽位"]),
        "来源": "通用兜底",
    }


def clarify(raw_prompt: str, profile: dict | None = None) -> list[dict]:
    """A 主动追问：这个任务还缺哪些关键信息。"""
    profile = profile or detect_profile(raw_prompt)
    diagnostics = analyze(raw_prompt, profile)

    if _llm_ready():
        try:
            data = _ask(
                CLARIFY_V2_SYSTEM,
                CLARIFY_V2_USER.format(
                    raw_prompt=raw_prompt,
                    task=profile["任务"],
                    slots=json.dumps(profile["槽位"], ensure_ascii=False),
                    known=json.dumps(diagnostics.get("已有信息", []), ensure_ascii=False),
                ),
            )
            questions = []
            for item in (data.get("问题") or [])[:3]:
                slot = str(item.get("槽位", ""))
                if slot not in profile["槽位"]:
                    continue
                questions.append({
                    "槽位": slot,
                    "问题": str(item.get("问题", "")),
                    "选项": [str(x) for x in (item.get("选项") or [])][:4],
                    "为什么问": str(item.get("为什么问", "")),
                })
            if questions:
                return questions
        except Exception as exc:
            print(f"[A-optimizer] 追问生成失败，改用内置规则：{exc}")

    # 规则兜底：优先问还没提到的槽位
    questions = []
    for name, info in profile["槽位"].items():
        if name in diagnostics["已有信息"]:
            continue
        questions.append({
            "槽位": name,
            "问题": f"{info['说明']}？",
            "选项": list(info["选项"]),
            "为什么问": "补齐后提示词才具体、可执行",
        })
        if len(questions) >= 3:
            break
    return questions


def analyze(raw_prompt: str, profile: dict | None = None) -> dict:
    """诊断：识别主体、已有信息、问题清单，不生成、不打分。"""
    raw_prompt = (raw_prompt or "").strip()
    profile = normalize_profile(profile, raw_prompt)
    if not raw_prompt:
        return {"任务": profile["任务"], "主体": "", "已有信息": [], "问题清单": [],
                "缺失维度": [], "补全策略": ""}

    subject = _extract_subject(raw_prompt)
    known = [name for name in profile["槽位"] if name in raw_prompt]
    # 核心槽位一般就是主体，用户说出来不等于会写出"主体"两个字
    if subject and profile.get("核心槽位"):
        known.append(profile["核心槽位"][0])
    for name, info in profile["槽位"].items():
        if any(str(opt) in raw_prompt for opt in info.get("选项", []) if str(opt)):
            known.append(name)
    for word, style in STYLE_KEYWORDS.items():
        if word in raw_prompt:
            known.append(word)
            known.append("风格")

    problems = []
    for name in profile["槽位"]:
        if name not in raw_prompt:
            problems.append({"类型": "缺失", "内容": f"没说清{name}", "影响": f"缺了{name}，AI 只能自己猜"})
    for word in VAGUE_WORDS_V2:
        if word in raw_prompt:
            problems.append({"类型": "模糊", "内容": f"「{word}」太笼统", "影响": "AI 不知道具体要什么"})
    problems.extend(_check_conflicts(raw_prompt, profile))
    problems = _dedup(problems)

    return {
        "任务": profile["任务"],
        "主体": subject,
        "已有信息": _dedup_strings(known),
        "问题清单": problems[:6],
        "缺失维度": [p["内容"].replace("没说清", "") for p in problems if p["类型"] == "缺失"],
        "补全策略": f"先追问{'、'.join(list(profile['槽位'])[:3])}，再按回答生成三版",
        "槽位定义": profile["槽位"],
        "任务来源": profile.get("来源", ""),
    }


def _extract_subject(raw_prompt: str) -> str:
    subject = raw_prompt
    for word in STOP_WORDS:
        subject = subject.replace(word, "")
    subject = re.sub(r"[，,。！!？?\s]+", " ", subject).strip(" ，。")
    return subject or raw_prompt.strip()


def _dedup(items: list) -> list:
    seen, result = set(), []
    for item in items:
        key = (item.get("类型"), item.get("内容"))
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _dedup_strings(items: list) -> list:
    seen, result = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


# ---------------------------------------------------------------------------
# 一致性检查：替代无意义的数字打分
# ---------------------------------------------------------------------------
def _check_conflicts(text: str, profile: dict | None = None) -> list[str]:
    found = []
    for group_a, group_b, desc in CONFLICT_PAIRS_V2:
        if any(k in text for k in group_a) and any(k in text for k in group_b):
            found.append(desc)
    if profile and "绘画" in profile.get("任务", ""):
        for group_a, group_b, desc in CONFLICT_PAIRS:
            if any(k in text for k in group_a) and any(k in text for k in group_b):
                found.append(desc)
    return _dedup_strings(found)


def check(text: str, negative: str = "", profile: dict | None = None) -> list[str]:
    """只报真实问题，不给分：冲突、空话、缺主体。"""
    issues = []
    for desc in _check_conflicts(text, profile):
        issues.append(f"自相矛盾：{desc}")
    vague = [w for w in VAGUE_WORDS_V2 if w in text]
    if vague:
        issues.append(f"空话没落地：{'、'.join(vague[:2])}")
    if not text.strip():
        issues.append("提示词是空的")
    return issues


# ---------------------------------------------------------------------------
# 槽位与渲染
# ---------------------------------------------------------------------------
def _classify_phrase(phrase: str, profile: dict) -> str:
    """判断一个短语属于哪个槽位。"""
    core = profile["核心槽位"][0] if profile.get("核心槽位") else "主体"
    if not profile["槽位"]:
        return core
    best, best_hit = None, 0
    for name, info in profile["槽位"].items():
        hit = 0
        if name in phrase:
            hit += 2
        for word in [name] + list(info.get("选项", [])):
            if word and (word in phrase or phrase in word):
                hit += 1
        for word in re.findall(r"[\u4e00-\u9fa5]{2,6}", str(info.get("说明", ""))):
            if word in phrase:
                hit += 1
        if hit > best_hit:
            best, best_hit = name, hit
    return best or "其他"


def slots_from_text(text: str, negative: str, profile: dict) -> dict:
    """把一段提示词拆成结构化槽位，方便后续局部编辑。"""
    slots = {name: [] for name in profile["槽位"]}
    slots.setdefault("其他", [])
    phrases = [p.strip() for p in re.split(r"[，,；;\n]", text) if p.strip()]
    for idx, phrase in enumerate(phrases):
        if idx == 0:
            target = profile["核心槽位"][0] if profile.get("核心槽位") else "主体"
        else:
            target = _classify_phrase(phrase, profile)
        slots.setdefault(target, []).append(phrase)
    if negative:
        slots.setdefault("负面词", [])
        slots["负面词"] = [p.strip() for p in re.split(r"[，,]", negative) if p.strip()]
    return slots


def render(slots: dict, profile: dict, negative: str = "") -> str:
    """把槽位渲染成完整提示词。绘画走关键词串，其他任务走分块说明。"""
    core = profile.get("核心槽位") or list(slots)[:1]
    ordered = list(core) + [k for k in slots if k not in core and k != "负面词"]
    is_image = "绘画" in profile.get("任务", "") or "图片" in profile.get("任务", "")
    parts = []
    for name in ordered:
        values = [v.strip() for v in (slots.get(name) or []) if str(v).strip()]
        if not values:
            continue
        if is_image:
            parts.append("，".join(values))
        else:
            parts.append(f"【{name}】{'；'.join(values)}")
    return "\n".join(parts) if not is_image else "，".join(parts)


# ---------------------------------------------------------------------------
# 生成三版
# ---------------------------------------------------------------------------
def optimize(raw_prompt: str, answers: dict | None = None, profile: dict | None = None) -> list[dict]:
    """生成三版结构化提示词。answers 是用户在追问环节填的回答。"""
    raw_prompt = (raw_prompt or "").strip()
    if not raw_prompt:
        return _empty_versions("请先写下你的想法")
    profile = normalize_profile(profile, raw_prompt)
    answers = {k: str(v).strip() for k, v in (answers or {}).items() if str(v).strip()}

    if _llm_ready():
        try:
            data = _ask(
                GENERATE_V2_SYSTEM,
                GENERATE_V2_USER.format(
                    raw_prompt=raw_prompt,
                    task=profile["任务"],
                    slots=json.dumps(profile["槽位"], ensure_ascii=False),
                    answers=json.dumps(answers, ensure_ascii=False),
                ),
                temperature=0.6,
            )
            raw_versions = data.get("versions") or []
            if len(raw_versions) >= 3:
                result = []
                for item in raw_versions[:3]:
                    key = str(item.get("key", ""))
                    if key not in VERSION_NAMES:
                        key = ["standard", "pro", "minimal"][len(result)]
                    slots = item.get("slots") or slots_from_text(
                        str(item.get("text", "")), str(item.get("negative", "")), profile)
                    text = str(item.get("text", "")).strip() or render(slots, profile)
                    result.append(_make_version(key, text, str(item.get("negative", "")).strip(),
                                                slots, profile, "模型生成"))
                return result
        except Exception as exc:
            print(f"[A-optimizer] 模型生成失败，改用内置规则：{exc}")

    return _rule_versions(raw_prompt, answers, profile)


def _rule_versions(raw_prompt: str, answers: dict, profile: dict) -> list[dict]:
    """规则降级：按槽位拼三版，不写死具体领域内容。"""
    subject = _extract_subject(raw_prompt)
    core = profile["核心槽位"][0] if profile.get("核心槽位") else "主体"
    base_slots = {name: [] for name in profile["槽位"]}
    base_slots[core] = [subject or raw_prompt.strip()]
    for name, value in answers.items():
        if name in base_slots:
            base_slots[name] = [p.strip() for p in re.split(r"[，,]", value) if p.strip()]
        else:
            base_slots.setdefault(name, []).append(value)
    for name, info in profile["槽位"].items():
        if not base_slots.get(name) and info.get("选项"):
            base_slots[name] = [info["选项"][0]]

    negative = "，".join(base_slots.pop("负面词", [])) if "负面词" in base_slots else ""

    standard = copy.deepcopy(base_slots)

    # 专业版：不是标准版多加几条，而是换一种写法——执行要求 + 验收标准。
    pro = {core: list(base_slots.get(core, []))}
    details = [
        f"{name}：{'；'.join(str(x) for x in vals)}"
        for name, vals in base_slots.items()
        if name != core and vals
    ]
    if details:
        pro["执行要求"] = details[:5]
    pro["验收标准"] = [
        "结果里能逐条找到上面的要求",
        "不出现互相矛盾或空泛的描述",
    ]

    # 极简版：把全部要求压成一句话，可以直接复制去试跑。
    one_line = [subject or raw_prompt.strip()]
    for name, vals in base_slots.items():
        if name != core and vals:
            one_line.append(f"{name}{'、'.join(str(x) for x in vals)}")
    if negative:
        one_line.append(f"不要{negative}")
    minimal = {core: ["，".join(one_line)]}

    return [
        _make_version("standard", render(standard, profile, negative), negative,
                      standard, profile, "内置规则"),
        _make_version("pro", render(pro, profile, negative), negative,
                      pro, profile, "内置规则"),
        _make_version("minimal", render(minimal, profile, negative), negative,
                      minimal, profile, "内置规则"),
    ]


def _make_version(key: str, text: str, negative: str, slots: dict, profile: dict,
                  source: str) -> dict:
    snapshot = {
        "轮次": 0, "动作": "生成", "文本": text, "负面词": negative,
        "slots": copy.deepcopy(slots), "说明": f"{VERSION_NAMES[key]}｜{source}",
    }
    return {
        "key": key,
        "version": VERSION_NAMES[key],
        "定位": VERSION_PURPOSE.get(key, ""),
        "任务": profile.get("任务", "通用任务"),
        "槽位定义": profile.get("槽位", {}),
        "slots": slots,
        "text": text,
        "negative": negative,
        "检查": check(text, negative, profile),
        "轨迹": [snapshot],
    }


def _empty_versions(reason: str) -> list[dict]:
    return [{
        "key": key, "version": name, "任务": "", "槽位定义": {}, "slots": {},
        "text": reason, "negative": "", "检查": [], "轨迹": [],
    } for key, name in VERSION_NAMES.items()]


# ---------------------------------------------------------------------------
# 对话式改写：用户说人话，A 改对应槽位
# ---------------------------------------------------------------------------
def revise(version: dict, instruction: str, raw_prompt: str = "",
           profile: dict | None = None) -> dict:
    """按用户指令改一版提示词，返回新版本（原版本不变）。"""
    instruction = (instruction or "").strip()
    if not instruction:
        return version
    profile = profile or {
        "任务": version.get("任务", "通用任务"),
        "槽位": version.get("槽位定义") or {},
        "核心槽位": list(version.get("slots", {}))[:1],
    }
    result = copy.deepcopy(version)

    if _llm_ready():
        try:
            data = _ask(
                REVISE_V2_SYSTEM,
                REVISE_V2_USER.format(
                    raw_prompt=raw_prompt, task=profile["任务"],
                    candidate=result.get("text", ""),
                    slots=json.dumps(result.get("slots", {}), ensure_ascii=False),
                    negative=result.get("negative", ""),
                    instruction=instruction,
                ),
                temperature=0.4,
            )
            new_slots = {str(k): [str(x) for x in (v or []) if str(x).strip()]
                         for k, v in (data.get("槽位") or {}).items()}
            if new_slots:
                changed = [str(x) for x in (data.get("changed") or [])][:5]
                negative = str(data.get("negative", result.get("negative", ""))).strip()
                return _commit(result, new_slots, negative, profile, instruction,
                               changed or [f"按你的要求：{instruction}"])
        except Exception as exc:
            print(f"[A-optimizer] 模型改写失败，改用槽位规则：{exc}")

    new_slots, changed = _rule_revise(copy.deepcopy(result.get("slots", {})),
                                      instruction, profile)
    return _commit(result, new_slots, result.get("negative", ""), profile,
                   instruction, changed)


def _rule_revise(slots: dict, instruction: str, profile: dict) -> tuple[dict, list[str]]:
    """规则改写：解析"去掉/改成/更X一点/加"四类指令，只动对应槽位。"""
    changed = []

    # 1. 删：去掉 / 不要 / 删除 / 移除
    for match in re.findall(r"(?:去掉|不要|删除|移除)([^，。；、,]+)", instruction):
        token = match.strip()
        if not token:
            continue
        for name in list(slots):
            before = list(slots[name])
            slots[name] = [p for p in before if token not in p]
            if len(slots[name]) != len(before):
                changed.append(f"删掉了「{token}」")

    # 2. 显式槽位替换：受众改成大学生 / 风格换成赛博朋克
    for name in list(slots):
        for pattern in (rf"{name}(?:改成|换成|改为|设为)([^，。；、,]+)",
                        rf"把{name}(?:改成|换成|改为|设为)([^，。；、,]+)"):
            for value in re.findall(pattern, instruction):
                value = value.strip()
                if value:
                    slots[name] = [value]
                    changed.append(f"{name}改成「{value}」")

    # 3. "更X一点 / 偏X / 太X了" → 找到对应槽位替换
    keywords = re.findall(r"(?:更|偏)([\u4e00-\u9fa5A-Za-z0-9]{1,10})(?:一点|一些)", instruction)
    keywords += re.findall(r"太([\u4e00-\u9fa5A-Za-z0-9]{1,10})了", instruction)
    for keyword in keywords:
        keyword = keyword.strip()
        if not keyword or keyword in ("你的", "这样", "那个"):
            continue
        target = _classify_phrase(keyword, profile)
        if target in slots:
            if slots[target]:
                slots[target][-1] = keyword
            else:
                slots[target].append(keyword)
            changed.append(f"{target}调成「{keyword}」")
            break

    # 4. 加：加 / 补 / 想要 / 希望
    for match in re.findall(r"(?:加|补|加上|补上|想要|希望)([^，。；、,]+)", instruction):
        phrase = match.strip()
        if not phrase:
            continue
        target = _classify_phrase(phrase, profile)
        slots.setdefault(target, [])
        if phrase not in slots[target]:
            slots[target].append(phrase)
            changed.append(f"{target}补上「{phrase}」")

    if not changed:
        changed = [f"已记下你的要求：{instruction}"]
    return slots, changed


def _commit(version: dict, slots: dict, negative: str, profile: dict,
            action: str, changed: list[str]) -> dict:
    version["_redo_stack"] = []  # 产生新修改后，重做栈作废
    text = render(slots, profile, negative)
    version["slots"] = slots
    version["negative"] = negative
    version["text"] = text
    version["检查"] = check(text, negative, profile)
    version.setdefault("轨迹", []).append({
        "轮次": len(version.get("轨迹", [])),
        "动作": action,
        "文本": text,
        "负面词": negative,
        "slots": copy.deepcopy(slots),
        "说明": "；".join(changed)[:160],
    })
    return version


def undo(version: dict) -> dict:
    """撤销上一轮修改，回到上一个状态。"""
    result = copy.deepcopy(version)
    trace = result.get("轨迹", [])
    if len(trace) < 2:
        result["撤销说明"] = "已经是最初版本，没有可撤销的修改"
        return result
    popped = trace.pop()
    result.setdefault("_redo_stack", []).append(popped)
    previous = trace[-1]
    result["slots"] = copy.deepcopy(previous["slots"])
    result["text"] = previous["文本"]
    result["negative"] = previous.get("负面词", "")
    result["检查"] = check(result["text"], result["negative"],
                           {"任务": result.get("任务", "")})
    result["撤销说明"] = f"已回到第 {previous['轮次']} 轮"
    return result


def redo(version: dict) -> dict:
    """把刚才撤销掉的那一步再拿回来。"""
    result = copy.deepcopy(version)
    stack = result.get("_redo_stack", [])
    if not stack:
        result["重做说明"] = "没有可重做的修改"
        return result
    state = stack.pop()
    result["slots"] = copy.deepcopy(state["slots"])
    result["text"] = state["文本"]
    result["negative"] = state.get("负面词", "")
    result["轨迹"].append(state)
    result["检查"] = check(result["text"], result["negative"],
                           {"任务": result.get("任务", "")})
    result["重做说明"] = f"已恢复到第 {state['轮次']} 轮"
    return result


def add_custom_slot(version: dict, name: str, value: str) -> dict:
    """用户自己加一项要求（内置槽位不够用时）。"""
    name, value = (name or "").strip(), (value or "").strip()
    if not name or not value:
        return version
    profile = {
        "任务": version.get("任务", "通用任务"),
        "槽位": version.get("槽位定义") or {},
        "核心槽位": list(version.get("slots", {}))[:1],
    }
    slots = copy.deepcopy(version.get("slots", {}))
    definition = dict(profile["槽位"])
    definition[name] = {"说明": name, "选项": []}
    slots.setdefault(name, [])
    slots[name].append(value)
    version["槽位定义"] = definition
    return _commit(version, slots, version.get("negative", ""), profile,
                   f"新增要求：{name}", [f"你加了「{name}：{value}」"])


def conflict_options(version: dict) -> list[dict]:
    """查出提示词里互相打架的要求，给用户二选一，而不是系统替他决定。"""
    text = version.get("text", "")
    options = []
    all_pairs = CONFLICT_PAIRS_V2 + (
        CONFLICT_PAIRS if "绘画" in version.get("任务", "") else [])
    for group_a, group_b, desc in all_pairs:
        hit_a = [k for k in group_a if k in text]
        hit_b = [k for k in group_b if k in text]
        if hit_a and hit_b:
            options.append({"描述": desc, "保留A": hit_a, "保留B": hit_b})
    return options


def resolve_conflict(version: dict, desc: str, keep: str) -> dict:
    """按用户选择消解冲突：保留一边，删掉另一边的短语。"""
    option = next((o for o in conflict_options(version) if o["描述"] == desc), None)
    if option is None:
        return version
    drop = option["保留B"] if keep == "A" else option["保留A"]
    slots = copy.deepcopy(version.get("slots", {}))
    removed = []
    for name in list(slots):
        kept = []
        for phrase in slots[name]:
            if not any(k in phrase for k in drop):
                kept.append(phrase)
                continue
            # 短语里可能同时有要保留和要删的词，只删冲突那一半，不整段丢
            new_phrase = phrase
            for keyword in drop:
                new_phrase = new_phrase.replace(keyword, "")
            new_phrase = re.sub(r"(?:同时|并且|并|、|，){2,}", "，", new_phrase)
            new_phrase = new_phrase.strip("， 、")
            if new_phrase:
                kept.append(new_phrase)
                removed.append(f"{phrase}→{new_phrase}")
            else:
                removed.append(phrase)
        slots[name] = kept
    profile = {
        "任务": version.get("任务", "通用任务"),
        "槽位": version.get("槽位定义") or {},
        "核心槽位": list(version.get("slots", {}))[:1],
    }
    return _commit(version, slots, version.get("negative", ""), profile,
                   "消解冲突", [f"按你的选择保留{keep}边，删掉：{'、'.join(removed[:3])}"]
                   or [f"按你的选择保留{keep}边"])


# ---------------------------------------------------------------------------
# 两版对比与拼接
# ---------------------------------------------------------------------------
def compare(a: dict, b: dict) -> dict:
    """逐槽位对比两版，不打分，只列差异。"""
    slots_a, slots_b = a.get("slots", {}), b.get("slots", {})
    rows = []
    for name in list(dict.fromkeys(list(slots_a) + list(slots_b))):
        va, vb = list(slots_a.get(name, [])), list(slots_b.get(name, []))
        if va == vb:
            continue
        rows.append({
            "槽位": name,
            "A": va, "B": vb,
            "只在A": [x for x in va if x not in vb],
            "只在B": [x for x in vb if x not in va],
        })
    return {"A": a.get("version", ""), "B": b.get("version", ""), "差异": rows}


def merge(a: dict, b: dict, choose: dict | None = None) -> dict:
    """按用户选择，从两版各取槽位拼成一版。"""
    choose = choose or {}
    a_slots, b_slots = a.get("slots", {}), b.get("slots", {})
    names = list(dict.fromkeys(list(a_slots) + list(b_slots)))
    new_slots, taken = {}, []
    for name in names:
        source = choose.get(name, "A")
        value = b_slots.get(name, []) if source == "B" else a_slots.get(name, [])
        if value:
            new_slots[name] = list(value)
            taken.append(f"{name}取{source}版")
    profile = {
        "任务": a.get("任务", "通用任务"),
        "槽位": a.get("槽位定义") or {},
        "核心槽位": list(a_slots)[:1],
    }
    merged = copy.deepcopy(a)
    merged["key"] = "merged"
    merged["version"] = "我的拼接版"
    return _commit(merged, new_slots, a.get("negative", ""), profile,
                   "拼接两版", taken or ["两版内容相同"])


def get_version(versions: list[dict], key: str) -> dict | None:
    return next((v for v in versions if v.get("key") == key), None)


# ---------------------------------------------------------------------------
# 命令行交互演示：python optimizer.py interactive
# ---------------------------------------------------------------------------
def run_interactive_demo():
    print("=== A 模块 · 对话式提示词优化演示 ===\n")
    raw = input("随便说一句你想让 AI 做的事：").strip() or "画一个古风湖边亭子"
    profile = detect_profile(raw)
    print(f"\n我识别到任务：{profile['任务']}（{profile['来源']}）")

    print("\n我先问几个问题，直接回车跳过：")
    answers = {}
    for q in clarify(raw, profile):
        print(f"\n{q['槽位']}：{q['问题']}")
        if q["选项"]:
            print("  可选：" + " / ".join(q["选项"]))
        value = input("  你的回答：").strip()
        if value:
            answers[q["槽位"]] = value

    print("\n正在生成三版…")
    versions = optimize(raw, answers, profile)
    for v in versions:
        print(f"\n--- {v['version']} ---\n{v['text']}")
        if v["检查"]:
            print("提醒：" + "；".join(v["检查"]))

    current = versions[0]
    while True:
        print("\n你可以继续下指令，例如：更国风一点 / 去掉赛博 / 受众改成老师 / 加一句开场白")
        instruction = input("输入指令（回车结束）：").strip()
        if not instruction:
            break
        current = revise(current, instruction, raw, profile)
        print(f"\n改后：{current['text']}")
        print("改了：" + "；".join(s["说明"] for s in current["轨迹"][-1:]))
    print("\n演示结束。")


if __name__ == "__main__":
    if "interactive" in sys.argv:
        run_interactive_demo()
        sys.exit(0)

    test = "画一个古风湖边亭子，好看一点"
    print("输入：", test)
    print("任务识别：", json.dumps(detect_profile(test), ensure_ascii=False, indent=2))
    print("追问：", json.dumps(clarify(test), ensure_ascii=False, indent=2))
    vs = optimize(test, {"场景": "黄昏，薄雾"})
    print("三版：", json.dumps(vs, ensure_ascii=False, indent=2))
    changed = revise(vs[0], "风格换成赛博朋克", test)
    print("改写后：", json.dumps(changed, ensure_ascii=False, indent=2))
