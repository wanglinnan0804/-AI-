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
import sys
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
    DIAGNOSE_SYSTEM,
    DIAGNOSE_USER,
    JUDGE_SYSTEM,
    JUDGE_USER,
    REFINE_SYSTEM,
    REFINE_USER,
    CONFLICT_PAIRS,
    VAGUE_WORDS,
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

    # 先诊断：发现问题才能针对性补，而不是无脑扩词
    diagnosis = analyze(raw_prompt)

    # 第一次生成：规则模式用诊断结果驱动补全，有 Key 则用模型三版探索
    if config.FORCE_RULE_MODE:
        versions = _rule_based_optimize(raw_prompt, diagnosis)
    elif config.API_KEY:
        try:
            versions = _llm_optimize(raw_prompt)
        except Exception as exc:  # 任何异常都降级
            print(f"[A-optimizer] LLM 调用失败，降级到规则模式：{exc}")
            versions = _rule_based_optimize(raw_prompt, diagnosis)
    else:
        versions = _rule_based_optimize(raw_prompt, diagnosis)

    # 迭代优化闭环：评审 → 改写 → 再评审 → 择优
    versions = _refine_loop(versions, raw_prompt)

    # 附上分数（结构自查 + 独立评审）
    versions = _with_scores(versions, raw_prompt)
    for v in versions:
        v["诊断"] = diagnosis
    return versions


def score_prompt(prompt: str, negative: str = "", weights: dict | None = None) -> dict:
    """A 模块自研：提示词质量加权打分算法。

    对任意一条提示词，按六个维度加权求总分（0~100）。
    每个维度按"命中的信号词数 / 达标命中数"计算覆盖率，再乘权重求和。
    权重与信号词表都可配置，不是写死的 if-else。

    Args:
        prompt:   提示词正文
        negative: 负面词（可选，参与"负面词"维度检测）
        weights:  可选。传入用户自定义权重（见 preference_weights），
                  不传则用 config.SCORE_WEIGHTS 默认权重。

    Returns:
        {"总分": 82, "等级": "良好", "维度": {...}, "命中详情": {...}}
    """
    text = (prompt or "") + "，" + (negative or "")
    weight_table = weights or config.SCORE_WEIGHTS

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
        weight = float(weight_table.get(dim, 0))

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


def evaluate(candidate: str, raw_prompt: str, negative: str = "") -> dict:
    """独立评审：给一条提示词打分并指出具体问题。

    与 score_prompt 的区别（这是关键设计，答辩要讲）：
    - score_prompt 是"结构自查"：数有没有 8K/构图/负面词这些关键词，快但不准，
      而且生成时塞了这些词，自查必然高分——所以它只能当快速参考。
    - evaluate 是独立评审：换一个 prompt、换一个角色，只看提示词本身挑毛病，
      不知道是谁生成的，因此能发现"极简+超细节冲突""好看一点是空话"这类真问题。

    有 Key 走模型评审；没 Key 走规则评审（仍含冲突检测，不是纯数词）。
    """
    if config.API_KEY and not config.FORCE_RULE_MODE:
        try:
            return _llm_judge(candidate, raw_prompt, negative)
        except Exception as exc:
            print(f"[A-optimizer] 模型评审失败，改用规则评审：{exc}")

    return _rule_judge(candidate, raw_prompt, negative)


def _llm_judge(candidate: str, raw_prompt: str, negative: str) -> dict:
    """模型评审：独立 prompt，挑毛病打分。"""
    payload = {
        "model": config.JUDGE_MODEL or config.MODEL,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_USER.format(
                raw_prompt=raw_prompt, candidate=candidate, negative=negative)},
        ],
        "temperature": 0.2,
        "max_tokens": config.MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }
    last_error = None
    for _ in range(config.MAX_RETRY + 1):
        try:
            response = _http_post(f"{config.BASE_URL.rstrip('/')}/chat/completions", payload)
            data = _parse_json(response["choices"][0]["message"]["content"])
            score = int(data.get("总分", 0))
            data["总分"] = max(0, min(100, score))
            data["维度分"] = data.get("维度分", {})
            data["主要问题"] = list(data.get("主要问题", []))[:3]
            data["改进建议"] = str(data.get("改进建议", ""))
            data["评审方式"] = "模型评审"
            return data
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"评审失败：{last_error}")


def _rule_judge(candidate: str, raw_prompt: str, negative: str) -> dict:
    """规则评审：不靠数词自证，而是检测真实缺陷并扣分。"""
    text = candidate + "，" + negative
    problems = []
    dims = {}

    # 主体明确度：主体还在不在、有没有废话
    vague_hits = [w for w in VAGUE_WORDS if w in text]
    subject_score = 20 - 5 * len(vague_hits)
    if vague_hits:
        problems.append(f"含模糊词：{vague_hits[0]}，模型无法执行")
    dims["主体明确度"] = max(0, subject_score)

    # 内部一致性：冲突检测（这是自查打分做不到的）
    conflicts = detect_conflicts(text)
    dims["内部一致性"] = max(0, 20 - 10 * len(conflicts))
    problems.extend(conflicts[:2])

    # 约束完整度：复用结构检测，但映射成 20 分
    struct = score_prompt(candidate, negative)
    dims["约束完整度"] = round(struct["总分"] / 100 * 20, 1)
    for dim, det in SCORE_DETECTORS.items():
        if struct["维度"].get(dim, 0) < 60:
            problems.append(f"{dim}约束不足")
            break

    # 原意忠实度：原始主体关键词是否保留
    origin_subject = _rule_based_analysis(raw_prompt)["主体"]
    key_chars = [c for c in origin_subject if len(c.strip()) > 0][:4]
    kept = sum(1 for c in key_chars if c in candidate)
    dims["原意忠实度"] = round(kept / max(len(key_chars), 1) * 20, 1)
    if kept < len(key_chars):
        problems.append("主体关键词丢失，可能偏离原意")

    # 可执行性：有具体参数就给高分
    concrete = sum(1 for k in ("构图", "光影", "8K", "高清", "光线", "质感") if k in text)
    dims["可执行性"] = min(20, 8 + concrete * 3)

    total = int(round(sum(dims.values())))
    suggestion = problems[0] if problems else "结构完整，可直接使用"
    return {
        "总分": total,
        "维度分": dims,
        "主要问题": problems[:3],
        "改进建议": suggestion,
        "评审方式": "规则评审",
    }


def _with_scores(versions: list[dict], raw_prompt: str) -> list[dict]:
    """给三版结果附上两种分：结构自查分 + 独立评审分。"""
    for v in versions:
        text, neg = v.get("text", ""), v.get("negative", "")
        v["质量分"] = score_prompt(text, neg)          # 快：结构自查
        v["评审"] = evaluate(text, raw_prompt, neg)     # 准：独立评审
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


# ---------------------------------------------------------------------------
# 用户交互：让用户参与打分，而不是系统自己给自己打高分
# ---------------------------------------------------------------------------
# 给用户看的选项，全是人话，不出现"权重/覆盖率"这类词。
FOCUS_OPTIONS = {
    "1": ("场景", "画面发生在什么时候、什么环境"),
    "2": ("构图", "主体怎么摆、镜头怎么放"),
    "3": ("风格", "画成什么味道，比如国风、赛博"),
    "4": ("光影", "光线和明暗氛围"),
    "5": ("画质", "清不清楚、细节多不多"),
    "6": ("负面词", "明确不要出现什么"),
}


def preference_weights(focus: list[str], boost: float = 2.0) -> dict:
    """用户勾选"我最在意哪几项" → 这几项在打分里更重要。

    做法就是把这几项的权重放大，其余不变；score_prompt 内部会自动归一化，
    所以用户随便勾几项都不会把总分算崩。
    """
    weights = dict(config.SCORE_WEIGHTS)
    for dim in focus or []:
        if dim in weights:
            weights[dim] = round(weights[dim] * boost, 4)
    return weights


def score_for_user(prompt: str, negative: str, focus: list[str]) -> dict:
    """按用户偏好打分：同时给出"通用分"和"对你来说的分"。

    两分数放一起看，用户就能明白：系统觉得不错，和我觉得不错，不是一回事。
    """
    base = score_prompt(prompt, negative)
    mine = score_prompt(prompt, negative, preference_weights(focus))
    return {
        "通用分": base["总分"],
        "你的分": mine["总分"],
        "你的等级": mine["等级"],
        "你的维度": mine["维度"],
        "你重视": list(focus or []),
    }


def rank_for_user(versions: list[dict], raw_prompt: str, focus: list[str]) -> list[dict]:
    """按用户偏好重新给三版排队，并说清楚为什么排第一。"""
    weights = preference_weights(focus)
    rows = []
    for v in versions:
        text, neg = v.get("text", ""), v.get("negative", "")
        s = score_prompt(text, neg, weights)
        rows.append({
            "key": v.get("key", ""),
            "version": v.get("version", ""),
            "text": text,
            "negative": neg,
            "通用分": (v.get("质量分") or {}).get("总分", score_prompt(text, neg)["总分"]),
            "你的分": s["总分"],
            "你的维度": s["维度"],
        })
    rows.sort(key=lambda r: r["你的分"], reverse=True)
    for idx, row in enumerate(rows, 1):
        row["排名"] = idx
    return rows


def feedback_refine(version: dict, raw_prompt: str, rating: int, reason: str = "") -> dict:
    """用户看完结果打分/吐槽 → A 把用户意见当成新的修改要求，再改一轮。

    这一步让"打分"真正闭环：用户说不满意，系统不是记个数就完了，
    而是照着用户的话改提示词，再重新打分，并把这次反馈写进优化轨迹。
    """
    import copy

    result = copy.deepcopy(version)
    text, neg = result.get("text", ""), result.get("negative", "")
    review = result.get("评审") or evaluate(text, raw_prompt, neg)
    problems = list(review.get("主要问题", []))

    if rating <= 2:
        problems.insert(0, f"用户不满意（{rating}/5）：{reason or '效果不好'}")
    elif reason:
        problems.append(f"用户建议：{reason}")

    feedback_review = dict(review)
    feedback_review["主要问题"] = problems[:3]

    # 用户话里出现的具体画面词（黄昏/薄雾/逆光/8K…），先直接补进提示词。
    # 这样没配 Key 时，用户的意见也能真正改变结果，而不是只记一笔。
    additions = []
    for detector in SCORE_DETECTORS.values():
        for signal in detector["signals"]:
            if signal in reason and signal not in text:
                additions.append(signal)
    dim_defaults = {
        "场景": DEFAULT_SCENE, "构图": DEFAULT_COMPOSITION, "风格": "",
        "光影": "柔和自然光，光影层次", "画质": DEFAULT_QUALITY, "负面词": "",
    }
    for dim, default in dim_defaults.items():
        if dim in reason and default and default not in text:
            additions.append(default)

    if additions:
        additions = list(dict.fromkeys(additions))[:5]
        refined = {
            "text": f"{text}，{'，'.join(additions)}",
            "negative": neg,
            "changed": [f"按你说的补上：{'、'.join(additions)}"],
        }
    else:
        refined = _refine_once(text, neg, raw_prompt, feedback_review)

    if refined is None:
        result["反馈处理"] = "已记录你的意见，但规则层没有能自动修的项；可换个说法再试。"
        return result

    new_review = evaluate(refined["text"], raw_prompt, refined["negative"])
    before_score = review.get("总分", 0)
    result["text"] = refined["text"]
    result["negative"] = refined["negative"]
    result["评审"] = new_review
    result["质量分"] = score_prompt(refined["text"], refined["negative"])
    result.setdefault("优化轨迹", []).append({
        "轮次": len(result.get("优化轨迹", [])) + 1,
        "文本": refined["text"],
        "分数": new_review["总分"],
        "主要问题": new_review.get("主要问题", []),
        "说明": f"用户反馈 {rating}/5：{reason or '无'}；" + "；".join(refined.get("changed", []))[:120],
    })
    result["反馈处理"] = (
        f"已按你的意见改了一轮：{before_score} → {new_review['总分']} 分"
        if new_review["总分"] >= before_score
        else f"已尝试按你的意见修改，但新版本评分 {new_review['总分']} 低于原版 {before_score}，已保留你的意见供人工判断"
    )
    return result


def analyze(raw_prompt: str) -> dict:
    """诊断器：找出输入的问题（缺失/模糊/冲突/歧义），不生成三版。

    有 Key 走模型诊断，没 Key 走规则诊断。两者都会额外跑一遍规则冲突检测，
    保证机器能发现的自相矛盾一个都不漏。
    """
    raw_prompt = (raw_prompt or "").strip()
    if not raw_prompt:
        return {"主体": "", "已有信息": [], "问题清单": [], "补全方向": "",
                "缺失维度": [], "补全策略": ""}

    result = None
    if config.API_KEY and not config.FORCE_RULE_MODE:
        try:
            result = _request_diagnosis(raw_prompt)
        except Exception as exc:
            print(f"[A-optimizer] 模型诊断失败，改用规则诊断：{exc}")

    if result is None:
        result = _rule_based_diagnosis(raw_prompt)

    # 规则层兜底：模型可能漏掉的冲突和模糊词，这里再扫一遍
    result["问题清单"] = _merge_rule_issues(raw_prompt, result.get("问题清单", []))
    # 兼容旧字段：D 若在界面用"缺失维度"和"补全策略"，这里保留
    result["缺失维度"] = [i["内容"] for i in result["问题清单"] if i.get("类型") == "缺失"]
    result["补全策略"] = result.get("补全方向", "")
    return result


def detect_conflicts(text: str) -> list[str]:
    """规则冲突检测：找出一句提示词里自相矛盾的约束对。

    只看第一个逗号之后的约束短语；第一段是主体（学生原意），
    里面同时出现"古风+赛博"属于学生自己的偏好，不算拼接错误。
    """
    found = []
    parts = re.split(r"[，,]", text)
    constraints = "，".join(parts[1:]) if len(parts) > 1 else ""
    for group_a, group_b, desc in CONFLICT_PAIRS:
        hit_a = [k for k in group_a if k in constraints]
        hit_b = [k for k in group_b if k in constraints]
        if hit_a and hit_b:
            found.append(f"{desc}（同时出现：{hit_a[0]} / {hit_b[0]}）")
    return found


def _merge_rule_issues(raw_prompt: str, issues: list) -> list:
    """把规则扫出的冲突/模糊词并入模型诊断结果，去重。"""
    merged = list(issues or [])
    seen = {(i.get("类型"), i.get("内容")) for i in merged}

    for desc in detect_conflicts(raw_prompt):
        item = {"类型": "冲突", "内容": desc, "影响": "生图模型会无所适从，画面风格混乱"}
        if (item["类型"], item["内容"]) not in seen:
            merged.append(item)
            seen.add((item["类型"], item["内容"]))

    for word in VAGUE_WORDS:
        if word in raw_prompt:
            item = {"类型": "模糊", "内容": f"「{word}」太笼统", "影响": "模型无法执行，只能随机猜"}
            if (item["类型"], item["内容"]) not in seen:
                merged.append(item)
                seen.add((item["类型"], item["内容"]))
    return merged


def _rule_based_diagnosis(raw_prompt: str) -> dict:
    """无 Key 时的规则诊断：提取主体、匹配风格、标记缺失维度。"""
    base = _rule_based_analysis(raw_prompt)
    issues = []
    for dim in base["缺失维度"]:
        issues.append({"类型": "缺失", "内容": f"缺少{dim}约束", "影响": "画面不稳定，每次生成都不一样"})

    return {
        "主体": base["主体"],
        "已有信息": base["已有信息"],
        "问题清单": issues,
        "补全方向": base["补全策略"],
    }


def _request_diagnosis(raw_prompt: str) -> dict:
    """调用模型做诊断（独立于生成请求）。"""
    payload = {
        "model": config.MODEL,
        "messages": [
            {"role": "system", "content": DIAGNOSE_SYSTEM},
            {"role": "user", "content": DIAGNOSE_USER.format(raw_prompt=raw_prompt)},
        ],
        "temperature": 0.3,
        "max_tokens": config.MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }
    for _ in range(config.MAX_RETRY + 1):
        try:
            response = _http_post(f"{config.BASE_URL.rstrip('/')}/chat/completions", payload)
            data = _parse_json(response["choices"][0]["message"]["content"])
            if isinstance(data.get("问题清单"), list):
                return data
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"诊断失败：{last_error}")


# ---------------------------------------------------------------------------
# 迭代优化闭环：生成 → 评审 → 改写 → 再评审 → 择优
# ---------------------------------------------------------------------------
def _refine_loop(versions: list[dict], raw_prompt: str) -> list[dict]:
    """对三版做迭代优化，每版保留完整轨迹。

    为什么只改写、不全部重新生成：全部重生成会丢失上一版已做对的部分，
    而且成本翻倍。针对性改写（self-refine）是更稳的迭代策略。
    """
    for v in versions:
        text = v.get("text", "")
        negative = v.get("negative", "")
        review = evaluate(text, raw_prompt, negative)
        trace = [{
            "轮次": 0,
            "文本": text,
            "分数": review["总分"],
            "主要问题": review["主要问题"],
            "说明": "首次生成",
        }]
        best_text, best_neg, best_score = text, negative, review["总分"]

        for round_no in range(1, config.MAX_REFINE_ROUNDS + 1):
            if best_score >= config.REFINE_TARGET_SCORE:
                break  # 够好了，不再花钱

            refined = _refine_once(best_text, best_neg, raw_prompt, review)
            if refined is None:
                break  # 改写失败（无 Key 且无可改项），停

            new_review = evaluate(refined["text"], raw_prompt, refined["negative"])
            trace.append({
                "轮次": round_no,
                "文本": refined["text"],
                "分数": new_review["总分"],
                "主要问题": new_review["主要问题"],
                "说明": "；".join(refined.get("changed", []))[:120],
            })

            # 择优：改完反而更差就丢弃，保留上一版
            if new_review["总分"] > best_score:
                best_text, best_neg, best_score = (
                    refined["text"], refined["negative"], new_review["总分"])
                review = new_review
            else:
                break  # 没变好，继续改大概率也不会好，提前停

        # 把择优结果写回，并保留轨迹
        v["text"] = best_text
        v["negative"] = best_neg
        v["优化轨迹"] = trace
        v["迭代提升"] = round(best_score - trace[0]["分数"], 1)
        v["评审"] = review
    return versions


def _refine_once(text: str, negative: str, raw_prompt: str, review: dict) -> dict | None:
    """根据评审意见针对性改写一轮。有 Key 走模型，无 Key 走规则修补。"""
    if config.API_KEY and not config.FORCE_RULE_MODE:
        try:
            return _llm_refine(text, negative, raw_prompt, review)
        except Exception as exc:
            print(f"[A-optimizer] 模型改写失败，改用规则修补：{exc}")

    return _rule_refine(text, negative, raw_prompt, review)


def _llm_refine(text: str, negative: str, raw_prompt: str, review: dict) -> dict:
    """模型改写：拿着评审意见逐条修。"""
    payload = {
        "model": config.MODEL,
        "messages": [
            {"role": "system", "content": REFINE_SYSTEM},
            {"role": "user", "content": REFINE_USER.format(
                raw_prompt=raw_prompt, candidate=text, negative=negative,
                score=review["总分"],
                problems="；".join(review.get("主要问题", [])),
                suggestion=review.get("改进建议", ""))},
        ],
        "temperature": 0.4,
        "max_tokens": config.MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }
    last_error = None
    for _ in range(config.MAX_RETRY + 1):
        try:
            response = _http_post(f"{config.BASE_URL.rstrip('/')}/chat/completions", payload)
            data = _parse_json(response["choices"][0]["message"]["content"])
            new_text = str(data.get("text", "")).strip()
            if not new_text:
                raise ValueError("改写结果为空")
            return {
                "text": new_text,
                "negative": str(data.get("negative", negative)).strip(),
                "changed": list(data.get("changed", [])),
            }
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"改写失败：{last_error}")


def _remove_phrase(text: str, keyword: str) -> str:
    """删掉关键词及其所在的逗号分隔短语，避免留下半个词。

    例：'极简主义，大量留白' 删 '极简' → 整段'极简主义'一起删，
    而不是留下'主义'；删 '大量留白' 时整段删，不留'大量'。
    """
    parts = re.split(r"[，,]", text)
    kept = []
    for idx, part in enumerate(parts):
        p = part.strip()
        if not p:
            continue
        # 第一段通常是主体（学生原意），整段保留不动，只清洗后面的风格短语
        if idx == 0:
            kept.append(p)
            continue
        if p == keyword or p.startswith(keyword):
            # 风格短语（如"极简主义""大量留白"）整段删，不留残词
            continue
        elif keyword in p:
            p = p.replace(keyword, "").strip()
        # 删完只剩悬空修饰词（大量/超/非常）就整段丢掉
        if p and p not in ("大量", "超", "非常", "很", "极", "非常"):
            kept.append(p)
    return "，".join(kept)


def _rule_refine(text: str, negative: str, raw_prompt: str, review: dict) -> dict | None:
    """规则修补：只能修两类确定性的问题——冲突和模糊词，不做智能扩写。"""
    changed = []

    # 修冲突：把冲突词连同它所在的短语一起删干净，避免留下"主义""大量"这种残词
    for group_a, group_b, desc in CONFLICT_PAIRS:
        hit_a = [k for k in group_a if k in text]
        hit_b = [k for k in group_b if k in text]
        if hit_a and hit_b:
            # 保留学生原意里更重要的那组：看原始输入命中哪组
            drop = hit_a if any(k in raw_prompt for k in hit_b) else hit_b
            for k in sorted(drop, key=len, reverse=True):
                text = _remove_phrase(text, k)
            changed.append(f"消除冲突：{desc}")

    # 修模糊词：删掉空话
    for word in VAGUE_WORDS:
        if word in text:
            text = text.replace(word, "")
            changed.append(f"删除模糊词「{word}」")

    if not changed:
        return None  # 规则没得改，交给模型或停止

    text = re.sub(r"[，,]{2,}", "，", text).strip("， ")
    return {"text": text, "negative": negative, "changed": changed}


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
def _rule_based_optimize(raw_prompt: str, diagnosis: dict | None = None) -> list[dict]:
    analysis = diagnosis or _rule_based_diagnosis(raw_prompt)
    subject = analysis.get("主体") or _rule_based_analysis(raw_prompt)["主体"]
    style = analysis.get("风格") or _rule_based_analysis(raw_prompt).get("风格", "自然写实风格")

    # 检测是否是古风/传统题材，用于补充"避免时代错乱"的负面词
    is_traditional = any(k in raw_prompt for k in ("古风", "国风", "中式", "山水", "工笔", "非遗", "纹样"))
    extra_negative = "，现代物体，时代错乱" if is_traditional else ""

    # 只补诊断指出的缺失维度，不再无脑全套模板堆上去
    problems = analysis.get("问题清单", [])
    missing = [p["内容"].replace("缺少", "").replace("约束", "") for p in problems if p.get("类型") == "缺失"]
    parts = [subject]

    def add(cond, text):
        if cond or not missing:  # 没诊断信息时走原来的全套补全
            parts.append(text)

    add("场景" in missing, DEFAULT_SCENE)
    add("构图" in missing, DEFAULT_COMPOSITION)
    add("风格" in missing, style)
    add("画质" in missing, DEFAULT_QUALITY)
    if "光影" in missing or not missing:
        parts.append("柔和自然光，光影层次")
    standard = "，".join(p for p in parts if p)

    # 艺术版：主体 + 风格 + 氛围（若原输入已有极简要求，不再堆超细节，避免冲突）
    is_minimal = any(k in raw_prompt for k in ("极简", "简洁", "留白"))
    quality_part = "" if is_minimal else "，8K，超细节，电影级光影"
    artistic = (
        f"{subject}，{style}，氛围感强烈，柔和光线，色彩和谐，"
        f"构图讲究{quality_part}，意境深远"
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
# 交互演示：python optimizer.py interactive
# ---------------------------------------------------------------------------
def run_interactive_demo():
    """命令行版的"用户参与打分"流程，答辩可直接现场演示。"""
    print("=== A 模块 · 交互打分演示 ===\n")
    raw = input("说一句你想画的（例：画一个古风湖边亭子，好看一点）：").strip()
    if not raw:
        raw = "画一个古风湖边亭子，好看一点"

    print("\n你最在意哪几项？输入编号，逗号分隔；直接回车用默认权重")
    for num, (dim, desc) in FOCUS_OPTIONS.items():
        print(f"  {num}. {dim} —— {desc}")
    choice = input("\n编号：").strip()
    focus = [FOCUS_OPTIONS[c][0]
             for c in re.split(r"[,，\s]+", choice) if c in FOCUS_OPTIONS]
    print(f"你重视：{'、'.join(focus) if focus else '默认六项都看'}")

    print("\nA 正在诊断、生成、评审、迭代…")
    versions = optimize(raw)
    ranked = rank_for_user(versions, raw, focus)

    print("\n=== 三版结果（按你的重视项排序）===")
    for row in ranked:
        print(f"\n第{row['排名']}名 {row['version']}　通用分 {row['通用分']} → 你的分 {row['你的分']}")
        print(f"  提示词：{row['text']}")
        print(f"  负面词：{row['negative']}")

    pick = input("\n看中哪一版？输入名次 1/2/3，回车跳过反馈：").strip()
    if pick in ("1", "2", "3"):
        target_key = ranked[int(pick) - 1]["key"]
        target = next(v for v in versions if v["key"] == target_key)
        rating_raw = input("给这版打分（1-5，数字越大越满意）：").strip()
        try:
            rating = int(rating_raw)
        except ValueError:
            rating = 3
        reason = input("哪里不满意 / 想怎么改（可直接回车）：").strip()
        updated = feedback_refine(target, raw, rating, reason)
        print(f"\n{updated['反馈处理']}")
        print(f"改后提示词：{updated['text']}")
        print(f"改后评分：{updated['评审']['总分']}　主要问题：{updated['评审']['主要问题']}")
    print("\n演示结束。")


# ---------------------------------------------------------------------------
# 自测
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if "interactive" in sys.argv:
        run_interactive_demo()
        sys.exit(0)

    test = "画一个古风湖边亭子，好看一点"
    print("输入：", test)
    print("需求分析：", json.dumps(analyze(test), ensure_ascii=False, indent=2))
    versions = optimize(test)
    print("三版优化结果：")
    print(json.dumps(versions, ensure_ascii=False, indent=2))
    print("\n质量对比（原始 vs 优化后）：")
    print(json.dumps(compare_quality(test, versions), ensure_ascii=False, indent=2))
