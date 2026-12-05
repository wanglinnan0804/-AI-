# -*- coding: utf-8 -*-
"""
verifier.py —— B 模块：多模态幻觉检测 + 对外主接口

对外主接口（D 的 app.py 只调这一个）::

    from verifier import generate_and_verify
    img, report = generate_and_verify(v["text"])

report 严格满足 C 的约定::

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

另外 B 会附加这些键，C 可忽略：``prompt``、``repaired_prompt``（修复提示词）、
``meta``（是否演示数据、耗时、分类统计、错误列表）。

三条硬性保证（对应 C 的接口说明）：
1. ``issues`` 永远是数组，无问题返回 ``[]``，绝不返回字符串；
2. 每条 issue 的 ``problem`` 必填，缺失的条目在归一化阶段直接丢弃；
3. ``severity`` 只用 high/medium/low，模型若输出 1-5 分制会被兜底映射成三档。
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, List, Tuple

import image_gen
import llm_adapter
import rubrics

logger = logging.getLogger("B")


# ---------------------------------------------------------------------------
# 1. 模型输出解析（容错）
# ---------------------------------------------------------------------------

def _parse_json(raw: Any) -> Dict[str, Any]:
    """把多模态模型的输出解析成 dict；任何异常都退化成 {}，由归一化层产出空 issues。"""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (list, tuple)):
        return {"issues": list(raw)}
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = raw.decode("utf-8")
        except Exception:
            return {}
    if not isinstance(raw, str):
        return {}

    s = raw.strip()
    s = re.sub(r"^```(?:json|JSON)?\s*", "", s)   # 去掉 ```json 围栏
    s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list):
            return {"issues": obj}
    except Exception:
        pass

    # 模型在 JSON 前后带了废话：截取首个 { 到末个 }
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            obj = json.loads(s[i:j + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    # 极端情况：只吐了 issues 数组
    i, j = s.find("["), s.rfind("]")
    if i >= 0 and j > i:
        try:
            obj = json.loads(s[i:j + 1])
            if isinstance(obj, list):
                return {"issues": obj}
        except Exception:
            pass

    logger.warning("多模态模型输出无法解析为 JSON，本轮 issues 置空")
    return {}


def _build_messages(prompt: str, image_data_uri: str) -> List[Dict[str, Any]]:
    """组装 OpenAI 兼容的多模态消息（只用一条 user，兼容不支持 system 的端点）。"""
    instruction = rubrics.build_detection_instruction(prompt)
    text = instruction["system"] + "\n\n" + instruction["user"]
    return [{
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": image_data_uri}},
        ],
    }]


# ---------------------------------------------------------------------------
# 2. 检测：verify(image, prompt) -> report
# ---------------------------------------------------------------------------

def _empty_meta(mock: bool, elapsed_ms: int) -> Dict[str, Any]:
    return {
        "mock": mock,
        "detector": "B/verifier.py",
        "categories": list(rubrics.CATEGORY_KEYS),
        "severity_levels": list(rubrics.SEVERITY_LEVELS),
        "issue_count": 0,
        "by_severity": {"high": 0, "medium": 0, "low": 0},
        "by_category": {k: 0 for k in rubrics.CATEGORY_KEYS},
        "elapsed_ms": elapsed_ms,
        "errors": [],
    }


def verify(image, prompt: Any, image_path: str = "", **kwargs) -> Dict[str, Any]:
    """把图片喂给多模态模型做四类幻觉检测，产出问题清单 + 修复提示词。"""
    started = time.time()
    text = image_gen.as_prompt_text(prompt)
    data_uri = image_gen.image_to_data_uri(image)
    messages = _build_messages(text, data_uri)

    raw = llm_adapter.call_vision_json(messages, **kwargs)
    parsed = _parse_json(raw)

    # 核心：所有字段都过归一化，保证 C 一定拿到合法结构
    issues = rubrics.normalize_issues(parsed.get("issues"))
    repaired = str(parsed.get("repaired_prompt") or "").strip()
    if not repaired:
        repaired = rubrics.build_repaired_prompt(text, issues)

    meta = _empty_meta(llm_adapter.last_call_was_mock(), int((time.time() - started) * 1000))
    meta["issue_count"] = len(issues)
    for item in issues:
        meta["by_severity"][item["severity"]] += 1
        meta["by_category"][item["category"]] += 1
    if not parsed:
        meta["errors"].append("模型输出为空或无法解析为 JSON，本轮 issues 为空数组")

    return {
        "image_path": str(image_path or ""),
        "issues": issues,
        # ---- 以下为 B 附加字段，C 的 evaluate(report, prompt) 可忽略 ----
        "prompt": text,
        "repaired_prompt": repaired,
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# 3. 对外主接口：generate_and_verify(prompt) -> (image, report)
# ---------------------------------------------------------------------------

def generate_and_verify(prompt: Any, out_dir: str | None = None,
                        size: Tuple[int, int] = (1024, 1024), **kwargs) -> Tuple[Any, Dict[str, Any]]:
    """D 的主程序唯一需要调用的 B 接口。

    流程：调生图 API → 落盘 → 多模态四类幻觉检测 → 归一化 → 返回 (image, report)。

    容错：生图或检测任一环节异常都会被吞掉并写进 ``report["meta"]["errors"]``，
    返回一张占位图和一份 ``issues: []`` 的合法报告，保证流水线「一版失败不拖垮整批」。
    """
    text = image_gen.as_prompt_text(prompt)
    errors: List[str] = []
    image, image_path = None, ""

    try:
        image, image_path = image_gen.generate_image(text, out_dir=out_dir, size=size, **kwargs)
    except Exception as exc:
        logger.exception("生图失败，降级为占位图，流水线继续")
        errors.append(f"image_gen: {exc}")
        image = llm_adapter.mock_image(text, size)
        try:
            image_path = image_gen.save_image(image, text, out_dir)
        except Exception as save_exc:
            errors.append(f"save_image: {save_exc}")
            image_path = ""

    try:
        report = verify(image, text, image_path=image_path, **kwargs)
    except Exception as exc:
        logger.exception("幻觉检测失败，返回空 issues 报告，流水线继续")
        errors.append(f"verifier: {exc}")
        report = {
            "image_path": str(image_path or ""),
            "issues": [],
            "prompt": text,
            "repaired_prompt": text,
            "meta": _empty_meta(True, 0),
        }

    report["meta"]["errors"] = errors + list(report["meta"].get("errors", []))
    return image, report


__all__ = ["generate_and_verify", "verify"]
