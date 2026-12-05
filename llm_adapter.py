# -*- coding: utf-8 -*-
"""
llm_adapter.py —— B 私有适配层：**唯一**的模型调用出口

为什么需要这个文件
------------------
分工边界规定：公共 API 客户端放在 D 的 ``llm_client.py``，A 和 B 都要调模型，
统一从那里走，避免各写一套重复扣费。因此本文件：

* **不创建任何 API 客户端、不读取任何 API Key、不直接发 HTTP 请求**；
* 只负责探测并调用 D 的 ``llm_client`` 暴露的函数；
* 当 ``llm_client`` 不存在 / 调用失败 / 显式开启 ``B_MOCK=1`` 时，降级为本地演示数据，
  保证第 1 周「各函数返回假数据、界面能跑通」的合并节奏；
* 统一用 ``logging.getLogger("B")``，D 的 ``logger.py`` 可直接接管日志。

给 D 的接口契约（贴到群里即可）
--------------------------------
``llm_client.py`` 只需提供下面两个函数（函数名可用别名，适配器自动探测）::

    vision_json(messages, model=None, **kw) -> dict | str
        messages 采用 OpenAI 兼容格式，图片以 data URI 传入：
        [{"role": "user", "content": [
            {"type": "text",      "text": "检测指令 + 原始提示词"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
        ]}]
        返回已解析的 dict，或可被 json.loads 解析的字符串。

    generate_image(prompt, **kw) -> 图片
        返回以下任意一种即可，image_gen.py 会统一适配：
        图片 URL / base64 字符串 / data URI / 本地路径 / bytes / PIL.Image /
        含 {"url"|"b64"|"base64"|"path"|"image"} 键的 dict

可接受的函数名别名（按顺序探测）::

    多模态：vision_json, chat_json, multimodal_json, vision, complete_json, chat
    生图  ：generate_image, text_to_image, image_gen, draw, image, generate

也可由环境变量强制指定函数名：``B_VISION_FN=xxx``、``B_IMAGE_FN=xxx``。

环境变量
--------
``B_MOCK=1``      强制演示数据（第 1 周联调 / 断网演示用）
``B_MOCK=0``      优先真实调用（llm_client 缺失或调用失败时仍会降级并打 warning）
``B_MOCK`` 未设置 自动：能找到 llm_client 就用真实，否则降级
``B_MOCK_CLEAN=1`` 演示数据返回 ``issues: []``，用于验证「无问题必须返回空数组」
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("B")

_VISION_ALIASES = (
    "vision_json", "chat_json", "multimodal_json", "vision",
    "complete_json", "chat",
)
_IMAGE_ALIASES = (
    "generate_image", "text_to_image", "image_gen", "draw", "image", "generate",
)

_LAST_CALL_WAS_MOCK = False  # 供 verifier 写进 report["meta"]["mock"]


# ---------------------------------------------------------------------------
# 1. D 的 llm_client 探测
# ---------------------------------------------------------------------------

def _mock_forced() -> bool:
    return os.getenv("B_MOCK", "").strip().lower() in ("1", "true", "yes", "on", "mock")


def _get_client():
    """导入 D 的 llm_client；失败返回 None（不缓存失败结果，D 补上文件后下次自动生效）。"""
    try:
        return importlib.import_module("llm_client")
    except Exception:
        pass
    try:  # 若项目以包形式组织，再尝试包内相对导入
        from . import llm_client  # type: ignore
        return llm_client
    except Exception:
        return None


def _resolve(client, aliases: Tuple[str, ...], env_key: str) -> Tuple[Optional[Any], str]:
    preferred = os.getenv(env_key, "").strip()
    names = ([preferred] if preferred else []) + list(aliases)
    for name in names:
        fn = getattr(client, name, None)
        if callable(fn):
            return fn, name
    return None, ""


def _safe_call(fn, positional_arg, kwargs: Dict[str, Any]):
    """兼容 fn(messages, **kw) 与 fn(messages=messages, **kw) 两种签名。"""
    try:
        return fn(positional_arg, **kwargs)
    except TypeError as exc:
        logger.debug("位置参数调用失败，尝试关键字参数：%s", exc)
        return fn(messages=positional_arg, **kwargs)


def is_mock_mode() -> bool:
    """当前是否会走演示数据（供界面显示「演示数据」角标）。"""
    if _mock_forced():
        return True
    client = _get_client()
    if client is None:
        return True
    fn, _ = _resolve(client, _VISION_ALIASES, "B_VISION_FN")
    return fn is None


def last_call_was_mock() -> bool:
    """最近一次模型调用是否实际降级成了演示数据。"""
    return _LAST_CALL_WAS_MOCK


# ---------------------------------------------------------------------------
# 2. 两个调用入口（image_gen.py / verifier.py 只认这两个函数）
# ---------------------------------------------------------------------------

def call_vision_json(messages: List[Dict[str, Any]], **kwargs) -> Any:
    """多模态幻觉检测调用。真实失败时自动降级演示数据，绝不把异常抛给流水线。"""
    global _LAST_CALL_WAS_MOCK

    if _mock_forced():
        logger.info("B_MOCK=1，使用演示数据（第 1 周空壳 / 断网演示）")
        _LAST_CALL_WAS_MOCK = True
        return mock_vision()

    client = _get_client()
    if client is None:
        logger.warning("未找到 D 的 llm_client.py，B 降级为演示数据；D 补齐后会自动走真实模型")
    else:
        fn, name = _resolve(client, _VISION_ALIASES, "B_VISION_FN")
        if fn is None:
            logger.warning(
                "llm_client 中未找到多模态函数（期望 %s 之一，或用 B_VISION_FN 指定），降级演示数据",
                "/".join(_VISION_ALIASES),
            )
        else:
            try:
                result = _safe_call(fn, messages, kwargs)
                _LAST_CALL_WAS_MOCK = False
                return result
            except Exception as exc:
                logger.warning("llm_client.%s 调用失败，降级演示数据：%s", name, exc)

    _LAST_CALL_WAS_MOCK = True
    return mock_vision()


def call_image_gen(prompt: str, **kwargs) -> Any:
    """文生图调用。真实失败时返回一张本地占位图，保证 D 的界面始终有图可显示。"""
    global _LAST_CALL_WAS_MOCK

    if _mock_forced():
        _LAST_CALL_WAS_MOCK = True
        return mock_image(prompt, kwargs.get("size"))

    client = _get_client()
    if client is None:
        logger.warning("未找到 D 的 llm_client.py，生图降级为占位图")
    else:
        fn, name = _resolve(client, _IMAGE_ALIASES, "B_IMAGE_FN")
        if fn is None:
            logger.warning(
                "llm_client 中未找到生图函数（期望 %s 之一，或用 B_IMAGE_FN 指定），降级占位图",
                "/".join(_IMAGE_ALIASES),
            )
        else:
            try:
                result = fn(prompt, **kwargs)
                _LAST_CALL_WAS_MOCK = False
                return result
            except Exception as exc:
                logger.warning("llm_client.%s 调用失败，降级占位图：%s", name, exc)

    _LAST_CALL_WAS_MOCK = True
    return mock_image(prompt, kwargs.get("size"))


# ---------------------------------------------------------------------------
# 3. 演示数据（第 1 周空壳：结构完全合法，界面 / C 的打分都能跑通）
# ---------------------------------------------------------------------------

def mock_vision() -> Dict[str, Any]:
    """返回一份与真实模型输出同构的假检测结果。

    ``B_MOCK_CLEAN=1`` 时返回 ``issues: []``，用于验证 C 的第 1 条要求。
    """
    if os.getenv("B_MOCK_CLEAN", "").strip().lower() in ("1", "true", "yes"):
        return {
            "issues": [],
            "repaired_prompt": "",
            "_mock_note": "演示：本轮未检测到幻觉，issues 必须是空数组而不是字符串",
        }

    return {
        "issues": [
            {
                "category": "adherence",
                "severity": "high",
                "where": "画面右下角",
                "problem": "右下角出现半透明水印与字母 logo，与提示词中的 no watermark / no text 负面约束直接冲突。",
                "fix": "在负面词中强化 watermark, signature, logo, text，并在正向提示词末尾追加 clean composition, no overlays。",
            },
            {
                "category": "attribute",
                "severity": "medium",
                "where": "主体左侧",
                "problem": "提示词要求 two white cats，画面左侧为一只白猫和一只橘猫，颜色属性不符。",
                "fix": "正向明确写 two white cats with identical pure white fur，负面词加入 orange fur, tabby, extra cats。",
            },
            {
                "category": "factual",
                "severity": "medium",
                "where": "背景招牌",
                "problem": "背景店铺招牌上的文字为无意义乱码，属于典型的文生图文字幻觉。",
                "fix": "负面词加入 text, signage, letters, typography，并把招牌替换为无文字的纯色灯箱。",
            },
            {
                "category": "design",
                "severity": "low",
                "where": "背景建筑",
                "problem": "背景高层建筑窗格纹理出现明显的重复拼接痕迹，轻微影响观感。",
                "fix": "追加 detailed unique architectural facade, non-repeating window pattern，并提高画质档位。",
            },
        ],
        "repaired_prompt": (
            "two white cats with identical pure white fur sitting on a wooden windowsill, "
            "soft morning light, cinematic, 8k, clean composition, no overlays, "
            "detailed unique architectural facade, non-repeating window pattern -- "
            "negative prompt: watermark, signature, logo, text, signage, letters, "
            "orange fur, tabby, extra cats, repeating patterns"
        ),
    }


def _load_font(size: int):
    from PIL import ImageFont
    candidates = (
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", True),
        ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", True),
        ("/usr/share/fonts/truetype/arphic/uming.ttc", True),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", False),
    )
    for path, cjk in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size), cjk
            except Exception:
                continue
    return ImageFont.load_default(), False


def _display_text(text: str, cjk_ok: bool, limit: int = 48) -> str:
    if cjk_ok:
        return text[:limit]
    ascii_only = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in text[:limit])
    if ascii_only.strip("? "):
        return ascii_only
    return "prompt#" + hashlib.md5(text.encode("utf-8")).hexdigest()[:10]


def mock_image(prompt: str, size=None):
    """生成一张本地占位图（PIL.Image），不联网、不扣费，供第 1 周空壳联调。"""
    from PIL import Image, ImageDraw

    width, height = (int(size[0]), int(size[1])) if size else (768, 768)
    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)

    # 渐变背景
    for y in range(height):
        t = y / max(height - 1, 1)
        draw.line((0, y, width, y), fill=(int(22 + 36 * t), int(28 + 26 * t), int(42 + 62 * t)))

    # 示意网格与「主体」色块，让界面上能看出这是一张图
    step = max(width // 12, 1)
    for x in range(0, width, step):
        draw.line((x, 0, x, height), fill=(52, 60, 78), width=1)
    for y in range(0, height, step):
        draw.line((0, y, width, y), fill=(52, 60, 78), width=1)
    cx, cy = width // 2, height // 2
    r = min(width, height) // 5
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(214, 168, 92), outline=(255, 226, 168), width=3)
    draw.rectangle((cx - r // 2, cy + r, cx + r // 2, cy + r + r // 3), fill=(120, 156, 196))

    font_big, cjk = _load_font(max(28, width // 24))
    font_small, _ = _load_font(max(14, width // 46))
    draw.text((28, 26), "MOCK IMAGE", fill=(255, 214, 120), font=font_big)
    draw.text((28, 74), "B engine / week-1 skeleton / no API call", fill=(176, 190, 214), font=font_small)
    draw.text((28, height - 92), "prompt: " + _display_text(prompt, cjk), fill=(220, 228, 240), font=font_small)
    draw.text((28, height - 62), "ts: " + time.strftime("%Y-%m-%d %H:%M:%S"), fill=(150, 164, 188), font=font_small)
    return img


__all__ = [
    "call_vision_json", "call_image_gen", "is_mock_mode", "last_call_was_mock",
    "mock_vision", "mock_image",
]
