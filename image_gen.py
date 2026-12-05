# -*- coding: utf-8 -*-
"""
image_gen.py —— B 模块：文生图

对外函数::

    generate_image(prompt, out_dir=None, size=(1024, 1024), **kw) -> (PIL.Image.Image, str)

* 返回的第一个值是 PIL 图像对象，Gradio 的 ``gr.Image`` 可直接显示；
* 第二个值是落盘后的 PNG 绝对路径，会原样写进 ``report["image_path"]`` 交给 C / D；
* 模型调用统一经 ``llm_adapter``（→ D 的 ``llm_client.py``），本文件不做任何鉴权、
  不创建第二个 API 客户端、不重复扣费。

兼容 D 的生图函数返回 URL / base64 / data URI / 本地路径 / bytes / PIL.Image / dict，
``_coerce_image()`` 统一收敛成 PIL.Image。
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import time
import uuid
from typing import Any, Tuple

import llm_adapter

logger = logging.getLogger("B")

DEFAULT_OUT_DIR = os.path.join("output", "images")


def as_prompt_text(prompt: Any) -> str:
    """提示词归一化：容忍 str，也容忍 A 产出的 ``{"text": ..., ...}`` 整条 dict。"""
    if isinstance(prompt, dict):
        for key in ("text", "prompt", "positive", "content", "raw"):
            value = prompt.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return json.dumps(prompt, ensure_ascii=False)
    return str(prompt or "").strip()


def save_image(image, prompt: str, out_dir: str | None = None) -> str:
    """把 PIL 图像保存成 PNG，返回绝对路径（文件名含时间戳 + 提示词指纹，避免覆盖）。"""
    out = os.path.abspath(out_dir or os.getenv("B_OUT_DIR") or DEFAULT_OUT_DIR)
    os.makedirs(out, exist_ok=True)
    digest = hashlib.md5((prompt or "").encode("utf-8")).hexdigest()[:8]
    filename = f"{time.strftime('%Y%m%d_%H%M%S')}_{digest}_{uuid.uuid4().hex[:6]}.png"
    path = os.path.join(out, filename)
    image.convert("RGB").save(path, format="PNG")
    logger.info("图片已保存：%s", path)
    return path


def image_to_data_uri(image) -> str:
    """PIL 图像 → data URI，供多模态模型以 OpenAI 兼容格式接收。"""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _download_image(url: str):
    import requests
    from PIL import Image
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGB")


def _coerce_image(result: Any):
    """把 D 的生图函数可能返回的各种形态统一成 PIL.Image。"""
    from PIL import Image

    if isinstance(result, Image.Image):
        return result.convert("RGB")
    if isinstance(result, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(result))).convert("RGB")
    if isinstance(result, dict):
        for key in ("image", "pil", "data", "b64", "base64", "url", "image_url",
                    "path", "file_path", "output", "result"):
            value = result.get(key)
            if value not in (None, "", b""):
                try:
                    return _coerce_image(value)
                except Exception:
                    continue
        raise ValueError("生图返回的 dict 中没有可解析的图片字段")
    if isinstance(result, str):
        s = result.strip()
        if s.startswith("data:") and ";base64," in s:
            payload = s.split(";base64,", 1)[1]
            return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
        if s.startswith(("http://", "https://")):
            return _download_image(s)
        if os.path.exists(s):
            return Image.open(s).convert("RGB")
        try:  # 纯 base64 字符串
            return Image.open(io.BytesIO(base64.b64decode(s, validate=True))).convert("RGB")
        except Exception:
            pass
        raise ValueError("生图返回的字符串既不是 URL、base64，也不是本地文件路径")
    raise ValueError(f"无法识别的生图返回类型：{type(result).__name__}")


def generate_image(prompt: Any, out_dir: str | None = None,
                   size: Tuple[int, int] = (1024, 1024), **kwargs) -> Tuple[Any, str]:
    """调生图模型 → 落盘 → 返回 ``(PIL.Image, image_path)``。

    真实返回值无法解析时抛出 ValueError，由 ``generate_and_verify`` 统一降级处理，
    保证 D 的流水线不会因为某一版提示词失败而整体崩溃。
    """
    text = as_prompt_text(prompt)
    if not text:
        raise ValueError("prompt 为空，无法生图")

    raw = llm_adapter.call_image_gen(text, size=size, **kwargs)
    image = _coerce_image(raw)
    path = save_image(image, text, out_dir)
    return image, path


__all__ = [
    "generate_image", "save_image", "image_to_data_uri", "as_prompt_text",
    "DEFAULT_OUT_DIR",
]
