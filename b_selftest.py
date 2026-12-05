# -*- coding: utf-8 -*-
"""
b_selftest.py —— B 模块自测 / 联调脚本（不联网、不扣费）

运行::

    python3 b_selftest.py

它模拟了 D 的主循环和 C 的消费方式，用来在交给小组前先自查接口契约：
* ``generate_and_verify`` 返回 (image, report) 二元组；
* report 满足 C 的三条要求（issues 数组 / problem 必填 / severity 三档）；
* 无问题时 issues 必须是 []，不能是 "未发现问题"；
* 模型输出脏数据（中文类别、1-5 分制、缺 problem、字符串）时归一化仍能收敛。

想切到真实模型：把 D 的 llm_client.py 放进同一目录，然后用
``B_MOCK=0 python3 b_selftest.py`` 运行。
"""

from __future__ import annotations

import json
import logging
import os

os.environ.setdefault("B_MOCK", "1")  # 自测默认走演示数据，避免误触 API 计费

import llm_adapter
import rubrics
from verifier import generate_and_verify

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] B: %(message)s")

DEMO_PROMPTS = [
    {"text": "两只白猫坐在木质窗台上，柔和晨光，电影感，8k，no watermark, no text"},
    {"text": "赛博朋克风格的雨夜街道，霓虹反射，俯视构图，无文字"},
    {"text": "唐代长安街景，写实油画，暖色调，画面干净"},
]


def fake_evaluate(report, prompt):
    """模拟 C 的 evaluate(report, prompt)： severity 必须是三档，否则这里会直接 KeyError。"""
    weight = {"high": 15, "medium": 8, "low": 3}
    penalty = sum(weight[issue["severity"]] for issue in report["issues"])
    return {
        "quality_score": max(0, 100 - penalty),
        "issue_count": len(report["issues"]),
        "high_count": sum(1 for i in report["issues"] if i["severity"] == "high"),
    }


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"  [OK] {message}")


def line(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main():
    line("1. 单轮流水线：generate_and_verify(prompt)")
    image, report = generate_and_verify(DEMO_PROMPTS[0])
    check(isinstance(report, dict), "report 是 dict")
    check(isinstance(image_path := report.get("image_path"), str) and image_path != "",
          "image_path 是非空 str")
    check(os.path.exists(image_path), f"图片确实落盘：{image_path}")
    check(hasattr(image, "save"), "image 是 PIL 图像，Gradio gr.Image 可直接显示")
    check(isinstance(report.get("issues"), list), "issues 是数组（不是字符串）")
    check(len(report["issues"]) > 0, "演示数据包含问题，便于 C 联调打分")

    line("2. C 的三条接口要求")
    errors = rubrics.validate_report(report)
    check(not errors, f"validate_report 全部通过：{errors or '无错误'}")
    for idx, issue in enumerate(report["issues"]):
        check(all(k in issue for k in rubrics.REQUIRED_ISSUE_FIELDS),
              f"issues[{idx}] 五个字段齐全")
        check(bool(issue["problem"].strip()), f"issues[{idx}].problem 非空")
        check(issue["severity"] in rubrics.SEVERITY_LEVELS,
              f"issues[{idx}].severity = {issue['severity']}（三档之一）")
        check(issue["category"] in rubrics.CATEGORY_KEYS,
              f"issues[{idx}].category = {issue['category']}（四类之一）")
    check(bool(report.get("repaired_prompt", "").strip()), "产出了修复提示词 repaired_prompt")
    check(fake_evaluate(report, DEMO_PROMPTS[0]["text"])["quality_score"] < 100,
          "C 的打分函数能直接消费 report")

    line("3. 无问题场景：issues 必须是 []")
    os.environ["B_MOCK_CLEAN"] = "1"
    _, clean_report = generate_and_verify(DEMO_PROMPTS[1])
    check(clean_report["issues"] == [], "无问题时 issues == []")
    check(isinstance(clean_report["issues"], list), "无问题时仍是数组类型，不是 '未发现问题' 字符串")
    check(not rubrics.validate_report(clean_report), "空 issues 的报告同样通过契约校验")
    del os.environ["B_MOCK_CLEAN"]

    line("4. 脏数据归一化（模型输出不可信时的兜底）")
    dirty = [
        {"category": "属性幻觉", "severity": 5, "where": "主体",
         "problem": "要求红色杯子却画成蓝色", "fix": "明确写 red ceramic cup"},
        {"category": "unknown", "severity": "严重", "problem": "招牌文字是乱码"},
        {"category": "adherence", "severity": "medium", "where": "右下角"},  # 缺 problem，应被丢弃
        "这句话本身被当成一个 problem",
        {"category": "design", "severity": 2, "problem": "背景纹理重复", "fix": "加入 non-repeating pattern"},
        None, 42,
    ]
    normalized = rubrics.normalize_issues(dirty)
    check(len(normalized) == 4, f"缺 problem 的条目被丢弃，剩 {len(normalized)} 条")
    check(all(i["severity"] in rubrics.SEVERITY_LEVELS for i in normalized),
          "1-5 分制 / 中文档位全部收敛为 high|medium|low")
    check(all(i["category"] in rubrics.CATEGORY_KEYS for i in normalized),
          "中文类别 / 未知类别全部收敛为四类枚举")
    check(normalized[0]["severity"] == "high", "按 high → medium → low 排序，方便 C 打分")
    check(rubrics.normalize_issues("未发现问题") == [],
          "模型返回字符串时降级为空数组，绝不把字符串当问题列表")

    line("5. 模拟 D 的主循环（A 的三版提示词 → B → C）")
    print(f"  {'版本':<4}{'问题数':<8}{'高危':<6}{'质量分':<8}类别分布")
    for idx, version in enumerate(DEMO_PROMPTS, 1):
        _, rep = generate_and_verify(version["text"])
        assert not rubrics.validate_report(rep), "流水线中产出了不合法 report"
        scores = fake_evaluate(rep, version["text"])
        dist = rep["meta"]["by_category"]
        print(f"  v{idx:<3}{scores['issue_count']:<10}{scores['high_count']:<8}"
              f"{scores['quality_score']:<10}{dist}")

    line("6. 示例 report（可直接贴给 C / D 看结构）")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    line("自测全部通过 ✓  当前模式：演示数据（B_MOCK=1）")
    print("提示：把 D 的 llm_client.py 放到同目录，用 B_MOCK=0 即可切到真实模型。")


if __name__ == "__main__":
    main()
