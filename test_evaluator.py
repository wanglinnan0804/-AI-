"""
C 部分单测。

两种跑法都行：
    python tests/test_evaluator.py
    python -m pytest tests -q      （装了 pytest 的话）
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator import compare_runs, evaluate  # noqa: E402


def test_clean_prompt_no_issue():
    r = evaluate({"issues": []}, "一只橘猫趴在窗台上，16:9，写实摄影，柔和的侧光")
    assert r["score"] == 100.0
    assert r["grade"] == "A"
    assert r["reliable"] is True


def test_factual_high_caps_grade():
    r = evaluate({"issues": [{"category": "factual", "severity": "high",
                              "problem": "把明代服饰画成了清代"}]}, "画一个明代书生")
    assert r["score"] <= 79.9
    assert r["grade"] in ("B", "C", "D")


def test_three_highs_cap_at_c():
    issues = [{"category": c, "severity": "high", "problem": f"问题{i}"}
              for i, c in enumerate(["factual", "attribute", "adherence"])]
    r = evaluate({"issues": issues}, "x")
    assert r["grade"] in ("C", "D")
    assert r["score"] <= 69.9


def test_accepts_string_and_aliases():
    raw = '{"issues": [{"type": "属性", "level": "高", "description": "手指数量不对"}]}'
    r = evaluate(raw, "一只猫")
    assert r["items"][0]["category"] == "attribute"
    assert r["items"][0]["severity"] == "high"


def test_dedup_same_problem():
    rep = {"issues": [
        {"category": "design", "severity": "low", "problem": "留白不足"},
        {"category": "design", "severity": "high", "problem": "留白不足"},
    ]}
    r = evaluate(rep, "x")
    assert len(r["items"]) == 1


def test_unstructured_report_is_flagged():
    r = evaluate("模型没返回结构化结果", "一只猫")
    assert r["reliable"] is False
    assert r["score"] == 60.0


def test_prompt_diagnostics():
    r = evaluate({"issues": []}, "画一个好看的东西，不要有太多细节")
    codes = {p["code"] for p in r["prompt_issues"]}
    assert "vague" in codes
    assert "negation" in codes
    assert "no_frame" in codes


def test_compare():
    base = [evaluate({"issues": [{"category": "factual", "severity": "high",
                                  "problem": "编造"}]}, "x")] * 3
    opt = [evaluate({"issues": []}, "x")] * 3
    c = compare_runs(base, opt)
    assert c["delta"] > 0
    assert c["win_rate"] == 1.0
    assert c["n"] == 3


def test_compare_drops_unreliable():
    base = [evaluate("坏报告", "x"), evaluate({"issues": []}, "x")]
    opt = [evaluate({"issues": []}, "x"), evaluate({"issues": []}, "x")]
    c = compare_runs(base, opt)
    assert c["dropped"] == 1


if __name__ == "__main__":
    try:                                  # Windows 控制台默认不是 UTF-8
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    failures = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as e:
                failures += 1
                print(f"FAIL  {name}  {e}")
    print(f"\n{'全部通过' if not failures else f'{failures} 个失败'}")
    sys.exit(1 if failures else 0)
