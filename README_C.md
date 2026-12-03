# C 部分：打分与复盘生成器

组长分配给我的模块。只用 Python 标准库，无第三方依赖。

| 文件 | 作用 | 对外接口 |
|---|---|---|
| `evaluator.py` | 把 B 的检测结果转成质量分，并做提示词层面的诊断 | `evaluate(report, prompt) -> dict` |
| `report_generator.py` | 把打分结果渲染成教学复盘报告（Markdown / HTML / Gradio 块） | `build_markdown()`、`render_for_gradio()` |
| `tests/test_evaluator.py` | 9 条单测 | — |

## 跑一下

```bash
python tests/test_evaluator.py      # 单测，9 条
python report_generator.py          # 看一份示例报告长什么样
```

> 没有第三方依赖，`pip install` 什么都不用装。

## 接口说明

### 输入：B 的检测结果

```python
{
  "image_path": str,          # 可选
  "issues": [
      {
        "category": "factual | attribute | adherence | design",
        "severity": "high | medium | low",
        "where":    "画面里的位置，便于报告写清楚",
        "problem":  "问题是什么（必填）",
        "fix":      "怎么改"
      }
  ]
}
```

宽容处理：字段名用 `type` / `level` / `description` / `建议` 也认；中文类别（事实/属性/指令/设计）也认；`report` 是 JSON 字符串也认；问题列表为空返回 `[]` 即可。

### 输出：给 D 的结果

```python
{
  "score": 79.9,          # 0-100
  "grade": "B",           # A / B+ / B / C / D
  "reliable": True,       # 检测结果是否能解析；False 时不参与对照实验
  "dimensions": {...},    # 四维得分
  "items": [...],         # 扣分明细（已按扣分从高到低排序）
  "prompt_issues": [...], # 提示词本身的问题
  "prompt_scaffold": str, # 六段式改写骨架
  "checklist": [...],     # 下一轮检查清单
  "summary": str,         # 一句话结论
  "grade_reason": [...],  # 为什么是这个等级（含硬性降级说明）
  "stats": {...}
}
```

## 打分口径

| 维度 | 权重 |
|---|---|
| 事实一致性 `factual` | 35% |
| 属性与计数 `attribute` | 25% |
| 指令覆盖度 `adherence` | 25% |
| 设计规范 `design` | 15% |

- 扣分：高危 15 / 中等 7 / 轻微 3
- 单维度最多扣 55 分（防止一类问题把总分打穿）
- 总分 = 四维加权和，取一位小数
- **硬性降级**：存在事实性高危问题最高评 B；高危 ≥ 3 条最高评 C
- 检测结果解析失败 → `reliable=False`，固定 60 分，不进入对照统计

## 给 D 的接入

```python
from evaluator import evaluate
from report_generator import render_for_gradio, save_report

img, report = generate_and_verify(prompt_text)   # B
result = evaluate(report, prompt_text)           # C
blocks = render_for_gradio(result)               # 直接塞进 Gradio
save_report(result, f"outputs/report_{run_id}.md", {"prompt": prompt_text, "image_path": img})
```

第 1 周 A/B 还没写完时，用这个假数据把界面先串起来：

```python
def evaluate(report, prompt):
    return {"score": 75.0, "grade": "B", "reliable": True,
            "dimensions": {c: {"name": c, "score": 75, "deduction": 25, "weight": 0.25}
                           for c in ["factual", "attribute", "adherence", "design"]},
            "items": [], "prompt_issues": [], "prompt_scaffold": "",
            "checklist": [], "summary": "空壳数据", "grade_reason": [],
            "stats": {"n_issues": 0, "high": 0, "medium": 0, "low": 0}, "meta": {}}
```

## 对照实验

`compare_runs(baseline, optimized)` 直接出「原始提示词 vs 优化后」的对比表，含均值、提升值和胜率，自动剔除 `reliable=False` 的样本。

```python
from evaluator import evaluate, compare_runs

base = [evaluate(r, p) for r, p in 原始组数据]
opt  = [evaluate(r, p) for r, p in 优化组数据]
print(compare_runs(base, opt))
# {"rows": [...], "baseline_mean": 62.3, "optimized_mean": 78.9,
#  "delta": 16.6, "win_rate": 0.9, "n": 10, "dropped": 0}
```
