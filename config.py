"""A 模块配置：文本模型 API 参数。

API Key 从环境变量读取，不要写死在代码里。
Windows PowerShell 临时设置：
    $env:DEEPSEEK_API_KEY = "你的key"
Windows CMD：
    set DEEPSEEK_API_KEY=你的key
Linux/macOS：
    export DEEPSEEK_API_KEY=你的key

没配 Key 也能跑：optimizer 会自动降级到规则模板模式，
保证联调时界面不会崩。

作者：成员 A
"""

import os

# DeepSeek 使用 OpenAI 兼容接口
API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.getenv("OPTIMIZER_MODEL", "deepseek-chat")

# 调用参数
TEMPERATURE = 0.7
MAX_TOKENS = 2000
TIMEOUT = 60
MAX_RETRY = 2

# 是否强制走规则模板（调试时设为 1）
FORCE_RULE_MODE = os.getenv("FORCE_RULE_MODE", "0") == "1"


# ---------------------------------------------------------------------------
# 提示词质量加权打分：六个维度的权重（A 模块自研算法）
# ---------------------------------------------------------------------------
# 权重越大，该维度对总分影响越大。所有权重会自动归一化，不必凑成 1。
# 想强调某个维度（比如更看重风格），直接改这里的数字即可，无需改代码。
SCORE_WEIGHTS = {
    "场景": 0.20,
    "构图": 0.15,
    "风格": 0.20,
    "光影": 0.15,
    "画质": 0.15,
    "负面词": 0.15,
}

# 等级划分：按总分从高到低匹配
SCORE_GRADE = [
    (85, "优秀"),
    (70, "良好"),
    (55, "及格"),
    (0, "待改进"),
]
