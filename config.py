"""A 模块配置：文本模型 API 参数。

API Key 从环境变量读取，不要写死在代码里。
Windows PowerShell 临时设置：
    $env:DEEPSEEK_API_KEY = "你的key"
Windows CMD：
    set DEEPSEEK_API_KEY=你的key
Linux/macOS：
    export DEEPSEEK_API_KEY=你的key

没配 Key 也能跑：optimizer 会自动降级到内置任务库 + 规则模式。
打分、评审、择优等旧逻辑已移除，A 现在靠追问和对话式改写工作。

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

# 是否强制走规则模式（调试时设为 1）
FORCE_RULE_MODE = os.getenv("FORCE_RULE_MODE", "0") == "1"
