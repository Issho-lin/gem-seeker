
from typing import Literal

# 定义可用的 LLM（大语言模型）类型
LLMType = Literal["basic", "reasoning", "vision", "code"]

# 定义智能体-LLM 映射关系
AGENT_LLM_MAP: dict[str, LLMType] = {
    "coordinator": "basic",
    "planner": "basic",
    "researcher": "basic",
    "analyst": "basic",
    "coder": "basic",
    "reporter": "basic",
    "podcast_script_writer": "basic",
    "ppt_composer": "basic",
    "prose_writer": "basic",
    "prompt_enhancer": "basic",
}
