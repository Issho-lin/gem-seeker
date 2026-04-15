
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class StepType(str, Enum):
    # 研究步骤
    RESEARCH = "research"
    # 分析步骤
    ANALYSIS = "analysis"
    # 处理步骤 
    PROCESSING = "processing"


class Step(BaseModel):
    need_search: bool = Field(..., description="Must be explicitly set for each step")
    title: str
    description: str = Field(..., description="Specify exactly what data to collect")
    step_type: StepType = Field(..., description="Indicates the nature of the step")
    execution_res: Optional[str] = Field(
        default=None, description="The Step execution result"
    )


class Plan(BaseModel):
    """
    定义 Planner 节点输出的规划数据结构 (Data Schema)。

    这个类使用了 Pydantic 库 (类似于 TypeScript 中的 Zod 或是 interface 定义)。
    它不仅为大模型 (LLM) 提供了一个强类型的输出约束，还在运行时自动对模型返回的
    JSON 数据进行反序列化和类型校验 (Validation)。

    属性说明:
    - locale: 用户的语言偏好，用于后续节点保持响应语言一致。
    - has_enough_context: 核心决策标志。如果为 True，表示大模型认为当前信息已足够回答问题，无需执行后续的 search 步骤，工作流可以直接跳转到 reporter 生成最终报告。
    - thought: 模型的思考过程 (Chain of Thought)，提供透明度，方便调试和展示给用户。
    - title: 整个研究计划的概括性标题。
    - steps: 具体的执行步骤列表 (每个步骤包含标题、描述、是否需要搜索等元数据)。
    """
    locale: str = Field(..., description="e.g. 'en-US' or 'zh-CN', based on the user's language")
    has_enough_context: bool
    thought: str = Field(default="", description="Thinking process for the plan")
    title: str
    steps: List[Step] = Field(
        default_factory=list,
        description="Research & Processing steps to get more context",
    )

    class Config:
        """
        Pydantic 的模型配置类。
        这里提供了 json_schema_extra 示例数据 (Examples)。
        这些示例数据会被提取并注入到系统提示词 (System Prompt) 中，
        作为 Few-shot Learning (少样本学习) 提供给大模型，
        极大提高大模型输出格式的准确性和规范性。
        """
        json_schema_extra = {
            "examples": [
                {
                    "has_enough_context": False,
                    "thought": (
                        "To understand the current market trends in AI, we need to gather comprehensive information."
                    ),
                    "title": "AI Market Research Plan",
                    "steps": [
                        {
                            "need_search": True,
                            "title": "Current AI Market Analysis",
                            "description": (
                                "Collect data on market size, growth rates, major players, and investment trends in AI sector."
                            ),
                            "step_type": "research",
                        }
                    ],
                }
            ]
        }
