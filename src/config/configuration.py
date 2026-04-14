import logging
import os
from dataclasses import dataclass, field, fields
from typing import Any, Optional
from langchain_core.runnables import RunnableConfig

from src.config.loader import get_str_env, get_int_env
from src.config.report_style import ReportStyle
from src.rag.retriever import Resource

logger = logging.getLogger(__name__)


def get_recursion_limit(default: int = 25) -> int:
    """
    从环境变量中获取递归限制，如果没有设置或无效则使用默认值。

    Args:
        default: 如果环境变量未设置或无效时的默认递归限制。

    Returns:
        int: 要使用的递归限制。
    """
    # 以字符串形式获取环境变量 "AGENT_RECURSION_LIMIT" 的值，如果不存在则使用转换为字符串的 default 值
    env_value_str = get_str_env("AGENT_RECURSION_LIMIT", str(default))
    
    # 以整数形式获取环境变量 "AGENT_RECURSION_LIMIT" 的值，如果不存在或无法转换则使用 default 值
    parsed_limit = get_int_env("AGENT_RECURSION_LIMIT", default)

    # 如果解析出的限制值大于 0（有效限制）
    if parsed_limit > 0:
        # 记录一条 info 级别的日志，说明递归限制已被设置为何值
        logger.info(f"Recursion limit set to: {parsed_limit}")
        # 返回这个有效的限制值
        return parsed_limit
    else:
        # 否则（小于等于 0），记录一条 warning 级别的警告日志
        logger.warning(
            # 说明环境变量中读取到的值是非正数（无效的）
            f"AGENT_RECURSION_LIMIT value '{env_value_str}' (parsed as {parsed_limit}) is not positive. "
            # 说明将退回到使用默认值
            f"Using default value {default}."
        )
        # 返回默认的限制值
        return default

"""
自动为类生成一些基础方法（如 __init__ , __repr__ , __eq__ ），
并强制要求在实例化对象时必须使用“关键字参数（Keyword Arguments）” 。
"""
@dataclass(kw_only=True)
class Configuration:
    """The configurable fields."""

    # 用于研究的资源列表（如指定的URL等），使用 default_factory=list 确保每个实例都有独立的空列表，而不是共享同一个列表引用
    resources: list[Resource] = field(
        default_factory=list
    )
    # 计划迭代的最大次数，控制 Planner 重新生成计划的轮数上限
    max_plan_iterations: int = 1
    # 一个计划中允许包含的最大步骤（step）数量
    max_step_num: int = 3
    # 每次网络搜索返回的最大结果条数
    max_search_results: int = 3
    # MCP (Model Context Protocol) 相关的设置，包含了动态加载的工具配置
    mcp_settings: dict = None
    # 最终报告的风格，默认为“学术风格”（从 ReportStyle 枚举中获取值）
    report_style: str = ReportStyle.ACADEMIC.value
    # 是否开启深度思考（Deep Thinking）模式
    enable_deep_thinking: bool = False
    # 强制网络搜索：如果为 True，系统会强制要求每个计划中至少包含一个网络搜索步骤
    enforce_web_search: bool = False
    # 强制研究员搜索：如果为 True，强制 Researcher 智能体至少使用一次网络搜索工具
    enforce_researcher_search: bool = True
    # 全局网络搜索开关：如果为 False，将完全禁用网络搜索，系统只会使用本地 RAG（检索增强生成）
    enable_web_search: bool = True
    # 在执行这些工具之前中断工作流（用于 Human-in-the-loop，等待人类批准执行的工具列表）
    interrupt_before_tools: list[str] = field(
        default_factory=list
    )

    @classmethod
    def from_runnable_config(
        cls, config: Optional[RunnableConfig] = None
    ) -> "Configuration":
        """
        工厂方法：从 LangGraph 的 RunnableConfig 字典中创建一个 Configuration 实例。
        优先级：环境变量 > RunnableConfig 中的可配置项 > 类属性的默认值。
        """
        # 尝试从传入的 config 字典中安全地提取 "configurable" 键下的子字典，如果没有则默认为空字典
        configurable = (
            config["configurable"] if config and "configurable" in config else {}
        )
        
        # 遍历当前数据类（cls）的所有字段（f）
        # 如果该字段需要参与初始化（f.init 为 True）
        # 则构建一个键值对字典：
        # 键为字段名（f.name）
        # 值为优先从环境变量（大写字段名）获取，若没有则从 configurable 字典获取（作为备用值）
        values: dict[str, Any] = {
            f.name: os.environ.get(f.name.upper(), configurable.get(f.name))
            for f in fields(cls)
            if f.init
        }
        
        # 将收集到的 values 字典解包（**kwargs），传递给类的构造函数 cls()
        # 注意：这里使用了一个字典推导式 `{k: v for k, v in values.items() if v is not None}`
        # 来过滤掉所有值为 None 的配置项，确保它们能够退回到 dataclass 定义的默认值
        return cls(**{k: v for k, v in values.items() if v is not None})