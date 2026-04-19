import logging

from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from src.graph.types import State
from src.graph.nodes.utils import setup_and_execute_agent_step
from src.tools.python_repl import python_repl_tool


logger = logging.getLogger(__name__)


async def coder_node(
    state: State, config: RunnableConfig
) -> Command[Literal["research_team"]]:
    """
    Coder 节点：负责执行与代码分析/代码处理相关的当前计划步骤。

    Args:
        state: 当前图状态对象，包含消息历史、计划步骤与中间执行结果；本节点会读取并更新其中的执行上下文。
        config: LangGraph 运行时配置，承载模型参数、可观测性配置与调用链上下文等信息。

    Returns:
        返回 `Command[Literal["research_team"]]`，表示当前步骤执行完成后回到 `research_team` 节点做汇聚与后续调度。
    """
    # 记录节点进入日志，便于在多节点协作链路中快速定位 coder 节点的执行起点。
    logger.info("Coder node is coding.")
    # 记录调试信息：当前 coder agent 将携带 python_repl_tool 作为可用工具运行。
    logger.debug(f"[coder_node] Starting coder agent with python_repl_tool")
    
    # 复用通用执行器装配并执行当前步骤：
    # - agent_type 使用 "coder" 指定角色与提示词分支；
    # - tools 仅传入 python_repl_tool，使其具备代码执行/计算能力。
    return await setup_and_execute_agent_step(
        state,
        config,
        "coder",
        [python_repl_tool],
    )
