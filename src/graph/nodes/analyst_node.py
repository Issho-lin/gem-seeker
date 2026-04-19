import logging

from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from src.graph.types import State
from src.graph.nodes.utils import setup_and_execute_agent_step

logger = logging.getLogger(__name__)

async def analyst_node(
    state: State, config: RunnableConfig
) -> Command[Literal["research_team"]]:
    """Analyst 节点：负责执行不需要代码执行的推理与分析任务。
    这个节点只负责思考和判断，不负责外部检索和执行

    该节点处理的任务包括：
    - 对来自多个来源的信息进行交叉验证
    - 综合归纳研究发现
    - 对比分析
    - 模式识别与趋势分析
    - 不需要编写代码的一般推理任务
    """
    logger.info("Analyst node is analyzing.")
    logger.debug(f"[analyst_node] Starting analyst agent for reasoning/analysis tasks")
    
    # Analyst uses no tools - pure LLM reasoning
    return await setup_and_execute_agent_step(
        state,
        config,
        "analyst",
        [],  # No tools - pure reasoning
    )
