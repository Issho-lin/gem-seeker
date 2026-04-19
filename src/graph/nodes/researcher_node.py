import logging

from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from src.config.configuration import Configuration
from src.graph.types import State
from src.tools.search import get_web_search_tool
from src.tools.crawl import crawl_tool
from src.tools.retriever import get_retriever_tool
from src.graph.nodes.utils import setup_and_execute_agent_step


logger = logging.getLogger(__name__)


async def researcher_node(
    state: State, config: RunnableConfig
) -> Command[Literal["research_team"]]:
    """研究员节点：负责组装 researcher 可用工具并执行当前计划步骤。"""
    # logger.info("Researcher node is researching.")
    # logger.debug(f"[researcher_node] Starting researcher agent")
    
    # 将 RunnableConfig 解析为统一配置对象，便于读取开关与参数
    configurable = Configuration.from_runnable_config(config)
    # logger.debug(f"[researcher_node] Max search results: {configurable.max_search_results}")
    
    # 初始化本轮 researcher 的工具列表
    tools = []
    
    if configurable.enable_web_search:
        # 开启联网时：注入 web搜索工具与页面抓取工具
        tools.extend([get_web_search_tool(configurable.max_search_results), crawl_tool])
    else:
        # 关闭联网时：只保留本地检索/推理路径
        logger.info("[researcher_node] Web search is disabled, using only local RAG")
    
    # 基于资源文件构建本地检索工具（无资源时可能返回 None）
    retriever_tool = get_retriever_tool(state.get("resources", []))
    if retriever_tool:
        # logger.debug(f"[researcher_node] Adding retriever tool to tools list")
        # 将本地检索工具插入到首位，提升其被优先使用的概率
        tools.insert(0, retriever_tool)
    
    # Warn if no tools are available
    # if not tools:
    #     logger.warning("[researcher_node] No tools available (web search disabled, no resources). "
    #                    "Researcher will operate in pure reasoning mode.")
    
    # logger.info(f"[researcher_node] Researcher tools count: {len(tools)}")
    # logger.debug(f"[researcher_node] Researcher tools: {[tool.name if hasattr(tool, 'name') else str(tool) for tool in tools]}")
    # logger.info(f"[researcher_node] enforce_researcher_search={configurable.enforce_researcher_search}, "
    #             f"enable_web_search={configurable.enable_web_search}")
    
    # 交给通用执行器：创建/装配 researcher agent 并执行当前未完成步骤
    return await setup_and_execute_agent_step(
        # 当前工作流状态（包含计划、观察、资源等）
        state,
        # 运行配置（包含中断/MCP/开关等）
        config,
        # 指定当前执行角色为 researcher
        "researcher",
        # 传入本节点动态组装后的工具列表
        tools,
    )
