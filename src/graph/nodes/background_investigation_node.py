import logging
import json
from langchain_core.runnables import RunnableConfig
from ..types import State
from src.config.configuration import Configuration
from src.config.tools import SearchEngine, SELECTED_SEARCH_ENGINE
from src.tools.search import get_web_search_tool

logger = logging.getLogger(__name__)

# 该节点负责根据用户输入的研究主题，进行背景调查，以获取相关的背景信息。
# 在 LangGraph 中，节点签名通常接收当前状态 (State) 和运行配置 (RunnableConfig)
def background_investigation_node(state: State, config: RunnableConfig):
    """
    背景调查节点，根据用户输入的研究主题，通过网络搜索，以获取相关的背景信息。
    Args:
        state: 包含当前状态的字典，包括用户输入的研究主题（clarified_research_topic 或 research_topic）
        config: 运行配置对象，包含节点的配置参数（如最大搜索结果数、是否启用网络搜索等）
    Returns:
        包含背景调查结果的字典，结果为 JSON 字符串格式
    """
    # 记录节点开始运行的日志，方便在控制台或日志平台追踪 Multi-agent 工作流的执行轨迹
    logger.info("background investigation node is running.")
    
    # 通过类方法 from_runnable_config 解析传入的配置对象，实例化配置类，确保配置的安全和强类型访问
    configurable = Configuration.from_runnable_config(config)

    # 背景调查强依赖于网络搜索能力；当配置中显式禁用了网络搜索时，直接跳过此节点逻辑
    if not configurable.enable_web_search:
        logger.info("Web search is disabled, skipping background investigation.")
        # 返回空结果，同时使用 json.dumps 和 ensure_ascii=False 确保输出的 JSON 字符串能正确包含中文等非 ASCII 字符
        return {"background_investigation_results": json.dumps([], ensure_ascii=False)}

    # 从当前状态 (State) 提取查询词：优先使用经过澄清优化的研究主题 (clarified_research_topic)，若无则回退到原始研究主题
    query = state.get("clarified_research_topic") or state.get("research_topic")
    
    # 初始化一个空列表，用于收集后续网络搜索返回并解析好的内容块
    background_investigation_results = []
    
    # 针对特定的搜索引擎 (Tavily) 采用专门的解析和防御性编程逻辑
    if SELECTED_SEARCH_ENGINE == SearchEngine.TAVILY.value:
        # 获取 Web Search Tool 实例（动态传入最大搜索结果数配置），并同步调用 .invoke(query) 发起搜索请求
        searched_content = get_web_search_tool(
            max_search_results=configurable.max_search_results
        ).invoke(query)
        
        # 防御性判断：检查返回值是否为元组。某些版本的工具可能会以 tuple 的形式返回 (结果, 元数据)，此时我们需要提取第一个元素
        if isinstance(searched_content, tuple):
            searched_content = searched_content[0]
        
        # 处理字符串类型的 JSON 响应（修复后的 Tavily Tool 可能会直接返回序列化后的 JSON 字符串）
        if isinstance(searched_content, str):
            try:
                # 尝试将字符串解析为 Python 对象，以应对不可预知的外部 API 响应
                parsed = json.loads(searched_content)
                
                # 如果解析后是字典，并且包含 "error" 键，说明服务端返回了错误信息，记录 error 级别日志
                if isinstance(parsed, dict) and "error" in parsed:
                    logger.error(f"Tavily search error: {parsed['error']}")
                    # 发生错误时重置结果为空列表，避免工作流中断
                    background_investigation_results = []
                    
                # 如果解析后是一个列表，说明是正常的搜索结果数组
                elif isinstance(parsed, list):
                    # 遍历列表提取信息并组装成 Markdown 格式。
                    # 此处使用字典的 .get() 方法，提供默认值以防止键丢失引发 KeyError 崩溃（防御性编程）
                    background_investigation_results = [
                        f"## {elem.get('title', 'Untitled')}\n\n{elem.get('content', 'No content')}" 
                        for elem in parsed
                    ]
                else:
                    # 如果解析出的对象既不是包含 error 的字典也不是列表，记录意料之外的格式日志
                    logger.error(f"Unexpected Tavily response format: {searched_content}")
                    background_investigation_results = []
                    
            except json.JSONDecodeError:
                # 捕获 JSON 解析异常（例如返回了纯文本而不是 JSON），记录日志并返回空结果，保障节点健壮性
                logger.error(f"Failed to parse Tavily response as JSON: {searched_content}")
                background_investigation_results = []
                
        # 处理旧版格式的响应：直接返回了一个列表结构
        elif isinstance(searched_content, list):
            # 同样遍历旧版列表，提取并安全地（使用 .get）组装为 Markdown 格式字符串数组
            background_investigation_results = [
                f"## {elem.get('title', 'Untitled')}\n\n{elem.get('content', 'No content')}" for elem in searched_content
            ]
            # 对于旧版逻辑，将组装好的 Markdown 数组用双换行符拼接为长文本，然后直接返回以更新状态字典
            return {
                "background_investigation_results": "\n\n".join(
                    background_investigation_results
                )
            }
        else:
            # 当返回结果既不是 tuple、str 也不是 list 时，记录数据异常并优雅降级为空列表
            logger.error(
                f"Tavily search returned malformed response: {searched_content}"
            )
            background_investigation_results = []
    else:
        # 如果使用的是除 Tavily 外的其他搜索引擎（如 DuckDuckGo 等），则假设其返回的格式已正确封装，直接调用并获取结果
        background_investigation_results = get_web_search_tool(
            max_search_results=configurable.max_search_results
        ).invoke(query)
    
    # 最终更新节点状态：将收集到的 background_investigation_results 列表（或内容）
    # 序列化为 JSON 字符串写入 State，确保下游 Agent 或节点可正确消费包含非 ASCII 字符的数据
    return {
        "background_investigation_results": json.dumps(
            background_investigation_results, ensure_ascii=False
        )
    }