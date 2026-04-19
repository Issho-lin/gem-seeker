import logging
from typing import List, Optional

from langgraph.types import Command

from src.graph.utils import reconstruct_clarification_history
from src.rag.retriever import Resource
from src.config.report_style import ReportStyle
from src.config.configuration import get_recursion_limit
from src.config.loader import get_bool_env, get_str_env
from src.server.state import app_state

logger = logging.getLogger(__name__)

def astream_workflow_generator(
    messages: List[dict],
    thread_id: str,
    resources: List[Resource],
    max_plan_iterations: int,
    max_step_num: int,
    max_search_results: int,
    auto_accepted_plan: bool,
    interrupt_feedback: str,
    mcp_settings: dict,
    enable_background_investigation: bool,
    enable_web_search: bool,
    report_style: ReportStyle,
    enable_deep_thinking: bool,
    enable_clarification: bool,
    max_clarification_rounds: int,
    locale: str = "en-US",
    interrupt_before_tools: Optional[List[str]] = None,
):
    """
    组装并执行工作流输入，支持普通启动与中断恢复两种入口。

    Args:
        messages: 对话消息历史列表，通常包含用户/助手多轮上下文。
        thread_id: 当前工作流线程 ID，用于状态隔离与日志追踪。
        resources: 外部注入的参考资源列表（RAG 检索可用上下文）。
        max_plan_iterations: 计划允许重规划的最大轮次（防止无限循环）。
        max_step_num: 单次计划允许的最大步骤数（约束任务复杂度）。
        max_search_results: 每次搜索工具调用允许返回的最大结果数。
        auto_accepted_plan: 是否自动接受计划；为 False 时可进入人工确认流程。
        interrupt_feedback: 人工中断后恢复时附带的反馈文本。
        mcp_settings: MCP 相关配置字典（模型上下文/工具协议参数）。
        enable_background_investigation: 是否启用背景调查节点。
        enable_web_search: 是否允许图内调用 Web 搜索工具。
        report_style: 最终报告风格枚举（如简洁/详细等）。
        enable_deep_thinking: 是否启用深度思考模式。
        enable_clarification: 是否启用需求澄清流程。
        max_clarification_rounds: 允许的最大澄清轮数。
        locale: 语言区域设置，影响提示词和输出语言（默认 en-US）。
        interrupt_before_tools: 在指定工具调用前触发中断的人机协作配置。
    """
    # 重建澄清(Clarification)历史记录。在复杂的 AI 任务中，如果用户的需求不明确，
    # AI 可能会先反问用户，这个步骤用于从消息历史中提取这些“澄清问答”的上下文。
    # 删除AI的信息，只保留用户的消息
    logger.debug(f"[{thread_id}] Reconstructing clarification history")
    clarification_history = reconstruct_clarification_history(messages)

    logger.debug(f"[{thread_id}] Building clarified topic from history")
    clarified_topic, clarification_history = build_clarified_topic_from_history(clarification_history)

    # 获取用户最后一次发送的消息内容
    latest_message_content = messages[-1]["content"] if messages else ""
    # 如果有澄清过的主题就用澄清过的，否则就用用户最后一次说的内容作为研究主题
    clarified_research_topic = clarified_topic or latest_message_content

    workflow_input = {
        "messages": messages,                               # 历史消息列表
        "plan_iterations": 0,                               # 计划迭代次数初始化为 0
        "final_report": "",                                 # 最终报告初始化为空
        "current_plan": None,                               # 当前执行计划初始化为空
        "observations": [],                                 # 观察结果(如搜索结果)初始化为空列表
        "auto_accepted_plan": auto_accepted_plan,           # 是否自动同意执行计划(不让人类插手)
        "enable_background_investigation": enable_background_investigation, # 是否开启背景调查
        "research_topic": latest_message_content,           # 原始研究主题
        "clarification_history": clarification_history,     # 澄清历史
        "clarified_research_topic": clarified_research_topic, # 明确后的研究主题
        "enable_clarification": enable_clarification,       # 是否允许 AI 提出澄清问题
        "max_clarification_rounds": max_clarification_rounds, # 最大允许澄清的回合数
        "locale": locale,                                   # 语言环境 (如 en-US, zh-CN)
    }

     # 如果工作流当前处于暂停状态(比如 AI 生成了计划，等待人类确认)，并且用户提交了反馈意见
    if not auto_accepted_plan and interrupt_feedback:
        logger.debug(f"[{thread_id}] Creating resume command with interrupt_feedback: {interrupt_feedback}")
        # 拼接恢复命令：[用户的反馈意见] + 用户的最后一条消息
        resume_msg = f"[{interrupt_feedback}]"
        if messages:
            resume_msg += f" {messages[-1]['content']}"
        # LangGraph 特性：如果工作流被中断，再次唤醒它时，需要传入一个 Command 对象来 resume(恢复)
        # 这里的 resume_msg 会作为状态更新传入工作流
        workflow_input = Command[tuple[()]](resume=resume_msg)

        workflow_config = {
            "thread_id": thread_id,                       # 线程 ID (用于从数据库恢复对应状态)
            "resources": resources,                       # 提供的参考资源
            "max_plan_iterations": max_plan_iterations,   # 允许修改计划的最大次数
            "max_step_num": max_step_num,                 # 计划中的最大步骤数
            "max_search_results": max_search_results,     # 每次搜索最多返回多少条结果
            "mcp_settings": mcp_settings,                 # MCP (Model Context Protocol) 插件配置
            "enable_web_search": enable_web_search,       # 是否允许网络搜索
            "report_style": report_style.value,           # 生成报告的风格格式
            "enable_deep_thinking": enable_deep_thinking, # 是否开启深度思考模型
            "interrupt_before_tools": interrupt_before_tools, # 在调用哪些工具前需要中断(等待人类确认)
            "recursion_limit": get_recursion_limit(),     # LangGraph 的最大图节点递归深度
        }

        # 读取持久化相关的环境变量
        checkpoint_saver = get_bool_env("LANGGRAPH_CHECKPOINT_SAVER", False)
        checkpoint_url = get_str_env("LANGGRAPH_CHECKPOINT_DB_URL", "")

        # 如果开启了持久化并且配置了数据库 URL，就将检查点保存到数据库
        if checkpoint_saver and checkpoint_url != "":
            # 优先尝试使用在 app.py 启动时初始化的“全局 PostgreSQL 保存器”
            if checkpoint_url.startswith("postgresql://") and app_state.pg_checkpointer:
                logger.info(f"[{safe_thread_id}] Using global PostgreSQL connection pool")
