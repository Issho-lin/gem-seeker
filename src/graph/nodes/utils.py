import logging
import json

from typing import Any

logger = logging.getLogger(__name__)

def needs_clarification(state: dict) -> bool:
    """
    根据当前状态（state）检查是否需要澄清（即是否需要向用户追问）。
    集中管理用于确定何时继续澄清的逻辑。
    用于判断“是否还需要继续向用户追问（澄清问题）”
    """
    # 是否启用了追问功能。
    if not state.get("enable_clarification", False):
        return False
    # 当前已经进行了多少轮追问，默认值是 0（表示还没开始追问）。
    clarification_rounds = state.get("clarification_rounds", 0)
    # 追问是否已经彻底完成。
    is_clarification_complete = state.get("is_clarification_complete", False)
    # 系统允许的最大追问轮数，防止 AI 死循环一直问用户，默认值是 3 轮。
    max_clarification_rounds = state.get("max_clarification_rounds", 3)

    # 已经开始追问，且追问未完成，且当前追问轮数不能超过最大追问轮数。
    return (
        clarification_rounds > 0
        and not is_clarification_complete
        and clarification_rounds <= max_clarification_rounds
    )


def preserve_state_meta_fields(state: State) -> dict:
    """
    提取在状态流转（转换）过程中应当被保留的元数据/配置字段。
    
    这些字段对于工作流的连续性至关重要，并且应当被显式地包含在所有的 Command.update 字典中，以防止它们被重置为默认值。
    
    Args:
        state: Current state object
        
    Returns:
        Dict of meta fields to preserve
    """
    return {
        "locale": state.get("locale", "en-US"),
        "research_topic": state.get("research_topic", ""),
        "clarified_research_topic": state.get("clarified_research_topic", ""),
        "clarification_history": state.get("clarification_history", []),
        "enable_clarification": state.get("enable_clarification", False),
        "max_clarification_rounds": state.get("max_clarification_rounds", 3),
        "clarification_rounds": state.get("clarification_rounds", 0),
        "resources": state.get("resources", []),
    }


def validate_and_fix_plan(plan, enforce_web_search: bool = False, enable_web_search: bool = True) -> dict:
    """
    行为：接收一个由 LLM 生成的计划（ plan 字典），并对其进行两步核心的修复：
    1. 字段补全（修复缺失的 step_type ）
    - 遍历计划中的每一个步骤（ step ），检查是否缺少 step_type 字段或该字段为空。
    - 如果缺失，它会根据该步骤是否需要网络搜索（ need_search ）来进行 逻辑反推 。
    - 如果 need_search 为 True ，就推断这个步骤的类型是 research （研究）；否则推断为 analysis （分析）。
    2. 强制执行网络搜索要求
    - 在 enforce_web_search （强制搜索）和 enable_web_search （全局搜索开关）同时开启时，检查整个计划中是否至少有一个步骤开启了 need_search=True
    - 情况 A ：有步骤，但都不联网。函数会找到 第一个 类型为 research 的步骤，强行把它的 need_search 改为 True 。
    - 情况 B ：有步骤，但连 research 类型的步骤都没有，强行把计划的 第 1 个步骤 篡改为 research 类型，并开启联网。
    - 情况 C ：LLM生成了一个空计划（没有步骤）。函数会“无中生有”，直接为计划塞入一个名为 "Initial Research" 的默认搜索步骤。

    目的：
    1. 防止工作流崩溃或死循环（路由安全性） 
    - 在 LangGraph 中，通常会有条件边（Conditional Edges）根据 step_type 来决定下一个执行的节点（例如：如果是 research 就交给 Researcher Agent，如果是 analysis 就交给 Analyzer Agent）。
    - 如果 LLM 漏掉了这个字段，图的路由逻辑就会报错或者陷入死胡同。
    2. 抑制大模型的“幻觉”与“偷懒”
    - 有时候，用户的问题明明需要查阅最新资料（比如“今天某某公司的股价是多少”），但 LLM Planner 可能会过度自信，生成一个纯分析而不包含任何搜索动作的计划，试图依靠自己的预训练权重“幻觉”出答案。

    Args:
        plan: 需要被验证的计划字典
        enforce_web_search: 如果为 True，确保至少有一个步骤需要 need_search=True
        enable_web_search: 如果为 False，跳过网络搜索强制执行（优先级高）

    Returns:
        验证并修复后的计划字典
    """
    if not isinstance(plan, dict):
        return plan

    steps = plan.get("steps", [])

    # ============================================================
    # 修复缺失的 step_type 字段
    # ============================================================
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        
        # 如果步骤缺少 step_type 字段，或者 step_type 字段为空
        if "step_type" not in step or not step.get("step_type"):
            # 根据 need_search 值推断 step_type，need_search=True 时为 research，否则为 analysis
            inferred_type = "research" if step.get("need_search", False) else "analysis"
            step["step_type"] = inferred_type

    # ============================================================
    # 强制执行网络搜索要求
    # 如果网络搜索功能被禁用了，则跳过此强制执行逻辑 (enable_web_search=False 具有最高优先级)
    # ============================================================
    if enforce_web_search and enable_web_search:
        # 检查是否有任何一个步骤（step）的 need_search 字段为 true（只检查类型为字典的步骤）
        has_search_step = any(
            step.get("need_search", False)
            for step in steps 
            if isinstance(step, dict)
        )

        # 如果当前计划没有任何网络搜索步骤，且计划步骤列表(steps)不为空
        if not has_search_step and steps:
            # 确保第一个研究步骤（research）开启了网络搜索
            # 遍历所有的步骤，idx是索引，step是具体的步骤字典
            for idx, step in enumerate(steps):
                # 检查当前步骤是否是字典类型，并且它的 step_type 是不是 "research"
                if isinstance(step, dict) and step.get("step_type") == "research":
                    # 找到了！强行把这个研究步骤的 "need_search" 设置为 True
                    step["need_search"] = True
                    # 记录一条日志，说明在哪个索引位置强制开启了网络搜索
                    logger.info(f"Enforced web search on research step at index {idx}")
                    # 既然已经找到了第一个并开启了搜索，就不需要再继续遍历了，跳出循环
                    break
            # 这个 else 是和上面的 for 循环配对的 (for-else语法)。
            # 如果上面的 for 循环完整执行完毕(没有被 break 打断)，就会执行这里的代码。
            # 换句话说，这意味着：虽然有步骤，但没有任何一个步骤的 step_type 是 "research"。
            else:
                # 兜底策略：如果不存在任何研究步骤，就把计划里的第一个步骤强行转换为开启网络搜索的研究步骤。
                # 这确保了按照业务要求，至少会有一个步骤执行网络搜索。
                # 检查第一个步骤（索引为 0）是否是字典类型
                if isinstance(steps[0], dict):
                    # 强行把第一个步骤的类型改成 "research"
                    steps[0]["step_type"] = "research"
                    # 强行给第一个步骤开启网络搜索
                    steps[0]["need_search"] = True
                    # 记录一条日志，说明把第一个步骤强转成了网络搜索研究步骤
                    logger.info(
                        "Converted first step to research with web search enforcement"
                    )
        # 另一种情况：如果当前计划没有任何网络搜索步骤，而且计划步骤列表(steps)本身就是空的
        elif not has_search_step and not steps:
            # 记录一条警告日志，说明大模型生成了一个没有步骤的空计划，现在要添加一个默认步骤
            logger.warning("Plan has no steps. Adding default research step.")
            # 强行给计划创建一个步骤列表，里面塞入一个写死的、默认开启网络搜索的初始研究步骤
            plan["steps"] = [
                {
                    "need_search": True,                  # 开启网络搜索
                    "title": "Initial Research",          # 步骤标题：初始研究
                    "description": "Gather information about the topic", # 步骤描述：收集关于主题的信息
                    "step_type": "research",              # 步骤类型：研究
                }
            ]

    return plan


def extract_plan_content(plan_data: str | dict | Any) -> str:
    """
    安全地从不同类型的数据结构中提取规划 (Plan) 的内容字符串。
    
    Args:
        plan_data: 包含规划信息的数据，可能是纯字符串、LangChain 的 AIMessage 对象、
                   或者包含 'content' 字段的字典。
        
    Returns:
        str: 统一提取出的规划内容字符串。
             如果输入是字典，则序列化为 JSON 字符串；其他类型则尝试提取其原始字符串。
    """
    if isinstance(plan_data, str):
        # 1. 最简单的情况：如果已经是纯字符串，直接原样返回
        return plan_data
    elif hasattr(plan_data, 'content') and isinstance(plan_data.content, str):
        # 2. 如果是 LangChain 的 Message 对象 (如 AIMessage) 或是具备 content 属性的自定义对象
        #    通过 hasattr 进行鸭子类型 (Duck Typing) 检查，提取其 content 属性
        logger.debug(f"Extracting plan content from message object of type {type(plan_data).__name__}")
        return plan_data.content
    elif isinstance(plan_data, dict):
        # 3. 如果是一个字典，情况会变得复杂，需要防御性地逐层检查
        # 首先检查它是否是一个类似 AIMessage 序列化后的字典结构 (包含 content 字段)
        if "content" in plan_data:
            if isinstance(plan_data["content"], str):
                # 3.1 content 本身就是字符串，直接返回
                logger.debug("Extracting plan content from dict with content field")
                return plan_data["content"]
            if isinstance(plan_data["content"], dict):
                # 3.2 content 嵌套了一个字典，需要将其序列化为 JSON 字符串
                # 使用 ensure_ascii=False 保证中文字符等不会被转义为 \uXXXX
                logger.debug("Converting content field dict to JSON string")
                return json.dumps(plan_data["content"], ensure_ascii=False)
            else:
                # 3.3 content 是其他未知类型 (如 list/int 等)，强制转换为字符串作为最终降级方案
                logger.warning(f"Unexpected type for 'content' field in plan_data dict: {type(plan_data['content']).__name__}, converting to string")
                return str(plan_data["content"])
        else:
            # 3.4 如果字典里没有 content 字段，说明整个字典就是规划数据本身
            # 直接将整个字典序列化为 JSON 字符串
            logger.debug("Converting plan dictionary to JSON string")
            return json.dumps(plan_data)
    else:
        # 4. 对于完全未知的类型 (如 List, Integer, 或者自定义类的实例)，
        #    记录警告日志，并尝试使用内置的 str() 进行兜底转换
        logger.warning(f"Unexpected plan data type {type(plan_data).__name__}, attempting to convert to string")
        return str(plan_data)

import os

from typing import Literal
from functools import partial

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import HumanMessage, ToolMessage

from src.graph.types import State
from src.config.configuration import Configuration
from src.llms.llm import get_llm_token_limit_by_type
from src.config.agents import AGENT_LLM_MAP
from src.utils.context_manager import ContextManager, validate_message_content
from src.agents.agents import create_agent
from src.utils.json_utils import sanitize_tool_response


def validate_web_search_usage(messages: list, agent_name: str = "agent") -> bool:
    """
    校验 Agent 在执行过程中是否实际调用过 `web_search` 工具。
    因为“模型说自己搜过”不等于“系统里真的调用过工具”，所以必须做这层校验。

    Args:
        messages: Agent 执行过程中的消息列表（包含 AIMessage/ToolMessage 等）
        agent_name: Agent 名称（用于日志标识）

    Returns:
        bool: 若检测到调用过 `web_search` 返回 True，否则返回 False
    """
    # 默认假设未使用搜索工具，后续命中任一证据再置为 True
    web_search_used = False
    
    # 顺序扫描消息流，寻找“调用了 web_search”的证据
    for message in messages:
        # 证据 1：收到来自 web_search 的 ToolMessage（最直接）
        if isinstance(message, ToolMessage) and message.name == "web_search":
            web_search_used = True
            logger.info(f"[VALIDATION] {agent_name} received ToolMessage from web_search tool")
            break
            
        # 证据 2：AIMessage 中的 tool_calls 里包含 web_search 调用记录
        if hasattr(message, 'tool_calls') and message.tool_calls:
            for tool_call in message.tool_calls:
                if tool_call.get('name') == "web_search":
                    web_search_used = True
                    logger.info(f"[VALIDATION] {agent_name} called web_search tool")
                    break
            # 若已命中，提前跳出外层循环，减少无效扫描
            if web_search_used:
                break
                    
        # 证据 3：兜底检查 message.name 字段是否直接标识为 web_search
        if hasattr(message, 'name') and message.name == "web_search":
            web_search_used = True
            logger.info(f"[VALIDATION] {agent_name} used web_search tool")
            break
    
    # 若最终未命中任何证据，记录告警，便于定位“未触发搜索”的原因
    if not web_search_used:
        logger.warning(f"[VALIDATION] {agent_name} did not use web_search tool")
        
    # 返回最终校验结果
    return web_search_used

async def _execute_agent_step(
    state: State, agent, agent_name: str, config: RunnableConfig = None
) -> Command[Literal["research_team"]]:
    """
    使用指定 Agent 执行“当前计划中的一个步骤”，并回写状态。
    通过“只拿一个未执行 step”保证按计划顺序推进，而不是并发乱跑。
    所以不是“执行整份计划”，而是“ 按顺序执行计划中的一个最小单元 ”。
    """
    # logger.debug(f"[_execute_agent_step] Starting execution for agent: {agent_name}")
    
    # 读取当前计划与历史观察结果，作为本轮执行的基础上下文
    current_plan = state.get("current_plan")
    plan_title = current_plan.title
    observations = state.get("observations", [])
    # logger.debug(f"[_execute_agent_step] Plan title: {plan_title}, observations count: {len(observations)}")

    # 从计划中找到“第一个尚未执行”的步骤，并同时收集已完成步骤用于提示词拼接
    current_step = None
    completed_steps = []
    for idx, step in enumerate(current_plan.steps):
        if not step.execution_res:
            current_step = step
            # logger.debug(f"[_execute_agent_step] Found unexecuted step at index {idx}: {step.title}")
            break
        else:
            completed_steps.append(step)

    # 若没有可执行步骤，直接返回到 research_team，避免空跑或异常
    if not current_step:
        # logger.warning(f"[_execute_agent_step] No unexecuted step found in {len(current_plan.steps)} total steps")
        return Command(
            update=preserve_state_meta_fields(state),
            goto="research_team"
        )

    # logger.info(f"[_execute_agent_step] Executing step: {current_step.title}, agent: {agent_name}")
    # logger.debug(f"[_execute_agent_step] Completed steps so far: {len(completed_steps)}")

    # 将已完成步骤整理成结构化文本，帮助当前步骤继承上下文与历史发现
    completed_steps_info = ""
    if completed_steps:
        completed_steps_info = "# Completed Research Steps\n\n"
        for i, step in enumerate(completed_steps):
            completed_steps_info += f"## Completed Step {i + 1}: {step.title}\n\n"
            completed_steps_info += f"<finding>\n{step.execution_res}\n</finding>\n\n"

    # 组装 Agent 输入：研究主题 + 已完成步骤摘要 + 当前步骤 + 语言区域
    agent_input = {
        "messages": [
            HumanMessage(
                content=f"# Research Topic\n\n{plan_title}\n\n{completed_steps_info}# Current Step\n\n## Title\n\n{current_step.title}\n\n## Description\n\n{current_step.description}\n\n## Locale\n\n{state.get('locale', 'en-US')}"
            )
        ]
    }

    # 针对 researcher 角色补充额外指令（资源文件提示 + 引用规范约束）
    if agent_name == "researcher":
        # 若用户提供了资源文件，强制提醒优先使用 local_search_tool
        if state.get("resources"):
            resources_info = "**The user mentioned the following resource files:**\n\n"
            for resource in state.get("resources"):
                resources_info += f"- {resource.title} ({resource.description})\n"

            agent_input["messages"].append(
                HumanMessage(
                    content=resources_info
                    + "\n\n"
                    + "You MUST use the **local_search_tool** to retrieve the information from the resource files.",
                )
            )

        # 统一引用输出格式，避免正文内联引用造成可读性下降
        agent_input["messages"].append(
            HumanMessage(
                content="IMPORTANT: DO NOT include inline citations in the text. Instead, track all sources and include a References section at the end using link reference format. Include an empty line between each citation for better readability. Use this format for each reference:\n- [Source Title](URL)\n\n- [Another Source](URL)",
                name="system",
            )
        )

    # 读取并校验递归限制：环境变量合法且为正则使用，否则回退默认值
    default_recursion_limit = 25
    try:
        env_value_str = os.getenv("AGENT_RECURSION_LIMIT", str(default_recursion_limit))
        parsed_limit = int(env_value_str)

        if parsed_limit > 0:
            recursion_limit = parsed_limit
            # logger.info(f"Recursion limit set to: {recursion_limit}")
        else:
            # logger.warning(
            #     f"AGENT_RECURSION_LIMIT value '{env_value_str}' (parsed as {parsed_limit}) is not positive. "
            #     f"Using default value {default_recursion_limit}."
            # )
            recursion_limit = default_recursion_limit
    except ValueError:
        # raw_env_value = os.getenv("AGENT_RECURSION_LIMIT")
        # logger.warning(
        #     f"Invalid AGENT_RECURSION_LIMIT value: '{raw_env_value}'. "
        #     f"Using default value {default_recursion_limit}."
        # )
        recursion_limit = default_recursion_limit

    # logger.info(f"Agent input: {agent_input}")
    
    # 调用前先做消息内容校验，防止 content 字段类型不合法导致模型调用失败
    try:
        validated_messages = validate_message_content(agent_input["messages"])
        agent_input["messages"] = validated_messages
    except Exception as validation_error:
        logger.error(f"Error validating agent input messages: {validation_error}")
    
    # 应用上下文压缩（Issue #721）：防止输入超过模型 token 上限
    llm_token_limit = get_llm_token_limit_by_type(AGENT_LLM_MAP[agent_name])
    if llm_token_limit:
        # 压缩前做一个粗略 token 估算（按空格分词统计）
        # token_count_before = sum(
        #     len(str(msg.content).split()) for msg in agent_input.get("messages", []) if hasattr(msg, "content")
        # )
        # 保留前缀关键消息并压缩其余内容
        compressed_state = ContextManager(llm_token_limit, preserve_prefix_message_count=3).compress_messages(
            {"messages": agent_input["messages"]}
        )
        # 使用压缩后的消息作为最终输入
        agent_input["messages"] = compressed_state.get("messages", [])
        # 压缩后再次估算 token，便于观察压缩效果
        # token_count_after = sum(
        #     len(str(msg.content).split()) for msg in agent_input.get("messages", []) if hasattr(msg, "content")
        # )
        # logger.info(
        #     f"Context compression for {agent_name}: {len(compressed_state.get('messages', []))} messages, "
        #     f"estimated tokens before: ~{token_count_before}, after: ~{token_count_after}"
        # )
    
    # 异步调用 Agent 执行当前步骤；递归限制用于约束图内调用深度
    try:
        result = await agent.ainvoke(
            input=agent_input, config={"recursion_limit": recursion_limit}
        )
    except Exception as e:
        # import traceback

        # error_traceback = traceback.format_exc()
        # error_message = f"Error executing {agent_name} agent for step '{current_step.title}': {str(e)}"
        # logger.exception(error_message)
        # logger.error(f"Full traceback:\n{error_traceback}")
        
        # 针对 content 相关字段缺失报错，输出更细粒度诊断信息
        # if "Field required" in str(e) and "content" in str(e):
        #     logger.error(f"Message content validation error detected")
        #     for i, msg in enumerate(agent_input.get('messages', [])):
        #         logger.error(f"Message {i}: type={type(msg).__name__}, "
        #                     f"has_content={hasattr(msg, 'content')}, "
        #                     f"content_type={type(msg.content).__name__ if hasattr(msg, 'content') else 'N/A'}, "
        #                     f"content_len={len(str(msg.content)) if hasattr(msg, 'content') and msg.content else 0}")

        # 生成可读的错误结果并写入当前步骤，保证流程可恢复而非直接崩溃
        detailed_error = f"[ERROR] {agent_name.capitalize()} Agent Error\n\nStep: {current_step.title}\n\nError Details:\n{str(e)}\n\nPlease check the logs for more information."
        current_step.execution_res = detailed_error

        # 回写错误消息与观察结果，并回到 research_team 继续后续调度
        return Command(
            update={
                "messages": [
                    HumanMessage(
                        content=detailed_error,
                        name=agent_name,
                    )
                ],
                "observations": observations + [detailed_error],
                **preserve_state_meta_fields(state),
            },
            goto="research_team",
        )

    # 处理成功结果：取最后一条消息作为本步骤输出主体
    response_content = result["messages"][-1].content
    
    # 清洗响应文本，移除异常 token/噪声并在必要时截断
    response_content = sanitize_tool_response(str(response_content))
    
    # logger.debug(f"{agent_name.capitalize()} full response: {response_content}")

    # researcher 角色可选启用“是否调用过 web_search”的执行校验
    web_search_validated = True
    should_validate = agent_name == "researcher"
    validation_info = ""

    if should_validate:
        # 从运行配置读取校验开关
        configurable = Configuration.from_runnable_config(config) if config else Configuration()
        # 若强制校验开启且 web_search 功能本身开启，则执行校验
        if configurable.enforce_researcher_search and configurable.enable_web_search:
            web_search_validated = validate_web_search_usage(result["messages"], agent_name)
            
            # 若未使用 web_search，则给 observations 附加警告信息提醒人工复核
            if not web_search_validated:
                # logger.warning(f"[VALIDATION] Researcher did not use web_search tool. Adding reminder to response.")
                validation_info = (
                    "\n\n[WARNING] This research was completed without using the web_search tool. "
                    "Please verify that the information provided is accurate and up-to-date."
                    "\n\n[VALIDATION WARNING] Researcher did not use the web_search tool as recommended."
                )

    # 将本轮输出写回当前步骤，标记该步骤已执行完成
    current_step.execution_res = response_content
    # logger.info(f"Step '{current_step.title}' execution completed by {agent_name}")

    # 保留 Agent 返回的全部消息（含中间工具调用与工具结果），便于前端完整流式展示
    agent_messages = result.get("messages", [])
    # logger.debug(
    #     f"{agent_name.capitalize()} returned {len(agent_messages)} messages. "
    #     f"Message types: {[type(msg).__name__ for msg in agent_messages]}"
    # )
    
    # 统计工具消息数量，便于评估该步骤的工具使用强度
    # tool_message_count = sum(1 for msg in agent_messages if isinstance(msg, ToolMessage))
    # if tool_message_count > 0:
    #     logger.info(
    #         f"{agent_name.capitalize()} agent made {tool_message_count} tool calls. "
    #         f"All tool results will be preserved and streamed to frontend."
    #     )

    # 回写消息与观察结果，并路由回 research_team 推进整体工作流
    return Command(
        update={
            "messages": agent_messages,
            "observations": observations + [response_content + validation_info],
            **preserve_state_meta_fields(state),
        },
        goto="research_team",
    )

async def setup_and_execute_agent_step(
    state: State,
    config: RunnableConfig,
    agent_type: str,
    default_tools: list,
) -> Command[Literal["research_team"]]:
    """准备并执行一次 Agent 步骤：先装配 Agent，再调用单步执行器。

    该函数抽取了 researcher_node 和 coder_node 的共用逻辑：
    1. 基于 agent_type 过滤并装配 MCP 工具
    2. 组装带上下文压缩钩子的 Agent
    3. 执行当前计划中的下一步并返回 Command

    Args:
        state: 当前工作流状态
        config: 可运行配置（包含 MCP/中断等参数）
        agent_type: Agent 类型（如 "researcher" 或 "coder"）
        default_tools: 默认工具列表（基础能力集合）

    Returns:
        Command: 用于更新状态并回到 research_team
    """
    # 将 RunnableConfig 解析为项目内部统一配置对象，便于后续取字段
    configurable = Configuration.from_runnable_config(config)
    # 存放“当前 agent 可接入”的 MCP 服务器配置
    mcp_servers = {}
    # 记录工具名 -> 所属 MCP 服务名，用于后续给工具描述打标签
    enabled_tools = {}
    # 复制默认工具列表，避免原列表被原地修改产生副作用
    loaded_tools = default_tools[:]
    
    # 从状态中读取 locale 并传给 create_agent（修复 #743 的语言获取问题）
    locale = state.get("locale", "en-US")

    # 解析 MCP 配置：仅提取当前 agent_type 允许接入且有启用工具的服务器
    if configurable.mcp_settings:
        # 遍历所有 MCP 服务器定义
        for server_name, server_config in configurable.mcp_settings["servers"].items():
            # 过滤条件：
            # 1) 至少配置了 enabled_tools
            # 2) 当前 agent_type 在 add_to_agents 白名单中
            if (
                server_config["enabled_tools"]
                and agent_type in server_config["add_to_agents"]
            ):
                # 仅保留创建 MCP 客户端所需的关键字段，避免把无关配置透传下去
                mcp_servers[server_name] = {
                    k: v
                    for k, v in server_config.items()
                    if k in ("transport", "command", "args", "url", "env", "headers")
                }
                # 建立“工具 -> 服务”映射，后续用于筛选工具并补充来源信息
                for tool_name in server_config["enabled_tools"]:
                    enabled_tools[tool_name] = server_name

    # 如果存在可用 MCP 服务，则动态加载其工具并合并到 loaded_tools
    if mcp_servers:
        # 使用多服务器 MCP 客户端统一拉取工具列表
        client = MultiServerMCPClient(mcp_servers)
        # 异步获取所有 MCP 工具定义
        all_tools = await client.get_tools()
        # 仅保留配置中允许的工具，并追加到最终工具列表
        for tool in all_tools:
            if tool.name in enabled_tools:
                # 在描述中写入来源服务名，方便模型理解工具来源与职责
                tool.description = (
                    f"Powered by '{enabled_tools[tool.name]}'.\n{tool.description}"
                )
                # 将 MCP 工具并入可用工具集合
                loaded_tools.append(tool)

    # 获取当前 agent 对应模型的 token 上限，用于后续上下文压缩
    llm_token_limit = get_llm_token_limit_by_type(AGENT_LLM_MAP[agent_type])
    # 构建 pre_model_hook：在每次模型调用前压缩消息，降低上下文溢出风险
    pre_model_hook = partial(ContextManager(llm_token_limit, 3).compress_messages)
    # 创建 Agent：注入角色类型、工具列表、压缩钩子、工具中断配置与 locale
    agent = create_agent(
        agent_type,
        agent_type,
        loaded_tools,
        agent_type,
        pre_model_hook,
        interrupt_before_tools=configurable.interrupt_before_tools,
        locale=locale,
    )
    # 将已装配好的 Agent 交给单步执行器执行当前计划步骤
    return await _execute_agent_step(state, agent, agent_type, config)
