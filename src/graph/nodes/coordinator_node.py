import logging

from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from langchain_core.messages import AIMessage, HumanMessage

from src.graph.types import State
from src.config.configuration import Configuration
from src.prompts.template import apply_prompt_template
from src.graph.nodes.tools import handoff_to_planner, direct_response, handoff_after_clarification
from src.llms.llm import get_llm_by_type
from src.config.agents import AGENT_LLM_MAP
from src.graph.utils import reconstruct_clarification_history, build_clarified_topic_from_history

logger = logging.getLogger(__name__)

def coordinator_node(
    state: State, config: RunnableConfig
) -> Command[Literal["planner", "background_investigator", "coordinator", "__end__"]]:
    """Coordinator node that communicate with customers and handle clarification.
    与客户沟通并处理需求澄清的协调者节点。
    """
    # 记录日志，表明协调者节点开始工作
    logger.info("Coordinator talking.")
    # 从 RunnableConfig 中提取并实例化配置对象，采用适配器模式解耦内部角色与外部配置
    configurable = Configuration.from_runnable_config(config)

    # 检查状态中是否启用了澄清模式（默认为 False）
    enable_clarification = state.get("enable_clarification", False)
    # 获取初始的研究主题，如果不存在则默认为空字符串
    initial_topic = state.get("research_topic", "")
    # 初始化澄清后的主题为初始主题
    clarified_topic = initial_topic
    # ============================================================
    # BRANCH 1: Clarification DISABLED (Legacy Mode)
    # 分支 1：澄清功能被禁用（传统模式）
    # ============================================================
    if not enable_clarification:
        # 使用普通提示词，并显式传入 locale，确保多语言支持（元数据不丢失）
        messages = apply_prompt_template("coordinator", state, locale=state.get("locale", "en-US"))
        # 向消息列表中追加系统提示词，强制 LLM 不进行澄清，仅使用特定工具
        messages.append(
            {
                "role": "system",
                "content": "Clarification is DISABLED. For research questions, use handoff_to_planner. For greetings or small talk, use direct_response. Do NOT ask clarifying questions.",
            }
        )

        # 绑定 handoff_to_planner 和 direct_response 两个工具供 LLM 选择
        tools = [handoff_to_planner, direct_response]
        # 获取 coordinator 对应的 LLM，绑定工具并调用
        response = get_llm_by_type(AGENT_LLM_MAP["coordinator"]).bind_tools(tools).invoke(messages)

        # 默认下一步跳转到结束节点
        goto = "__end__"
        # 获取当前语言设置
        locale = state.get("locale", "en-US")
        # 记录当前的语言设置日志
        logger.info(f"Coordinator locale: {locale}")
        # 获取当前的研究主题
        research_topic = state.get("research_topic", "")

        # Process tool calls for legacy mode
        # 处理传统模式下的工具调用（Fail-Fast 机制预检）
        if response.tool_calls:
            try:
                # 遍历 LLM 返回的所有工具调用
                for tool_call in response.tool_calls:
                    # 获取工具名称
                    tool_name = tool_call.get("name", "")
                    # 获取工具参数字典
                    tool_args = tool_call.get("args", {})

                    # 如果 LLM 决定将任务移交给规划器 (Planner)
                    if tool_name == "handoff_to_planner":
                        # 记录移交日志
                        logger.info("Handing off to planner")
                        # 更改下一步跳转目标为 planner 节点
                        goto = "planner"

                        # Extract research_topic if provided
                        # 如果工具参数中提取到了新的 research_topic，则更新它
                        if tool_args.get("research_topic"):
                            research_topic = tool_args.get("research_topic")
                        # 成功匹配后跳出循环，只处理第一个匹配的工具调用
                        break
                    # 如果 LLM 决定直接回复用户（例如闲聊或打招呼）
                    elif tool_name == "direct_response":
                        # 记录直接回复日志
                        logger.info("Direct response to user (greeting/small talk)")
                        # 保持下一步跳转目标为结束节点
                        goto = "__end__"
                        # Append direct message to messages list instead of overwriting response
                        # 如果工具参数中包含回复消息，将其作为 AI 消息追加到消息列表中
                        if tool_args.get("message"):
                            messages.append(AIMessage(content=tool_args.get("message"), name="coordinator"))
                        # 成功匹配后跳出循环
                        break

            # 捕获工具处理过程中的异常（防御性编程）
            except Exception as e:
                # 记录错误日志
                logger.error(f"Error processing tool calls: {e}")
                # 发生异常时，默认兜底路由到 planner 节点，保证工作流不中断
                goto = "planner"

        # Do not return early - let code flow to unified return logic below
        # 不在此处提前返回，让代码流转到下方统一的返回逻辑
        # Set clarification variables for legacy mode
        # 为传统模式设置澄清相关的默认状态变量，保持状态结构一致性
        clarification_rounds = 0
        clarification_history = []
        clarified_topic = research_topic

    # ============================================================
    # BRANCH 2: Clarification ENABLED (New Feature)
    # 分支 2：澄清功能被启用（新特性，支持多轮对话循环）
    # ============================================================
    else:
        # Load clarification state
        # 加载当前的澄清轮数，默认为 0
        clarification_rounds = state.get("clarification_rounds", 0)
        # 加载澄清历史记录，并确保它是一个列表
        clarification_history = list(state.get("clarification_history", []) or [])
        # 过滤掉历史记录中的空项（防御性过滤）
        clarification_history = [item for item in clarification_history if item]
        # 获取最大允许的澄清轮数，默认为 3，作为死循环守卫 (Circuit Breaker)
        max_clarification_rounds = state.get("max_clarification_rounds", 3)

        # Prepare the messages for the coordinator
        # 准备传递给协调者的消息列表副本
        state_messages = list(state.get("messages", []))
        # 应用提示词模板，并注入 locale 元数据
        messages = apply_prompt_template("coordinator", state, locale=state.get("locale", "en-US"))

        # 重构澄清历史，从杂乱的状态消息中提取纯净的对话历史
        clarification_history = reconstruct_clarification_history(
            state_messages, clarification_history, initial_topic
        )
        # 基于重构后的历史，生成精简的澄清主题，降低长上下文噪音 (Context Noise)
        clarified_topic, clarification_history = build_clarified_topic_from_history(
            clarification_history
        )
        # 记录重构后的澄清历史日志 (Debug 级别)
        logger.debug("Clarification history rebuilt: %s", clarification_history)

        # 如果存在澄清历史
        if clarification_history:
            # 初始主题取自历史记录的第一条
            initial_topic = clarification_history[0]
            # 最新的用户回复取自历史记录的最后一条
            latest_user_content = clarification_history[-1]
        else:
            # 否则最新用户回复为空
            latest_user_content = ""

        # Add clarification status for first round
        # 如果是第一轮澄清，追加系统提示词告知 LLM 启用澄清模式
        if clarification_rounds == 0:
            messages.append(
                {
                    "role": "system",
                    "content": "Clarification mode is ENABLED. Follow the 'Clarification Process' guidelines in your instructions.",
                }
            )

        # 确定当前的用户回复，如果为空则默认为 "No response"
        current_response = latest_user_content or "No response"
        # 记录当前澄清状态的详细日志
        logger.info(
            "Clarification round %s/%s | topic: %s | current user response: %s",
            clarification_rounds,
            max_clarification_rounds,
            clarified_topic or initial_topic,
            current_response,
        )

        # 构建当前的澄清上下文文本
        clarification_context = f"""Continuing clarification (round {clarification_rounds}/{max_clarification_rounds}):
            User's latest response: {current_response}
            Ask for remaining missing dimensions. Do NOT repeat questions or start new topics."""

        # 将澄清上下文作为系统提示词追加，指导 LLM 下一步行动
        messages.append({"role": "system", "content": clarification_context})

        # Bind both clarification tools - let LLM choose the appropriate one
        # 绑定两个澄清相关工具：移交给规划器 或 澄清后移交，让 LLM 动态选择
        tools = [handoff_to_planner, handoff_after_clarification]

        # Check if we've already reached max rounds
        # 检查是否已经达到最大澄清轮数（死循环熔断机制）
        if clarification_rounds >= max_clarification_rounds:
            # Max rounds reached - force handoff by adding system instruction
            # 达到最大轮数，记录警告日志，并准备强制移交
            logger.warning(
                f"Max clarification rounds ({max_clarification_rounds}) reached. Forcing handoff to planner. Using prepared clarified topic: {clarified_topic}"
            )
            # Add system instruction to force handoff - let LLM choose the right tool
            # 注入强指令系统提示词，强制 LLM 调用 handoff_after_clarification 工具，停止追问
            messages.append(
                {
                    "role": "system",
                    "content": f"MAX ROUNDS REACHED. You MUST call handoff_after_clarification (not handoff_to_planner) with the appropriate locale based on the user's language and research_topic='{clarified_topic}'. Do not ask any more questions.",
                }
            )

        # 调用 LLM 处理当前的澄清逻辑
        response = (
            get_llm_by_type(AGENT_LLM_MAP["coordinator"])
            .bind_tools(tools)
            .invoke(messages)
        )
        # 记录当前状态消息的 Debug 日志
        logger.debug(f"Current state messages: {state['messages']}")

        # Initialize response processing variables
        # 初始化响应处理变量，默认跳转到结束节点
        goto = "__end__"
        # 提取语言设置
        locale = state.get("locale", "en-US")
        # 确定研究主题：优先使用历史记录的首条，否则使用状态中的主题
        research_topic = (
            clarification_history[0]
            if clarification_history
            else state.get("research_topic", "")
        )
        # 如果澄清主题为空，则回退使用基础研究主题
        if not clarified_topic:
            clarified_topic = research_topic

        # --- Process LLM response ---
        # --- 处理 LLM 响应 ---
        # No tool calls - LLM is asking a clarifying question
        # 如果 LLM 没有调用工具，并且返回了文本内容（说明它在向用户提出澄清问题）
        if not response.tool_calls and response.content:
            # Check if we've reached max rounds - if so, force handoff to planner
            # 再次检查是否达到最大轮数，作为双重保险（兜底策略）
            if clarification_rounds >= max_clarification_rounds:
                # 记录警告：虽然达到最大轮数，但 LLM 未遵循指令调用工具，强制跳转到 planner
                logger.warning(
                    f"Max clarification rounds ({max_clarification_rounds}) reached. "
                    "LLM didn't call handoff tool, forcing handoff to planner."
                )
                # 强制路由到 planner
                goto = "planner"
                # Continue to final section instead of early return
                # 跳过中断，继续执行下方最终的统一处理逻辑
            else:
                # Continue clarification process
                # 未达到最大轮数，继续澄清流程
                # 澄清轮数加 1
                clarification_rounds += 1
                # Do NOT add LLM response to clarification_history - only user responses
                # 记录 LLM 的澄清回复内容（注意：历史中只保留用户的回复，不保存 LLM 的回复以防噪音）
                logger.info(
                    f"Clarification response: {clarification_rounds}/{max_clarification_rounds}: {response.content}"
                )

                # Append coordinator's question to messages
                # 复制状态消息列表，准备触发中断
                updated_messages = list(state_messages)
                if response.content:
                    # 将协调者的提问作为 HumanMessage（这里 name 为 coordinator）追加到消息中
                    updated_messages.append(
                        HumanMessage(content=response.content, name="coordinator")
                    )

                # 返回 Command，触发 __interrupt__ 中断图执行，等待人类介入 (Human-in-the-loop)
                # 保持 goto="coordinator" 使得下次唤醒时重新进入本节点
                return Command(
                    update={
                        "messages": updated_messages,
                        "locale": locale,
                        "research_topic": research_topic,
                        "resources": configurable.resources,
                        "clarification_rounds": clarification_rounds,
                        "clarification_history": clarification_history,
                        "clarified_research_topic": clarified_topic,
                        "is_clarification_complete": False,
                        "goto": goto,
                        "__interrupt__": [("coordinator", response.content)],
                    },
                    goto=goto,
                )
        else:
            # LLM called a tool (handoff) or has no content - clarification complete
            # LLM 调用了工具（决定移交），或者没有返回内容，说明澄清完成
            if response.tool_calls:
                # 记录澄清完成日志
                logger.info(
                    f"Clarification completed after {clarification_rounds} rounds. LLM called handoff tool."
                )
            else:
                # 记录警告日志：LLM 既没返回内容也没调用工具（异常状态）
                logger.warning("LLM response has no content and no tool calls.")
            # goto will be set in the final section based on tool calls
            # goto 变量将由下方的最终处理逻辑根据工具调用结果来设置

    # ============================================================
    # Final: Build and return Command
    # 最终阶段：构建并返回统一的图跳转指令 (Command)
    # ============================================================
    # 提取状态中的消息列表
    messages = list(state.get("messages", []) or [])
    # 如果 LLM 有文本返回，将其追加到消息列表中
    if response.content:
        messages.append(HumanMessage(content=response.content, name="coordinator"))

    # Process tool calls for BOTH branches (legacy and clarification)
    # 处理传统模式和澄清模式共用的工具调用逻辑
    if response.tool_calls:
        try:
            # 遍历所有的工具调用
            for tool_call in response.tool_calls:
                tool_name = tool_call.get("name", "")
                tool_args = tool_call.get("args", {})

                # 如果工具是移交类的
                if tool_name in ["handoff_to_planner", "handoff_after_clarification"]:
                    # 记录移交日志
                    logger.info("Handing off to planner")
                    # 设置路由目标为 planner
                    goto = "planner"

                    # 如果未启用澄清且提供了新的主题，则更新研究主题
                    if not enable_clarification and tool_args.get("research_topic"):
                        research_topic = tool_args["research_topic"]

                    # 记录实际使用的移交主题日志
                    if enable_clarification:
                        logger.info(
                            "Using prepared clarified topic: %s",
                            clarified_topic or research_topic,
                        )
                    else:
                        logger.info(
                            "Using research topic for handoff: %s", research_topic
                        )
                    # 匹配成功后跳出循环
                    break

        # 捕获异常，提供兜底路由 (Fail-Safe)
        except Exception as e:
            logger.error(f"Error processing tool calls: {e}")
            goto = "planner"
    else:
        # No tool calls detected
        # 未检测到工具调用
        if enable_clarification:
            # BRANCH 2: Fallback to planner to ensure research proceeds
            # 分支 2 的兜底：如果 LLM 没有调用工具，可能是模型能力不足导致的问题
            # 记录警告，强制回退到 planner，确保工作流不会卡死，研究可以继续进行
            logger.warning(
                "LLM didn't call any tools. This may indicate tool calling issues with the model. "
                "Falling back to planner to ensure research proceeds."
            )
            # 记录 Debug 日志以便排查问题
            logger.debug(f"Coordinator response content: {response.content}")
            logger.debug(f"Coordinator response object: {response}")
            goto = "planner"
        else:
            # BRANCH 1: No tool calls means end workflow gracefully (e.g., greeting handled)
            # 分支 1 的兜底：无工具调用通常意味着闲聊结束，优雅终止工作流
            logger.info("No tool calls in legacy mode - ending workflow gracefully")

    # Apply background_investigation routing if enabled (unified logic)
    # 应用背景调查的路由逻辑（统一处理）：如果原本要去 planner，且启用了背调，则劫持路由到 background_investigator
    if goto == "planner" and state.get("enable_background_investigation"):
        goto = "background_investigator"

    # Set default values for state variables (in case they're not defined in legacy mode)
    # 为传统模式下的状态变量设置默认值，保证下游节点不会读取到 undefined
    if not enable_clarification:
        clarification_rounds = 0
        clarification_history = []

    # 确定最终的研究主题值：优先使用澄清后的主题，其次使用原主题
    clarified_research_topic_value = clarified_topic or research_topic

    # clarified_research_topic: Complete clarified topic with all clarification rounds
    # 返回 Command 对象，显式包含所有需要更新的状态元数据，并执行跳转
    return Command(
        update={
            "messages": messages,
            "locale": locale,
            "research_topic": research_topic,
            "clarified_research_topic": clarified_research_topic_value,
            "resources": configurable.resources,
            "clarification_rounds": clarification_rounds,
            "clarification_history": clarification_history,
            "is_clarification_complete": goto != "coordinator", # 如果没有继续循环 coordinator，则认为澄清已完成
            "goto": goto,
        },
        goto=goto,

    )