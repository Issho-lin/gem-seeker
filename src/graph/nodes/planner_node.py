import logging
import json

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from langchain_core.messages import AIMessage

from typing import Literal

from src.config.configuration import Configuration
from src.prompts.template import apply_prompt_template
from src.llms.llm import get_llm_by_type
from src.config.agents import AGENT_LLM_MAP
from src.graph.nodes.utils import preserve_state_meta_fields, extract_plan_content, validate_and_fix_plan
from src.graph.utils import get_message_content
from src.utils.json_utils import repair_json_output
from src.graph.types import State
from src.prompts.planner_model import Plan

logger = logging.getLogger(__name__)

# 定义 planner_node 函数，接收图状态 (state) 和运行配置 (config)
def planner_node(
    state: State, config: RunnableConfig
) -> Command[Literal["human_feedback", "reporter"]]:
    """Planner node that generate the full plan.
    核心规划大脑节点：负责组装上下文、调用 LLM 生成结构化计划，并根据计划的完整性决定下一步的路由走向。
    Args:
        state (State): 包含当前工作流的所有状态数据的字典，包括上下文、配置项、模型响应等。
        config (RunnableConfig): 包含运行时配置项的字典，如模型类型、参数等。
    Returns:
        Command[Literal["human_feedback", "reporter"]]: 指令对象，指定后续的路由目标节点（human_feedback 或 reporter）。
    """
    # 打印日志，记录当前规划器正在使用指定的语言环境（locale，默认为 zh_CN）生成计划
    logger.info("Planner generating full plan with locale: %s", state.get("locale", "zh_CN"))
    
    # 提取配置项，类似于 JS 中解构 Options Object (const config = { ...defaultConfig, ...runnableConfig })
    configurable = Configuration.from_runnable_config(config)
    
    # 安全地获取当前已进行的规划迭代次数，如果不存在或为 None 则默认为 0，用于防止 LLM 陷入无限纠错的死循环
    plan_iterations = state.get("plan_iterations") or 0

    # 意图澄清模式 (Clarification Mode): 
    # 判断是否开启了“意图澄清”功能，并且状态中已经存在澄清后的研究主题
    if state.get("enable_clarification", False) and state.get("clarified_research_topic"):
        # 浅拷贝状态对象，类似于 JS 中的 const modifiedState = { ...state }，避免直接修改原始状态导致副作用
        modified_state = state.copy()
        
        # 用单条澄清后的主题消息覆盖掉原始的、可能很冗长的对话历史，从而大幅降低上下文噪音 (Noise reduction)
        modified_state["messages"] = [
            {"role": "user", "content": state["clarified_research_topic"]} # 构造精简的用户消息
        ]
        
        # 同步更新状态中的研究主题字段为澄清后的内容
        modified_state["research_topic"] = state["clarified_research_topic"]
        
        # 使用修改后的干净状态、配置和语言环境，渲染并生成发送给 planner 模型的 prompt 消息列表
        messages = apply_prompt_template("planner", modified_state, configurable, state.get("locale", "zh_CN"))

        # 记录日志，说明当前正处于澄清模式，并打印所使用的澄清主题
        logger.info(
            f"Clarification mode: Using clarified research topic: {state['clarified_research_topic']}"
        )
    else:
        # 正常模式: 保留完整的对话历史作为上下文
        # 直接使用包含完整对话历史的原始状态来生成 prompt 消息列表
        messages = apply_prompt_template("planner", state, configurable, state.get("locale", "zh_CN"))

    # 背景调查注入：检查是否启用了背景调查功能，并且状态中已有调查结果数据
    if state.get("enable_background_investigation") and state.get("background_investigation_results"): #获取背景调查的实际结果文本
        # 像 Array.prototype.push 一样，将背景调查结果作为一个新的用户消息追加到上下文中作为先验知识
        messages += [
            {
                "role": "user", # 设定消息角色为 user
                "content": ( # 拼接背景调查结果的提示文本和实际内容
                    "background investigation results of user query:\n"
                    + state["background_investigation_results"] # 插入结果数据
                    + "\n"
                ),
            }
        ]

    # 策略模式 (Strategy Pattern)：根据配置动态选择底层模型。
    # 检查配置中是否启用了深度思考（强推理）模型 (如 o1/r1)
    if configurable.enable_deep_thinking:
        llm = get_llm_by_type("reasoning") # 如果启用，则获取注册为 "reasoning" 类型的 LLM 实例
    else:
        # 默认情况，根据映射表获取对应特定名称的普通 LLM 实例
        llm = get_llm_by_type(AGENT_LLM_MAP["planner"])

    # 防死循环守卫 (Guardrail)：检查当前规划次数是否已达到或超过允许的最大迭代次数
    if plan_iterations >= configurable.max_plan_iterations:
        # 如果超限，返回 Command 对象强制中断当前循环
        """
        update: 状态更新指令, 等价于普通节点直接 return 的那个字典;
        goto: 决定当前节点执行完毕后， 下一步跳去哪个节点;
        resume: 中断恢复指令, 当工作流因为 interrupt() 被挂起（暂停）并等待外部输入时，可以通过这个 resume 参数把用户的反馈数据“塞”回给挂起的断点处;
        graph: 跨图/跨 Agent 调度指令, 用于多智能体（Multi-agent）或嵌套图（Nested Graphs）架构。它允许你从当前的状态机“跳出”，把控制权移交给另一个完全独立的子图或 Agent。
        """
        return Command(
            update=preserve_state_meta_fields(state), # 在状态更新中保留 locale 等关键元数据不变
            goto="reporter" # 携带现有状态降级路由到 reporter 节点，防止无休止地消耗 Token
        )

    # LLM 调用与响应收集
    full_response = "" # 初始化一个空字符串，用于收集 LLM 的完整响应文本
    
    # 判断当前是否使用的是不支持复杂流式的普通基础模型
    if AGENT_LLM_MAP["planner"] == "basic" and not configurable.enable_deep_thinking:
        # 基础模型：可能支持结构化输出 (invoke 阻塞调用，一次性获取完整响应)
        response = llm.invoke(messages)
        # 检查响应对象是否支持 pydantic 的 model_dump_json 方法
        if hasattr(response, "model_dump_json"):
            # 将结构化对象序列化为格式化的 JSON 字符串，并排除空值
            full_response = response.model_dump_json(indent=4, exclude_none=True)
        else:
            # 如果不支持该方法，使用工具函数提取响应中的纯文本内容，如果提取不到则设为空字符串
            full_response = get_message_content(response) or ""
    else:
        # 推理模型或流式模型：通过流式生成 (stream) 方式调用 LLM
        response = llm.stream(messages)
        # 遍历流返回的每一个数据块（chunk）
        for chunk in response:
            full_response += chunk.content # 将每个数据块的文本内容拼接到 full_response 中
            
    # 记录当前发送给 LLM 的完整消息列表（Debug 级别）
    logger.debug(f"Current state messages: {state['messages']}")
    # 记录 LLM 最终生成的完整响应文本
    logger.info(f"Planner response: {full_response}")

    # 显式校验：在尝试解析之前，先通过简单的字符串前缀检查响应内容是否可能是合法的 JSON
    # 这是防御性编程的第一道防线 (Fail-fast)，去除首尾空白后判断是否以 '{' 或 '[' 开头，避免后续 json.loads 抛出冗长的异常
    if not full_response.strip().startswith('{') and not full_response.strip().startswith('['):
        # 记录警告日志：模型响应看起来根本不是 JSON 格式
        logger.warning("Planner response does not appear to be valid JSON")
        # 判断这是否是经过了至少一次重试后的失败
        if plan_iterations > 0:
            # 如果之前已经有过规划迭代 (不是第一次尝试)，则尽力挽救：
            return Command(
                update=preserve_state_meta_fields(state), # 保留现有的关键状态元数据
                goto="reporter" # 直接跳转到 reporter (报告生成) 节点进行总结（降级处理）
            )
        else:
            # 如果是第一次规划就彻底失败了，说明模型完全偏离了 JSON 格式要求
            return Command(
                update=preserve_state_meta_fields(state), # 依然保留关键元数据
                goto="__end__" # 只能中断工作流，直接跳转到 __end__ (结束) 节点
            )

    try:
        # 多重容错解析流水线 (Defensive Parsing Pipeline)：
        # 1. repair_json_output: 清理不可见字符并修复残缺的 JSON 语法，然后解析为 Python 字典
        curr_plan = json.loads(repair_json_output(full_response))
        # 2. extract_plan_content: 抹平类型突变 (从解析结果中提取出真正的计划内容，如处理被序列化成 dict 的 AIMessage 对象)
        curr_plan_content = extract_plan_content(curr_plan)
        # 3. 再次对提取出的内容进行修复和解析，确保拿到最终纯净的合法的 JSON 对象
        curr_plan = json.loads(repair_json_output(curr_plan_content))
    except json.JSONDecodeError: # 捕获上述解析过程中可能抛出的 JSON 解码错误
        # 极端情况兜底：记录警告日志，说明连 json_repair 都救不回来
        logger.warning("Planner response is not a valid JSON")
        # 同样检查是否是重试后依然失败
        if plan_iterations > 0:
            # 如果是重试失败，触发降级路由
            return Command(
                update=preserve_state_meta_fields(state), # 保留状态
                goto="reporter" # 跳转到 reporter 节点输出现有成果
            )
        else:
            # 第一次尝试解析就失败
            return Command(
                update=preserve_state_meta_fields(state), # 保留状态
                goto="__end__" # 终止路由，结束工作流
            )

    # 业务逻辑层面的强制修正 (Business Validation)：
    # 检查解析出的计划是否确实是一个字典对象
    if isinstance(curr_plan, dict):
        # 根据全局配置，强制校验并修复计划结构 (例如：强制剔除或添加 web_search 节点以满足配置要求)
        curr_plan = validate_and_fix_plan(curr_plan, configurable.enforce_web_search, configurable.enable_web_search)

    # 路由决策分支 A：信息充足，不需要进一步问询用户
    # 检查计划是否为字典，并且模型认为当前上下文信息已足够 (has_enough_context 为 True)
    if isinstance(curr_plan, dict) and curr_plan.get("has_enough_context"):
        # 记录日志：规划器认为上下文已充足，可以生成报告了
        logger.info("Planner response has enough context.")
        # 使用 Pydantic 的 Plan 模型进行严格的运行时类型校验和反序列化，类似于 TS 中的 Zod validation
        new_plan = Plan.model_validate(curr_plan)
        # 返回 Command 指令，驱动状态机进入下一步
        return Command(
            update={ # 定义要更新的状态增量
                "messages": [AIMessage(content=full_response, name="planner")], # 将 planner 的原始响应封装为 AIMessage 对象并追加到消息历史中
                "current_plan": new_plan, # 将通过 Pydantic 校验的强类型 Plan 对象写入状态的 current_plan 字段
                # 状态扩展：preserve_state_meta_fields 类似于 JS 的 spread operator (...state)
                # 确保 locale 等基础元数据在状态流转中重新写入，防止丢失
                **preserve_state_meta_fields(state),
            },
            goto="reporter", # 明确指定下一步路由跳转到 reporter 节点生成最终内容
        )
    
    # 路由决策分支 B：信息不足，需要向人类提问
    # 兜底返回 Command 指令
    return Command(
        update={ # 定义状态更新内容
            "messages": [AIMessage(content=full_response, name="planner")], # 同样保存 planner 的原始响应到消息列表
            "current_plan": full_response, # 将原始响应字符串直接写入 current_plan（因为此时大概率不满足完整的 Plan 结构）
            **preserve_state_meta_fields(state), # 保留状态元数据
        },
        goto="human_feedback", # 路由跳转到 human_feedback 节点，请求人类介入补充信息
    )