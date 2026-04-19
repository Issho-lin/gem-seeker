import logging
import json

from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt
from langchain_core.messages import HumanMessage

from src.graph.types import State
from src.graph.nodes.utils import preserve_state_meta_fields
from src.utils.json_utils import repair_json_output
from src.graph.nodes.utils import extract_plan_content, validate_and_fix_plan
from src.config.configuration import Configuration
from src.prompts.planner_model import Plan

logger = logging.getLogger(__name__)


def human_feedback_node(
    state: State, config: RunnableConfig
) -> Command[Literal["planner", "research_team", "reporter", "__end__"]]:
    """
    人工反馈节点，用于处理用户对计划的审核和编辑请求。
    若用户确认计划无误，直接返回；
    若用户要求编辑计划，将反馈作为人类消息注入消息历史，并返回 planner 节点重新规划。
    """
    # 从状态中读取当前计划；若不存在则使用空字符串作为兜底值。
    current_plan = state.get("current_plan", "")
    # 读取“是否自动接受计划”开关；默认 False，表示需要人工确认。
    auto_accepted_plan = state.get("auto_accepted_plan", False)
    # 若未开启自动接受，则进入人工反馈分支。
    if not auto_accepted_plan:
        # 通过 interrupt 暂停图执行并向用户请求对计划的审核意见。
        feedback = interrupt("Please Review the Plan.")

        # 处理空反馈或 None，避免后续字符串处理报错。
        if not feedback:
            # 记录告警并回退到 planner 重新生成计划。
            logger.warning(f"Received empty or None feedback: {feedback}. Returning to planner for new plan.")
            return Command(
                # 保留元字段，避免会话上下文在回退时丢失。
                update=preserve_state_meta_fields(state),
                # 路由到 planner 重新规划。
                goto="planner"
            )

        # 统一反馈格式（去首尾空白并转大写），便于后续做前缀匹配。
        feedback_normalized = str(feedback).strip().upper()

        # 用户要求编辑计划：把反馈作为 HumanMessage 注入消息历史，并回到 planner。
        if feedback_normalized.startswith("[EDIT_PLAN]"):
            logger.info(f"Plan edit requested by user: {feedback}")
            return Command(
                update={
                    # 记录人类反馈消息，供 planner 在下一轮规划时参考。
                    "messages": [
                        HumanMessage(content=feedback, name="feedback"),
                    ],
                    # 保留元字段，维持工作流关键上下文。
                    **preserve_state_meta_fields(state),
                },
                # 返回 planner 节点生成新计划。
                goto="planner",
            )
        # 用户明确接受计划：记录日志后继续进入计划解析与执行准备流程。
        elif feedback_normalized.startswith("[ACCEPTED]"):
            logger.info("Plan is accepted by user.")
        # 反馈格式不受支持：给出告警并回到 planner，强制用户使用规范指令。
        else:
            logger.warning(f"Unsupported feedback format: {feedback}. Please use '[ACCEPTED]' to accept or '[EDIT_PLAN]' to edit.")
            return Command(
                # 仅保留元字段，不写入无效反馈内容。
                update=preserve_state_meta_fields(state),
                # 回到 planner 重新交互。
                goto="planner"
            )

    # 到达这里表示计划已被接受（自动或人工）；准备继续下游执行链路。
    # 读取计划迭代计数；若不存在或为假值，则从 0 开始。
    plan_iterations = state["plan_iterations"] if state.get("plan_iterations", 0) else 0
    # 默认下一跳为 research_team，由其负责后续调度与执行。
    goto = "research_team"
    try:
        # 备份原始计划，用于异常分支中的类型判断与告警上下文。
        original_plan = current_plan
        
        # 尝试修复计划字符串中的 JSON 格式问题（如不完整引号、转义异常等）。
        current_plan = repair_json_output(current_plan)
        # 将修复后的计划文本反序列化为字典结构。
        current_plan = json.loads(current_plan)
        # 从不同计划载体（dict/消息对象结构）中抽取统一的计划内容文本。
        current_plan_content = extract_plan_content(current_plan)
        
        # 计划迭代计数 +1，表示本轮已进入一次“可执行前校验”流程。
        plan_iterations += 1
        # 对抽取后的计划内容再次修复并解析，得到最终可校验的计划对象。
        new_plan = json.loads(repair_json_output(current_plan_content))
        # 从运行时配置提取开关参数（是否启用/强制 Web Search）。
        configurable = Configuration.from_runnable_config(config)
        # 按配置约束校验并修正计划，确保满足 Web Search 的策略要求。
        new_plan = validate_and_fix_plan(new_plan, configurable.enforce_web_search, configurable.enable_web_search)
    # 捕获常见解析失败场景：JSON 格式错误或属性访问异常。
    except (json.JSONDecodeError, AttributeError) as e:
        # 记录失败原因与当前计划数据类型，便于定位坏数据来源。
        logger.warning(f"Failed to parse plan: {str(e)}. Plan data type: {type(current_plan).__name__}")
        # 若计划看起来像消息对象结构，则额外记录提示日志。
        if isinstance(current_plan, dict) and "content" in original_plan:
            logger.warning(f"Plan appears to be an AIMessage object with content field")
        # 若已进行过多轮尝试，则进入 reporter 做收尾，而不是无限回环。
        if plan_iterations > 1:  # the plan_iterations is increased before this check
            return Command(
                # 保留元字段，交由 reporter 基于当前上下文输出结果。
                update=preserve_state_meta_fields(state),
                # 路由到 reporter 作为失败兜底出口。
                goto="reporter"
            )
        # 首轮即失败时直接结束流程，避免无意义继续执行。
        else:
            return Command(
                # 保留元字段后结束，确保终态信息完整。
                update=preserve_state_meta_fields(state),
                # 终止当前图执行。
                goto="__end__"
            )

    # 构建状态更新字典：写回校验后的计划与迭代计数，并保留元字段。
    update_dict = {
        # 将 new_plan 校验为 Plan 模型，保证结构与字段合法。
        "current_plan": Plan.model_validate(new_plan),
        # 持久化最新计划迭代次数。
        "plan_iterations": plan_iterations,
        # 合并保留字段，避免上下文信息丢失。
        **preserve_state_meta_fields(state),
    }
    
    # 仅当新计划显式提供 locale 时才覆盖；否则沿用既有 locale。
    if new_plan.get("locale"):
        # 写入新 locale，支持下游节点按语言区域输出。
        update_dict["locale"] = new_plan["locale"]
    
    # 返回命令：携带更新后的状态并跳转到 research_team 继续执行计划。
    return Command(
        update=update_dict,
        goto=goto,
    )
