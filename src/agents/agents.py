
import logging
from typing import List, Optional

from langgraph.prebuilt import create_react_agent

from src.agents.tool_interceptor import wrap_tools_with_interceptor
from src.config.agents import AGENT_LLM_MAP
from src.llms.llm import get_llm_by_type
from src.prompts.template import apply_prompt_template

logger = logging.getLogger(__name__)


# Create agents using configured LLM types
def create_agent(
    agent_name: str,
    agent_type: str,
    tools: list,
    prompt_template: str,
    pre_model_hook: callable = None,
    interrupt_before_tools: Optional[List[str]] = None,
    locale: str = "en-US",
):
    """统一创建 Agent 的工厂函数，确保不同角色使用一致的装配流程。

    Args:
        agent_name: Agent 名称（用于日志与图节点标识）
        agent_type: Agent 角色类型（如 researcher、coder）
        tools: Agent 可调用的工具列表
        prompt_template: 要使用的提示词模板名
        pre_model_hook: 模型调用前的可选预处理钩子
        interrupt_before_tools: 需要在执行前触发人工确认的工具名列表
        locale: 提示词语言区域（如 en-US、zh-CN）

    Returns:
        已完成配置的 ReAct Agent 图实例
    """
    # 记录创建参数摘要，便于排查工具数量、模板和角色是否符合预期
    logger.debug(
        f"Creating agent '{agent_name}' of type '{agent_type}' "
        f"with {len(tools)} tools and template '{prompt_template}'"
    )
    
    # 默认直接使用原工具列表；若配置了中断工具名单，再进入包装流程
    processed_tools = tools
    # 仅在存在中断配置时，给工具注入“执行前审批”拦截能力
    if interrupt_before_tools:
        logger.info(
            f"Creating agent '{agent_name}' with tool-specific interrupts: {interrupt_before_tools}"
        )
        # 记录准备包装的工具数量
        logger.debug(f"Wrapping {len(tools)} tools for agent '{agent_name}'")
        # 批量包装工具：命中的工具在执行前会触发 interrupt 进行人工确认
        processed_tools = wrap_tools_with_interceptor(tools, interrupt_before_tools)
        # 记录包装完成
        logger.debug(f"Agent '{agent_name}' tool wrapping completed")
    else:
        # 未开启工具中断时保留原行为
        logger.debug(f"Agent '{agent_name}' has no interrupt-before-tools configured")

    # 防御性检查：若角色类型未配置映射，回退到 basic 模型类型
    if agent_type not in AGENT_LLM_MAP:
        logger.warning(
            f"Agent type '{agent_type}' not found in AGENT_LLM_MAP. "
            f"Falling back to default LLM type 'basic' for agent '{agent_name}'. "
            "This may indicate a configuration issue."
        )
    # 根据角色类型获取对应 LLM 类型（不存在时使用 basic）
    llm_type = AGENT_LLM_MAP.get(agent_type, "basic")
    # 记录最终选用的 LLM 类型
    logger.debug(f"Agent '{agent_name}' using LLM type: {llm_type}")
    
    # 进入 ReAct Agent 实例化阶段
    logger.debug(f"Creating ReAct agent '{agent_name}' with locale: {locale}")
    # 通过闭包捕获 locale，避免依赖 agent state.get("locale")
    # （agent state 中并不保证存在 locale 字段）
    agent = create_react_agent(
        # Agent 节点名称
        name=agent_name,
        # 按角色映射选择的模型实例（内部带缓存）
        model=get_llm_by_type(llm_type),
        # 注入处理后的工具列表（可能已带拦截器）
        tools=processed_tools,
        # 每轮调用按模板生成提示词，并使用捕获的 locale 选择语言版本
        prompt=lambda state, captured_locale=locale: apply_prompt_template(
            prompt_template, state, locale=captured_locale
        ),
        # 模型前置钩子：可做消息压缩、上下文裁剪等
        pre_model_hook=pre_model_hook,
    )
    # 记录创建成功
    logger.info(f"Agent '{agent_name}' created successfully")
    
    # 返回可执行的 Agent 图对象
    return agent
