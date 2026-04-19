import logging

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from src.graph.types import State
from src.config.configuration import Configuration
from src.prompts.template import apply_prompt_template
from src.llms.llm import get_llm_by_type, get_llm_token_limit_by_type
from src.config.agents import AGENT_LLM_MAP
from src.utils.context_manager import ContextManager

logger = logging.getLogger(__name__)

def reporter_node(state: State, config: RunnableConfig):
    """根据当前计划与观察结果生成结构化最终报告，并写回 final_report。"""

    logger.info("Reporter write final report")

    # 从 LangGraph 运行时 config 解析出项目配置对象（包含模型、提示词等配置）。
    configurable = Configuration.from_runnable_config(config)
    # 从状态中读取当前计划（通常由上游 coordinator/planner 生成）。
    current_plan = state.get("current_plan")
    # 构造 reporter 的基础输入：包含任务描述消息和地区语言设置。
    input_ = {
        # messages 是模板渲染时使用的核心消息数组。
        "messages": [
            # 把计划标题与思考内容拼接成结构化任务说明，作为 HumanMessage 交给 reporter。
            HumanMessage(
                f"# Research Requirements\n\n## Task\n\n{current_plan.title}\n\n## Description\n\n{current_plan.thought}"
            )
        ],
        # 从状态读取 locale；若不存在，默认 en-US，保证模板渲染有稳定语言参数。
        "locale": state.get("locale", "en-US"),
    }
    # 根据 reporter 模板、输入参数、全局配置和 locale 生成初始调用消息列表。
    invoke_messages = apply_prompt_template("reporter", input_, configurable, input_.get("locale", "en-US"))
    # observations 代表了 整个 Agent 团队（如 Researcher、Coder 等）在执行多步任务计划（Plan Steps）时积累的所有中间结果、搜索资料和观察数据 。
    observations = state.get("observations", [])

    # Add a reminder about the new report format, citation style, and table usage
    # 向消息列表追加一个强约束提醒，进一步稳定报告结构、引用样式与表格输出习惯。
    """
    重要：请按照提示词中的格式来组织你的报告。请务必包含：
    1. 关键要点（Key Points）- 使用项目符号列出最重要的发现
    2. 概览（Overview）- 对主题进行简要介绍
    3. 详细分析（Detailed Analysis）- 按逻辑章节组织内容
    4. 调研说明（Survey Note，可选）- 用于更全面的报告
    5. 关键引用（Key Citations）- 在末尾列出所有参考来源

    关于引用：不要在正文中使用行内引用。请将所有引用统一放在末尾的“Key Citations”部分，格式为：`- [Source Title](URL)`。为提高可读性，每条引用之间空一行。

    优先使用 Markdown 表格来展示和对比数据。当呈现对比数据、统计信息、功能差异或选项时，请使用表格。表格应具有清晰的表头和对齐的列。示例格式：

    | Feature | Description | Pros | Cons |
    |---------|-------------|------|------|
    | Feature 1 | Description 1 | Pros 1 | Cons 1 |
    | Feature 2 | Description 2 | Pros 2 | Cons 2 |
    """
    invoke_messages.append(
        # 使用 HumanMessage 注入“格式规范补充说明”（此处 name="system" 作为语义标签）。
        HumanMessage(
            content="IMPORTANT: Structure your report according to the format in the prompt. Remember to include:\n\n1. Key Points - A bulleted list of the most important findings\n2. Overview - A brief introduction to the topic\n3. Detailed Analysis - Organized into logical sections\n4. Survey Note (optional) - For more comprehensive reports\n5. Key Citations - List all references at the end\n\nFor citations, DO NOT include inline citations in the text. Instead, place all citations in the 'Key Citations' section at the end using the format: `- [Source Title](URL)`. Include an empty line between each citation for better readability.\n\nPRIORITIZE USING MARKDOWN TABLES for data presentation and comparison. Use tables whenever presenting comparative data, statistics, features, or options. Structure tables with clear headers and aligned columns. Example table format:\n\n| Feature | Description | Pros | Cons |\n|---------|-------------|------|------|\n| Feature 1 | Description 1 | Pros 1 | Cons 1 |\n| Feature 2 | Description 2 | Pros 2 | Cons 2 |",
            # 给该条消息打上 system 名称标签，辅助后续调试与消息语义识别。
            name="system",
        )
    )

    # 初始化 observation 消息容器，后续把每条 observation 转成标准 HumanMessage。
    observation_messages = []
    # 遍历所有 observation，把原始文本包装成可供 LLM 消费的消息对象。
    for observation in observations:
        # 逐条追加 observation 消息，并在内容中保留“研究观察”的语义前缀。
        observation_messages.append(
            HumanMessage(
                content=f"Below are some observations for the research task:\n\n{observation}",
                # 标记 name="observation"，便于日志与上下文压缩阶段识别来源。
                name="observation",
            )
        )

    # Context compression
    # 根据 reporter 绑定模型类型，读取其 token 上限，作为压缩预算。
    llm_token_limit = get_llm_token_limit_by_type(AGENT_LLM_MAP["reporter"])
    # 对 observation 消息进行压缩，避免超上下文窗口导致调用失败或截断。
    compressed_state = ContextManager(llm_token_limit).compress_messages(
        {"messages": observation_messages}
    )
    # 将压缩后的 observation 消息拼接到 invoke_messages，形成最终模型输入。
    invoke_messages += compressed_state.get("messages", [])

    logger.debug(f"Current invoke messages: {invoke_messages}")

    # 获取 reporter 对应的 LLM 实例，并执行同步 invoke 生成最终报告文本。
    response = get_llm_by_type(AGENT_LLM_MAP["reporter"]).invoke(invoke_messages)
    # 读取模型返回内容主体（通常是字符串报告）。
    response_content = response.content

    logger.info(f"reporter response: {response_content}")

    # 把最终报告写回图状态中的 final_report 字段，供下游节点或最终输出使用。
    return {"final_report": response_content}
