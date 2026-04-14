import dataclasses
import os

from langchain.agents import AgentState
from datetime import datetime
from jinja2 import Environment, FileSystemLoader, select_autoescape, TemplateNotFound
from src.config.configuration import Configuration

env = Environment(
    loader=FileSystemLoader(os.path.dirname(__file__)),
    autoescape=select_autoescape(),
    trim_blocks=True,
    lstrip_blocks=True,
)

def apply_prompt_template(
    prompt_name: str, state: AgentState, configurable: Configuration = None, locale: str = "zh-CN"
) -> list:
    """
    将模板变量应用到 Prompt 模板中，并返回格式化后的消息列表（含 System Prompt 和历史对话）。

    Args:
        prompt_name: 要使用的 Prompt 模板的名称（不含扩展名）
        state: 当前的智能体状态（AgentState），包含要注入到模板中的变量（如历史 messages 等）
        configurable: 配置对象（Configuration），包含额外的控制开关或参数
        locale: 模板选择的语言环境（例如 en-US, zh-CN），用于支持多语言 Prompt

    Returns:
        list: 包含系统提示词（作为第一条消息）和原有历史消息的列表
    """
    # 将 state 转换为字典，并注入当前时间 CURRENT_TIME（对 LLM 感知时间非常重要）
    # 这里使用了字典解包语法 **state，类似于 JS 中的展开运算符 ...state
    state_vars = {
        "CURRENT_TIME": datetime.now().strftime("%a %b %d %Y %H:%M:%S %z"),
        **state,
    }

    # 如果传入了配置对象，将其转换为字典并合并到 state_vars 中
    # 这使得在 Jinja 模板中可以直接通过 {{ max_search_results }} 等变量名访问配置
    if configurable:
        # dataclasses.asdict(configurable) 将配置对象 configurable 转换为字典格式
        state_vars.update(dataclasses.asdict(configurable))

    try:
        # 防御性编程：规范化 locale 格式（将连字符替换为下划线，例如 zh-CN 转换为 zh_CN）
        # 如果 locale 为空或全为空格，则安全回退到默认的 zh_CN
        normalized_locale = locale.replace("-", "_") if locale and locale.strip() else "zh_CN"
        
        # 尝试优先加载特定语言环境的模板文件（如 planner.zh_CN.md）
        try:
            template = env.get_template(f"{prompt_name}.{normalized_locale}.md")
        except TemplateNotFound:
            # 优雅降级（Fallback）：如果找不到对应语言的模板，则退回到默认（通常是英文）模板
            template = env.get_template(f"{prompt_name}.md")
        
        # 使用收集到的所有变量（state 和 config）渲染 Jinja 模板，生成最终的 System Prompt 文本
        system_prompt = template.render(**state_vars)
        
        # 将渲染好的 System Prompt 组装成标准的消息格式（role: system），
        # 并将其放置在消息列表的最前面，随后附加原有的历史消息 state["messages"]
        return [{"role": "system", "content": system_prompt}] + state["messages"]
    except Exception as e:
        # 捕获并抛出更具描述性的异常，便于上层捕获或记录日志
        raise ValueError(f"Error applying template {prompt_name} for locale {locale}: {e}")