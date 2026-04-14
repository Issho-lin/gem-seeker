from typing import Annotated
from langchain_core.tools import tool

@tool
def handoff_to_planner(
    research_topic: Annotated[str, "The topic of the research task to be handed off."],
    locale: Annotated[str, "The user's detected language locale (e.g., en-US, zh-CN)."],
):
    """Handoff to planner agent to do plan."""
    # 当用户提出了一个明确的、需要进行深入研究和搜索的任务（例如：“帮我写一份关于 2024 年固态电池行业发展趋势的报告”），引导节点会调用这个工具。
    # 当 LLM 决定调用这个工具时，外层的图（Graph）路由逻辑会捕捉到这个工具调用（Tool Call），然后立即将程序的执行流跳转到 planner_node （计划节点），开始为用户生成详尽的研究大纲。
    return

@tool
def handoff_after_clarification(
    locale: Annotated[str, "The user's detected language locale (e.g., en-US, zh-CN)."],
    research_topic: Annotated[
        str, "The clarified research topic based on all clarification rounds."
    ],
):
    """Handoff to planner after clarification rounds are complete. Pass all clarification history to planner for analysis."""
    # 当用户的需求原本很模糊，经过几轮 AI 的反问和用户的澄清后，需求终于明确了，此时 AI 会调用这个工具。
    # 它不仅发出移交信号，还会把多轮对话中提炼出的 research_topic （明确后的研究主题）传递出来。这样，接手的 planner_node 就不需要再去重新阅读几十条冗长的聊天记录，而是直接拿着提炼好的清晰主题去开展工作。
    return

@tool
def direct_response(
    message: Annotated[str, "The response message to send directly to user."],
    locale: Annotated[str, "The user's detected language locale (e.g., en-US, zh-CN)."],
):
    """Respond directly to user for greetings, small talk, or polite rejections. Do NOT use this for research questions - use handoff_to_planner instead."""
    # 当用户输入的内容 不需要 进行复杂的网络搜索和报告撰写时（例如用户只是发了句“你好”、“谢谢”，或者提了一个完全超出系统能力范围的闲聊问题），引导节点会调用这个工具。
    # Agent 会直接将参数 message 中的内容返回给用户，避免了浪费计算资源去调用 Planner、Researcher 和 Reporter 节点。
    return