from typing import Any
from .constants import ASSISTANT_SPEAKER_NAMES

def reconstruct_clarification_history(
    messages: list[Any],
    fallback_history: list[str] | None = None,
    base_topic: str = "",
) -> list[str]:
    """
    从用户发送的历史消息中重建“澄清对话(Clarification)”的历史记录，并提供降级策略。

    Args:
        messages: 按时间顺序排列的对话消息列表。
        fallback_history: 可选的后备历史记录，如果在消息列表中找不到用户消息时使用。
        base_topic: 可选的基础主题，如果在消息列表中找不到用户消息时使用。

    Returns:
        一个清理过的澄清历史列表，包含去重后的连续用户消息内容。
    """
    # 初始化一个空列表 sequence，用来存放提取出来的用户消息内容
    sequence: list[str] = []
    
    # 遍历传入的消息列表。
    for message in messages or []:
        # 如果这条消息不是用户(user)发送的（比如是 AI 或者系统工具发送的），直接跳过
        if not is_user_message(message):
            continue
            
        # 提取这条消息的纯文本内容
        content = get_message_content(message)
        
        # 如果提取出来的内容为空（比如用户发了一张图但没带文字），直接跳过
        if not content:
            continue
            
        # 去重逻辑：如果 sequence 列表里已经有内容了，并且最后一条内容和当前提取的内容完全一样，就跳过
        # （这是为了防止用户连续发送了两条完全相同的重复消息，导致历史记录冗余）
        if sequence and sequence[-1] == content:
            continue
            
        # 把这条有效且不重复的用户消息追加到 sequence 列表中
        sequence.append(content)

    # 遍历完所有消息后，如果成功提取到了用户消息序列，直接返回
    if sequence:
        return sequence

    # ---------- 降级策略 (Fallback Strategies) ----------
    
    # 第一层降级：如果上面的提取结果为空（说明整个对话历史里没有任何有效的用户发言），
    # 则尝试使用调用方传进来的 fallback_history（备用历史记录）。
    # 这里通过列表推导式过滤掉 fallback_history 中可能存在的空字符串 (falsy values)
    fallback = [item for item in (fallback_history or []) if item]
    # 如果过滤后的备用历史记录有内容，就返回它
    if fallback:
        return fallback

    # 第二层降级（兜底）：如果连备用历史记录都没有，
    # 尝试使用 base_topic（基础主题）。先去掉首尾的空格。
    base_topic = (base_topic or "").strip()
    # 如果 base_topic 去掉空格后还有内容，把它包在一个列表里返回；否则返回空列表 []
    return [base_topic] if base_topic else []


def is_user_message(message: Any) -> bool:
    """
    判断传入的消息是否是由终端用户（User/Human）发送的。
    """
    # 场景 1：如果传入的 message 是一个原生字典 (Dict)，通常来自前端 API 请求或者原始的 JSON 数据
    if isinstance(message, dict):
        # 安全地获取 'role' 字段，如果不存在则默认为空字符串，并转换为小写
        role = (message.get("role") or "").lower()
        # 如果角色明确是 "user" 或 "human"（人类），返回 True
        if role in {"user", "human"}:
            return True
        # 如果角色明确是 "assistant"（AI）或 "system"（系统提示词），返回 False
        if role in {"assistant", "system"}:
            return False
        # 尝试获取 'name' 字段，用于处理一些没有标准 role 但有发言者名字的场景
        name = (message.get("name") or "").lower()
        # 如果名字存在，且在预定义的 AI 发言者名单（ASSISTANT_SPEAKER_NAMES）中，说明是 AI 发的，返回 False
        if name and name in ASSISTANT_SPEAKER_NAMES:
            return False
        # 如果既没有角色，名字也不属于 AI，那么作为降级策略，默认它是用户发的消息，返回 True
        return role == "" and name not in ASSISTANT_SPEAKER_NAMES

    # 场景 2：如果传入的 message 是一个 LangChain 的消息对象（Class Instance），比如 HumanMessage, AIMessage
    # 尝试获取对象的 'type' 属性（LangChain 的基础消息属性）
    message_type = (getattr(message, "type", "") or "").lower()
    # 尝试获取对象的 'name' 属性
    name = (getattr(message, "name", "") or "").lower()
    # 如果类型是 "human"
    if message_type == "human":
        # 并且名字不属于预定义的 AI 发言者，则确认是用户消息，返回 True
        return not (name and name in ASSISTANT_SPEAKER_NAMES)

    # 场景 3：处理某些非标准的自定义消息对象，尝试直接获取它的 'role' 属性
    role_attr = getattr(message, "role", None)
    # 如果存在 'role' 属性且值为 "user" 或 "human"，返回 True
    if isinstance(role_attr, str) and role_attr.lower() in {"user", "human"}:
        return True

    # 场景 4：处理更复杂的 LangChain 消息对象，有些对象把真实角色藏在额外的 kwargs 字典里
    # 尝试获取对象的 'additional_kwargs' 字典，再从中提取 'role'
    additional_role = getattr(message, "additional_kwargs", {}).get("role")
    # 如果提取出的额外角色是 "user" 或 "human"，返回 True
    if isinstance(additional_role, str) and additional_role.lower() in {
        "user",
        "human",
    }:
        return True

    # 如果以上所有判断都不满足，默认这条消息不是用户发送的，返回 False
    return False


def get_message_content(message: Any) -> str:
    """
    从原生字典(dict)或 LangChain 消息对象中提取纯文本内容。
    """
    # 场景 1：如果传入的是原生字典 (例如前端发来的 {"role": "user", "content": "你好"})
    if isinstance(message, dict):
        # 尝试获取 'content' 键对应的值，如果键不存在则返回空字符串
        return message.get("content", "")
    
    # 场景 2：如果传入的是 Python 对象 (例如 LangChain 的 HumanMessage 实例)
    # 使用 getattr 安全地获取对象的 'content' 属性，如果属性不存在则返回空字符串
    return getattr(message, "content", "")


def build_clarified_topic_from_history(
    clarification_history: list[str],
) -> tuple[str, list[str]]:
    """
    将零散的多轮对话历史，聚合成一个高密度的、目标明确的“最终任务主题”。

    Args:
        clarification_history: 代表澄清历史记录的字符串列表。

    Returns:
        包含最终澄清字符串和过滤后的有效序列的元组。
    """
    # 过滤掉空字符串或None项
    sequence = [item for item in clarification_history if item]
    if not sequence:
        return "", []
        
    # 如果只有一项有效内容，直接返回
    if len(sequence) == 1:
        return sequence[0], sequence
        
    # 分离第一项作为主干，其余项作为补充细节
    head, *tail = sequence
    # Format: "head - tail1, tail格式化为："主干 - 补充1, 补充2, ...")  
    clarified_string = f"{head} - {', '.join(tail)}"
    
    return clarified_string, sequence