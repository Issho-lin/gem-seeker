import copy
import logging
from typing import List
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from src.config import load_yaml_config

logger = logging.getLogger(__name__)


def get_search_config():
    """获取与搜索或 Token 限制相关的配置项。"""
    # 动态计算配置文件的绝对路径：向上回退 3 级目录 (src -> gem-seeker) 并拼接 "conf.yaml"
    config_path = str((Path(__file__).parent.parent.parent / "conf.yaml").resolve())
    # 使用自定义工具函数解析 YAML 文件
    config = load_yaml_config(config_path)
    # 从顶级配置字典中提取 "MODEL_TOKEN_LIMITS" 块，如果不存在则返回空字典作为兜底
    search_config = config.get("MODEL_TOKEN_LIMITS", {})
    # 返回提取出的配置字典
    return search_config


class ContextManager:
    """
    上下文管理与压缩类。
    负责估算一组消息的 token 用量、判断是否超限、并在超限时压缩消息列表，让请求尽量不超过模型上下文窗口
    """

    def __init__(self, token_limit: int, preserve_prefix_message_count: int = 0):
        """
        初始化上下文管理器。

        Args:
            token_limit: 最大 token 限制。
            preserve_prefix_message_count: 在上下文开头需要强制保留的消息数量。
        """
        self.token_limit = token_limit  # 保存上下文 token 上限。
        self.preserve_prefix_message_count = preserve_prefix_message_count  # 保存前缀保留条数策略参数。

    def count_tokens(self, messages: List[BaseMessage]) -> int:
        """
        统计消息列表的总 token 数（估算值）。

        Args:
            messages: 待统计的消息列表。

        Returns:
            总 token 数。
        """
        total_tokens = 0  # 初始化总 token 计数器。
        for message in messages:  # 逐条消息累加估算 token。
            total_tokens += self._count_message_tokens(message)  # 调用单条消息统计函数。
        return total_tokens  # 返回消息列表的总 token。

    def _count_message_tokens(self, message: BaseMessage) -> int:
        """
        统计单条消息的 token 数（估算值）。

        Args:
            message: 消息对象。

        Returns:
            单条消息 token 数。
        """
        # 基于字符长度做启发式估算（英文与非英文使用不同规则）。
        token_count = 0  # 初始化当前消息 token 计数。

        # 统计 content 字段对应的 token。
        if hasattr(message, "content") and message.content:  # 先确保对象有 content 且内容非空。
            # 仅处理字符串类型内容；其他类型在别处可做清洗。
            if isinstance(message.content, str):  # 内容是字符串才进入文本 token 估算。
                token_count += self._count_text_tokens(message.content)  # 累加正文 token。

        # 统计消息 type（角色/类型）字段的 token。
        if hasattr(message, "type"):  # 某些消息对象包含类型标识。
            token_count += self._count_text_tokens(message.type)  # 将 type 也记入 token 预算。

        # 按消息类型进行修正，避免低估特殊消息的体积。
        if isinstance(message, SystemMessage):  # 系统消息通常短但关键，略微上调。
            token_count = int(token_count * 1.1)  # 系数 1.1。
        elif isinstance(message, HumanMessage):  # 人类消息按基础估算。
            pass  # 不加权，保留原估算值。
        elif isinstance(message, AIMessage):  # AI 回复可能包含更复杂推理文本。
            token_count = int(token_count * 1.2)  # 系数 1.2。
        elif isinstance(message, ToolMessage):  # 工具消息常包含结构化长文本。
            token_count = int(token_count * 1.3)  # 系数 1.3，进一步上调。

        # 统计 additional_kwargs 的额外开销。
        if hasattr(message, "additional_kwargs") and message.additional_kwargs:  # 仅在该字段存在且非空时处理。
            # 将额外字段转为字符串后再做文本 token 估算。
            extra_str = str(message.additional_kwargs)  # 粗略序列化为字符串。
            token_count += self._count_text_tokens(extra_str)  # 累加额外字段 token。

            # 若包含 tool_calls，再追加固定经验值，覆盖函数调用元数据成本。
            if "tool_calls" in message.additional_kwargs:  # 检查工具调用标记。
                token_count += 50  # 为工具调用相关内容额外补偿 50 token。

        # 保证至少返回 1，避免出现 0 影响后续压缩逻辑判断。
        return max(1, token_count)  # 返回当前消息的最终估算 token。

    def _count_text_tokens(self, text: str) -> int:
        """
        统计文本 token（启发式估算）。
        英文字符：约 4 字符 ≈ 1 token。
        非英文字符（如中文）：约 1 字符 ≈ 1 token。

        Args:
            text: 需要统计的文本。

        Returns:
            估算 token 数。
        """
        if not text:  # 空文本直接返回 0。
            return 0

        english_chars = 0  # 英文/ASCII 字符计数器。
        non_english_chars = 0  # 非英文字符计数器。

        for char in text:  # 逐字符统计类型。
            # ord(char) < 128 视作 ASCII（英文、数字、常见符号）。
            if ord(char) < 128:  # 当前字符属于 ASCII。
                english_chars += 1  # 英文计数 +1。
            else:  # 当前字符属于非 ASCII。
                non_english_chars += 1  # 非英文计数 +1。

        # 英文使用 4:1 折算，非英文使用 1:1 折算。
        english_tokens = english_chars // 4  # 整除得到英文 token 估算值。
        non_english_tokens = non_english_chars  # 非英文 token 估算值。

        return english_tokens + non_english_tokens  # 返回总 token 估算值。

    def is_over_limit(self, messages: List[BaseMessage]) -> bool:
        """
        判断消息是否超过 token 限制。

        Args:
            messages: 消息列表。

        Returns:
            是否超限。
        """
        return self.count_tokens(messages) > self.token_limit  # 总 token 大于上限则返回 True。

    def compress_messages(self, state: dict) -> List[BaseMessage]:
        """
        压缩消息，使其尽量落入 token 上限内。

        Args:
            state: 包含原始 messages 的状态字典。

        Returns:
            压缩后的状态（messages 可能被替换）。
        """
        # 未配置 token_limit 时不进行上下文管理，直接返回。
        if self.token_limit is None:  # 明确关闭压缩策略。
            logger.info("No token_limit set, the context management doesn't work.")
            return state  # 原样返回。

        # 防御性校验：state 必须是 dict 且包含 messages 字段。
        if not isinstance(state, dict) or "messages" not in state:  # 输入结构不符合预期。
            logger.warning("No messages found in state")
            return state  # 无可处理消息，直接返回。

        messages = state["messages"]  # 提取消息列表引用。

        if not self.is_over_limit(messages):  # 未超限时不做压缩。
            logger.debug(f"Messages within limit ({self.count_tokens(messages)} <= {self.token_limit} tokens)")
            return state  # 保持原状态。

        # 进入压缩流程并记录压缩前后指标。
        original_token_count = self.count_tokens(messages)  # 压缩前 token。
        compressed_messages = self._compress_messages(messages)  # 执行压缩算法。
        compressed_token_count = self.count_tokens(compressed_messages)  # 压缩后 token。

        logger.warning(
            f"Message compression executed (Issue #721): {original_token_count} -> {compressed_token_count} tokens "
            f"(limit: {self.token_limit}), {len(messages)} -> {len(compressed_messages)} messages"
        )

        state["messages"] = compressed_messages  # 将压缩后的消息写回状态。
        return state  # 返回更新后的状态。

    def _compress_messages(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        """
        压缩消息列表（保前缀 + 保尾部 + 必要时截断）。

        Args:
            messages: 需要压缩的消息列表。

        Returns:
            压缩后的消息列表。
        """

        available_token = self.token_limit  # 当前可用 token 预算。
        prefix_messages = []  # 前缀保留区（优先保留关键系统/起始消息）。

        # 1) 先保留指定数量的头部消息，优先保留系统提示与关键开场信息。
        for i in range(min(self.preserve_prefix_message_count, len(messages))):  # 遍历前缀范围。
            cur_token_cnt = self._count_message_tokens(messages[i])  # 计算当前前缀消息 token。
            if available_token > 0 and available_token >= cur_token_cnt:  # 预算足够完整放入。
                prefix_messages.append(messages[i])  # 原样加入前缀结果集。
                available_token -= cur_token_cnt  # 扣减可用预算。
            elif available_token > 0:  # 预算不足完整放入，但仍有剩余可用于截断。
                # 截断当前消息内容，使其刚好适配剩余预算。
                truncated_message = self._truncate_message_content(
                    messages[i], available_token
                )
                prefix_messages.append(truncated_message)  # 加入截断后的消息。
                return prefix_messages  # 预算耗尽，提前返回。
            else:  # 没有可用预算。
                break  # 结束前缀处理循环。

        # 2) 对剩余消息从尾部反向保留，优先保留最近上下文。
        messages = messages[len(prefix_messages) :]  # 去除已处理的前缀片段。
        suffix_messages = []  # 尾部保留区。
        for i in range(len(messages) - 1, -1, -1):  # 从最后一条往前遍历。
            cur_token_cnt = self._count_message_tokens(messages[i])  # 当前候选消息 token。

            if cur_token_cnt > 0 and available_token >= cur_token_cnt:  # 可完整放入。
                suffix_messages = [messages[i]] + suffix_messages  # 头插保持原时间顺序。
                available_token -= cur_token_cnt  # 扣减预算。
            elif available_token > 0:  # 预算不足完整保留，但可以部分截断。
                # 截断消息内容，使剩余预算被最大化利用。
                truncated_message = self._truncate_message_content(
                    messages[i], available_token
                )
                suffix_messages = [truncated_message] + suffix_messages  # 头插截断消息。
                return prefix_messages + suffix_messages  # 返回前缀 + 尾部结果。
            else:  # 剩余预算为 0。
                break  # 停止遍历。

        return prefix_messages + suffix_messages  # 返回最终压缩后的消息列表。

    def _truncate_message_content(
        self, message: BaseMessage, max_tokens: int
    ) -> BaseMessage:
        """
        截断消息内容，并尽量保留原始消息的其他属性。

        Args:
            message: 需要截断的消息对象。
            max_tokens: 允许保留的最大 token（此处按字符切片近似）。

        Returns:
            截断后的新消息实例。
        """

        # 先深拷贝原消息，避免直接修改入参对象导致副作用。
        truncated_message = copy.deepcopy(message)  # 创建独立副本。

        # 仅修改 content 字段，其他元数据保持不变。
        truncated_message.content = message.content[:max_tokens]  # 基于预算长度做前缀截断。

        return truncated_message  # 返回截断后的消息对象。

    def _create_summary_message(self, messages: List[BaseMessage]) -> BaseMessage:
        """
        为消息列表创建摘要消息（预留能力）。

        Args:
            messages: 需要摘要的消息列表。

        Returns:
            摘要消息对象。
        """
        # TODO: 后续可接入 LLM 摘要压缩策略，替代简单截断。
        pass  # 当前为占位实现。


def validate_message_content(messages: List[BaseMessage], max_content_length: int = 100000) -> List[BaseMessage]:
    """
    校验并修复消息内容，确保发送到 LLM 前的消息结构可用且内容安全。

    该函数保证：
    1. 所有消息都有 content 字段。
    2. 不会出现 None 内容（统一修复为空字符串）。
    3. list/dict 等复杂内容会被转换为 JSON 字符串。
    4. 超长内容会被截断，降低 token 溢出风险。

    Args:
        messages: 待校验的消息列表。
        max_content_length: 每条消息允许的最大内容长度（默认 100000）。

    Returns:
        完成修复后的消息列表。
    """
    validated = []  # 保存校验并修复后的消息列表。
    for i, msg in enumerate(messages):  # 遍历输入消息，并拿到索引用于日志定位。
        try:  # 使用异常保护，确保单条消息出错不会中断整批处理。
            # 1) 检查消息对象是否具备 content 属性。
            if not hasattr(msg, 'content'):  # 没有 content 字段时属于异常结构。
                logger.warning(f"Message {i} ({type(msg).__name__}) has no content attribute")  # 记录告警，便于排查上游构造问题。
                msg.content = ""  # 强制补空字符串，避免下游 LLM 调用失败。

            # 2) 处理 content 为 None 的情况。
            elif msg.content is None:  # None 不能直接作为标准文本消息内容发送给模型。
                logger.warning(f"Message {i} ({type(msg).__name__}) has None content, setting to empty string")  # 记录修复动作。
                msg.content = ""  # 统一替换为空字符串，维持接口契约。

            # 3) 处理 list/dict 等复杂结构，转换为 JSON 文本。
            elif isinstance(msg.content, (list, dict)):  # 复杂对象先序列化再传给模型。
                logger.debug(f"Message {i} ({type(msg).__name__}) has complex content type {type(msg.content).__name__}, converting to JSON")  # debug 级别记录类型转换。
                msg.content = json.dumps(msg.content, ensure_ascii=False)  # 保留中文字符直出，提升可读性。

            # 4) 处理其他非字符串类型（如数字、布尔、自定义对象）。
            elif not isinstance(msg.content, str):  # 非 str 类型统一转字符串。
                logger.debug(f"Message {i} ({type(msg).__name__}) has non-string content type {type(msg.content).__name__}, converting to string")  # 记录类型兜底转换。
                msg.content = str(msg.content)  # 使用字符串化保证下游兼容。

            # 5) 二次校验长度，防止单条消息过长导致 token 爆炸。
            if isinstance(msg.content, str) and len(msg.content) > max_content_length:  # 仅对字符串执行长度限制。
                logger.warning(f"Message {i} content truncated from {len(msg.content)} to {max_content_length} chars")  # 记录截断信息。
                msg.content = msg.content[:max_content_length].rstrip() + "..."  # 截断后去尾空白并附加省略号。

            validated.append(msg)  # 当前消息校验通过（或已修复）后加入结果集。
        except Exception as e:  # 捕获本条消息处理期间的任意异常。
            logger.error(f"Error validating message {i}: {e}")  # 记录错误详情，避免静默失败。
            # 生成安全兜底内容，确保消息可继续参与后续流程。
            if isinstance(msg, ToolMessage):  # ToolMessage 优先使用结构化错误 JSON。
                msg.content = json.dumps({"error": str(e)}, ensure_ascii=False)  # 构造工具错误负载。
            else:  # 其他消息类型使用可读的纯文本错误提示。
                msg.content = f"[Error processing message: {str(e)}]"  # 写入通用错误文本。
            validated.append(msg)  # 即使失败也加入结果，保证列表长度与处理连续性。

    return validated  # 返回完整的校验修复结果。
