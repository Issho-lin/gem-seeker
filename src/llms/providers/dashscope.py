from typing import Any, Dict, Iterator, List, Mapping, Optional, Type, Union, cast

import openai
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.messages import (
    AIMessageChunk,
    BaseMessage,
    BaseMessageChunk,
    ChatMessageChunk,
    FunctionMessageChunk,
    HumanMessageChunk,
    SystemMessageChunk,
    ToolMessageChunk,
)
from langchain_core.messages.ai import UsageMetadata
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import (
    _create_usage_metadata,
    _handle_openai_bad_request,
    warnings,
)


def _convert_delta_to_message_chunk(
    delta_dict: Mapping[str, Any], default_class: Type[BaseMessageChunk]
) -> BaseMessageChunk:
    """将流式响应的 delta 字典转换为 LangChain 的消息块对象 (Message Chunk)。

    该函数类似于一个工厂方法 (Factory Method)，根据输入 delta 数据中的 role 
    或指定的 default_class 动态实例化对应的 BaseMessageChunk 子类。

    Args:
        delta_dict: 包含 OpenAI 兼容格式流式增量信息的字典
        default_class: 当未指定 role 时使用的默认消息块类

    Returns:
        BaseMessageChunk: 根据 role 和内容实例化出的合适的消息块对象

    Raises:
        KeyError: 如果 delta 字典中缺少必须的键值
    """
    # 提取基础字段：使用 .get() 防御性获取属性，避免 KeyError
    message_id = delta_dict.get("id")
    role = cast(str, delta_dict.get("role", ""))
    content = cast(str, delta_dict.get("content") or "")
    additional_kwargs: Dict[str, Any] = {}

    # 处理 Function Call (函数调用) 的增量数据
    # 使用海象运算符 (walrus operator) 简化非空检查
    if function_call_data := delta_dict.get("function_call"):
        function_call = dict(function_call_data)
        # 兼容处理 name 字段可能为 None 的边缘情况，避免后续拼接报错
        if "name" in function_call and function_call["name"] is None:
            function_call["name"] = ""
        additional_kwargs["function_call"] = function_call

    # 处理 Tool Calls (工具调用) 的增量数据，这在现代 LLM 的 Function Calling 中更常用
    tool_call_chunks = []
    if raw_tool_calls := delta_dict.get("tool_calls"):
        additional_kwargs["tool_calls"] = raw_tool_calls
        try:
            # 遍历并构造标准的 tool_call_chunk 对象
            tool_call_chunks = [
                tool_call_chunk(
                    # 级联使用 .get() 进行深层安全访问，类似 JS 中的可选链 (?.)
                    name=rtc.get("function", {}).get("name"),
                    args=rtc.get("function", {}).get("arguments"),
                    id=rtc.get("id"),
                    index=rtc.get("index", 0),
                )
                for rtc in raw_tool_calls
                if rtc.get("function")  # 过滤掉不包含 function 字段的异常工具调用数据
            ]
        except (KeyError, TypeError):
            # 捕获异常并静默处理 (Log the error but continue processing)
            # 保证流式输出过程不会因为个别脏数据而中断整个工作流
            pass

    # 根据 role 或传入的 default_class 返回对应的 LangChain 消息块类型
    if role == "user" or default_class == HumanMessageChunk:
        return HumanMessageChunk(content=content, id=message_id)
    elif role == "assistant" or default_class == AIMessageChunk:
        # 提取推理模型 (如 DeepSeek-R1 / QwQ 等) 特有的 reasoning_content (思维链内容)
        if reasoning_content := delta_dict.get("reasoning_content"):
            additional_kwargs["reasoning_content"] = reasoning_content
        return AIMessageChunk(
            content=content,
            additional_kwargs=additional_kwargs,
            id=message_id,
            tool_call_chunks=tool_call_chunks,  # type: ignore[arg-type]
        )
    elif role in ("system", "developer") or default_class == SystemMessageChunk:
        # OpenAI 最新 API 中引入了 developer 角色，在此做兼容映射
        if role == "developer":
            additional_kwargs = {"__openai_role__": "developer"}
        return SystemMessageChunk(
            content=content, id=message_id, additional_kwargs=additional_kwargs
        )
    elif role == "function" or default_class == FunctionMessageChunk:
        function_name = delta_dict.get("name", "")
        return FunctionMessageChunk(content=content, name=function_name, id=message_id)
    elif role == "tool" or default_class == ToolMessageChunk:
        tool_call_id = delta_dict.get("tool_call_id", "")
        return ToolMessageChunk(
            content=content, tool_call_id=tool_call_id, id=message_id
        )
    elif role or default_class == ChatMessageChunk:
        # Fallback 1: 降级为通用的聊天消息块
        return ChatMessageChunk(content=content, role=role, id=message_id)
    else:
        # Fallback 2: 使用默认类强制实例化
        return default_class(content=content, id=message_id)  # type: ignore


def _convert_chunk_to_generation_chunk(
    chunk: Dict[str, Any],
    default_chunk_class: Type[BaseMessageChunk],
    base_generation_info: Optional[Dict[str, Any]],
) -> Optional[ChatGenerationChunk]:
    """将来自 LLM API 的流式原始分块 (Chunk) 转换为 LangChain 标准的生成分块 (ChatGenerationChunk)。

    这个函数主要处理流式传输中各个生命周期的事件，例如元数据更新、Token 统计、
    增量内容提取，并将它们包装成统一的 LangChain 响应格式。

    Args:
        chunk: OpenAI 兼容格式的流式响应原始分块数据
        default_chunk_class: 默认的 LangChain 消息分块类型
        base_generation_info: 需要附加的底层生成配置信息

    Returns:
        Optional[ChatGenerationChunk]: 解析后生成的标准分块；如果该分块应被忽略则返回 None
    """
    # 忽略来自 beta.chat.completions.stream 的特定类型事件 (content.delta)
    # 这些事件不包含结构化信息，属于内部协议层面的冗余数据
    if chunk.get("type") == "content.delta":
        return None

    # 提取当前分块的 Token 消耗统计数据
    token_usage = chunk.get("usage")
    
    # 防御性地提取 choices 数组，兼容标准的流式响应和 beta 版流式响应结构
    # 相当于 JS 中的 chunk.choices || chunk.chunk?.choices || []
    choices = (
        chunk.get("choices", [])
        # 处理来自 beta.chat.completions.stream 格式的分块
        or chunk.get("chunk", {}).get("choices", [])
    )

    # 如果存在使用量统计，则实例化 LangChain 的 UsageMetadata 对象
    usage_metadata: Optional[UsageMetadata] = (
        _create_usage_metadata(token_usage) if token_usage else None
    )

    # 处理 choices 为空的边缘情况 (例如流式响应的开头和结尾可能只包含 usage 或元数据)
    if not choices:
        generation_chunk = ChatGenerationChunk(
            message=default_chunk_class(content="", usage_metadata=usage_metadata)
        )
        return generation_chunk

    # 提取第一个候选回答 (通常流式响应只包含一个 choice)
    choice = choices[0]
    
    # 如果不存在 delta 增量数据，直接跳过 (例如只有 finish_reason 的结束包)
    if choice.get("delta") is None:
        return None

    # 调用前置函数，将原始字典形式的 delta 转换为类型化的 LangChain MessageChunk 对象
    message_chunk = _convert_delta_to_message_chunk(
        choice["delta"], default_chunk_class
    )
    
    # 浅拷贝一份基础生成信息字典，类似于 JS 的 { ...base_generation_info }
    generation_info = dict(base_generation_info) if base_generation_info else {}

    # 如果存在结束原因 (finish_reason)，则将其与模型信息一起附加到生成信息中
    # 通常出现在流式响应的最后一个 Chunk
    if finish_reason := choice.get("finish_reason"):
        generation_info["finish_reason"] = finish_reason
        # 顺带记录当前生效的模型名称
        if model_name := chunk.get("model"):
            generation_info["model_name"] = model_name
        # 顺带记录系统指纹 (System Fingerprint)，用于追踪后端模型配置的变更
        if system_fingerprint := chunk.get("system_fingerprint"):
            generation_info["system_fingerprint"] = system_fingerprint

    # 如果 API 返回了对数概率 (logprobs)，则将其保留在生成信息中，常用于置信度评估
    if logprobs := choice.get("logprobs"):
        generation_info["logprobs"] = logprobs

    # 如果该消息块属于 AI 回复 (AIMessageChunk) 且包含 Token 统计数据，则直接挂载
    # LangChain 要求 Token 统计数据需要附加在 AIMessageChunk 实例上
    if usage_metadata and isinstance(message_chunk, AIMessageChunk):
        message_chunk.usage_metadata = usage_metadata

    # 将构建好的消息块和生成信息封装进最终的 ChatGenerationChunk 返回
    generation_chunk = ChatGenerationChunk(
        message=message_chunk, generation_info=generation_info or None
    )
    return generation_chunk


class ChatDashscope(ChatOpenAI):
    """具备推理能力的扩展版 ChatOpenAI 模型。

    该类继承了基础的 ChatOpenAI 模型，以支持在响应中包含 `reasoning_content`（推理内容/思维链）的
    OpenAI 兼容推理模型。它负责在流式（streaming）和非流式（non-streaming）请求过程中，
    提取并保存这些推理内容。
    """

    def _create_chat_result(
        self,
        response: Union[Dict[str, Any], openai.BaseModel],
        generation_info: Optional[Dict[str, Any]] = None,
    ) -> ChatResult:
        """从 OpenAI API 的响应中创建聊天结果（ChatResult）。

        Args:
            response: 来自 OpenAI API 的响应对象或字典
            generation_info: 附加的生成信息

        Returns:
            ChatResult: 格式化后的聊天结果，如果包含推理内容也会被一并提取
        """
        # 首先调用父类（ChatOpenAI）的默认实现，生成基础的 ChatResult 对象
        chat_result = super()._create_chat_result(response, generation_info)

        # 防御性编程：只处理 BaseModel 类型的响应对象，忽略原始的字典响应
        if not isinstance(response, openai.BaseModel):
            return chat_result

        # 尝试提取推理内容（reasoning_content）
        try:
            # 连续的安全属性检查，防止出现 AttributeError
            # 类似于 JS/TS 中的可选链操作符：response.choices?.[0]?.message?.reasoning_content
            if (
                hasattr(response, "choices")
                and response.choices
                and hasattr(response.choices[0], "message")
                and hasattr(response.choices[0].message, "reasoning_content")
            ):
                # 提取出模型生成的思维链/推理过程
                reasoning_content = response.choices[0].message.reasoning_content
                # 如果存在推理内容且生成的回复列表不为空
                if reasoning_content and chat_result.generations:
                    # 将推理内容注入到第一条回复消息的额外参数字典（additional_kwargs）中
                    chat_result.generations[0].message.additional_kwargs["reasoning_content"] = reasoning_content
        except (IndexError, AttributeError):
            # 降级策略：如果提取过程中发生索引越界或属性不存在错误，则静默失败，继续返回不带推理内容的原始结果
            pass

        # 返回最终的结果对象
        return chat_result

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """创建一个用于聊天补全的流式生成器（Streaming Generator）。

        Args:
            messages: 发送给模型的历史消息列表
            stop: 可选的停止词序列
            run_manager: 可选的 LLM 运行回调管理器（用于触发外部事件）
            **kwargs: 其他用于 API 调用的关键字参数

        Yields:
            ChatGenerationChunk: 流式响应中产出的独立数据块

        Raises:
            openai.BadRequestError: 如果 API 请求无效时抛出
        """
        # 强制将请求设置为流式模式
        kwargs["stream"] = True
        # 构建发送给 API 的请求体（Payload）
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        # 初始化默认的数据块类型为 AI 消息块
        default_chunk_class: Type[BaseMessageChunk] = AIMessageChunk
        # 初始化基础生成信息字典
        base_generation_info: Dict[str, Any] = {}

        # 处理启用了结构化输出（response_format）的 Beta 版 API 请求
        if "response_format" in payload:
            # 如果启用了响应头包含功能，发出警告（Beta 接口暂不支持同时返回响应头）
            if self.include_response_headers:
                warnings.warn(
                    "Cannot currently include response headers when response_format is "
                    "specified."
                )
            # Beta 的 stream 接口不支持在 payload 中直接传递 stream 参数，因此需要移除
            payload.pop("stream")
            # 调用 Beta 版聊天补全流式接口
            response_stream = self.root_client.beta.chat.completions.stream(**payload)
            # 设置上下文管理器为该流对象
            context_manager = response_stream
        else:
            # 处理常规的流式请求，并支持可选的响应头获取
            if self.include_response_headers:
                # 使用 with_raw_response 获取包含 HTTP 响应头在内的原始响应
                raw_response = self.client.with_raw_response.create(**payload)
                # 解析出实际的数据响应体
                response = raw_response.parse()
                # 提取 HTTP 响应头并存入生成信息中
                base_generation_info = {"headers": dict(raw_response.headers)}
            else:
                # 常规模式下直接调用 create 发起请求
                response = self.client.create(**payload)
            # 设置上下文管理器
            context_manager = response

        try:
            # 使用上下文管理器确保资源能够正确释放
            with context_manager as response:
                # 标记当前是否为流中的第一个数据块
                is_first_chunk = True
                # 迭代读取流中的每一个数据块
                for chunk in response:
                    # 如果数据块不是字典类型（通常是 Pydantic 模型对象），则将其转换为字典
                    if not isinstance(chunk, dict):
                        chunk = chunk.model_dump()

                    # 将原始的 API 数据块转换为 LangChain 标准的生成块（GenerationChunk）
                    # 如果是第一个块，附加基础的生成信息（如 headers）
                    generation_chunk = _convert_chunk_to_generation_chunk(
                        chunk,
                        default_chunk_class,
                        base_generation_info if is_first_chunk else {},
                    )

                    # 如果转换失败（例如心跳包等空数据），直接跳过
                    if generation_chunk is None:
                        continue

                    # 根据当前产出的块类型，更新后续数据块的默认类型（以保持一致性）
                    default_chunk_class = generation_chunk.message.__class__

                    # 尝试提取 token 的对数概率（logprobs）
                    logprobs = (generation_chunk.generation_info or {}).get("logprobs")
                    # 如果提供了回调管理器，则触发新 token 生成的事件（用于流式打印到控制台或前端）
                    if run_manager:
                        run_manager.on_llm_new_token(
                            generation_chunk.text,
                            chunk=generation_chunk,
                            logprobs=logprobs,
                        )

                    # 取消第一个块的标记
                    is_first_chunk = False
                    # 将转换好的标准数据块通过 yield 抛出给上层调用者
                    yield generation_chunk

        except openai.BadRequestError as e:
            # 捕获并专门处理 OpenAI 的错误请求异常
            _handle_openai_bad_request(e)

        # 针对 response_format 请求，处理其特有的最终补全结果（Final Completion）
        if hasattr(response, "get_final_completion") and "response_format" in payload:
            try:
                # 尝试获取经过校验的最终完整对象
                final_completion = response.get_final_completion()
                # 将完整对象转换为标准生成块
                generation_chunk = self._get_generation_chunk_from_completion(
                    final_completion
                )
                # 触发最终回调
                if run_manager:
                    run_manager.on_llm_new_token(
                        generation_chunk.text, chunk=generation_chunk
                    )
                # 抛出最后的总结块
                yield generation_chunk
            except AttributeError:
                # 降级回退：如果 get_final_completion 方法不存在（API 版本差异等原因），则静默跳过
                pass
