"""Tool for the InfoQuest search API."""

import json
import logging
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union
from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from src.tools.infoquest_search.infoquest_search_api import InfoQuestAPIWrapper

logger = logging.getLogger(__name__)

class InfoQuestInput(BaseModel):  # 定义 InfoQuest 工具的输入模型，继承自 pydantic 的 BaseModel
    """InfoQuest 工具的输入参数。"""

    query: str = Field(description="search query to look up")  # 定义 query 字段，类型为字符串，并提供描述说明，表示需要查找的搜索查询关键词

class InfoQuestSearchResults(BaseTool):  # 定义 InfoQuest 搜索结果工具类，继承自 BaseTool，实现带有图片结果的 InfoQuest 搜索工具
    """查询 InfoQuest Search API 并返回包含图片的格式化结果的工具。

配置:
    安装所需的包并设置环境变量 ``INFOQUEST_API_KEY``。

    .. code-block:: bash

        pip install -U langchain-community aiohttp
        export INFOQUEST_API_KEY="your-api-key"

实例化:
    .. code-block:: python

        from your_module import InfoQuestSearch 

        tool = InfoQuestSearchResults(
            output_format="json",
            time_range=10,
            site="nytimes.com"
        )

直接传参调用:
    .. code-block:: python

        tool.invoke({
            'query': 'who won the last french open'
        })

    .. code-block:: json

        [
            {
                "type": "page",
                "title": "Djokovic Claims French Open Title...",
                "url": "https://www.nytimes.com/...",
                "desc": "Novak Djokovic won the 2024 French Open by defeating Casper Ruud..."
            },
            {
                "type": "news",
                "time_frame": "2 days ago",
                "title": "French Open Finals Recap",
                "url": "https://www.nytimes.com/...",
                "source": "New York Times"
            },
            {
                "type": "image_url",
                "image_url": {"url": "https://www.nytimes.com/.../djokovic.jpg"},
                "image_description": "Novak Djokovic celebrating his French Open victory"
            }
        ]

通过tool_call调用:
    .. code-block:: python

        tool.invoke({
            "args": {
                'query': 'who won the last french open',
            },
            "type": "tool_call",
            "id": "foo",
            "name": "infoquest"
        })

    .. code-block:: python

        ToolMessage(
            content='[
                {"type": "page", "title": "Djokovic Claims...", "url": "https://www.nytimes.com/...", "desc": "Novak Djokovic won..."},
                {"type": "news", "time_frame": "2 days ago", "title": "French Open Finals...", "url": "https://www.nytimes.com/...", "source": "New York Times"},
                {"type": "image_url", "image_url": {"url": "https://www.nytimes.com/.../djokovic.jpg"}, "image_description": "Novak Djokovic celebrating..."}
            ]',
            tool_call_id='1',
            name='infoquest_search_results_json',
        )


    """  # noqa: E501 # 忽略由于单行注释或字符串过长导致的 E501 代码风格检查错误

    name: str = "infoquest_search_results_json"  # 定义工具的名称，Agent 将使用此名称调用该工具
    description: str = (  # 定义工具的描述信息，帮助 Agent 理解何时以及如何使用此工具
        "A search engine optimized for comprehensive, accurate, and trusted results. "
        "Useful for when you need to answer questions about current events. "
        "Input should be a search query."
    )
    args_schema: Type[BaseModel] = InfoQuestInput  # 指定工具的参数模式（Schema）为 InfoQuestInput
    """The tool response format."""

    time_range: int = -1  # 定义类属性 time_range，类型为整数，默认值为 -1，用于限制搜索结果的时间范围
    """用于过滤搜索结果的时间范围（以天为单位）。

    如果设置为正整数（例如 30），则仅包含过去 N 天内的结果。
    默认值为 -1，表示不应用时间范围过滤器。
    """

    site: str = ""  # 定义类属性 site，类型为字符串，默认值为空字符串，用于将搜索结果限制在特定域名内
    """用于将搜索结果限制在特定域名的字符串（例如 "nytimes.com"）。

    如果提供，则仅返回来自指定域名的结果。
    默认值为空字符串，表示不应用域名限制。
    """

    api_wrapper: InfoQuestAPIWrapper = Field(default_factory=InfoQuestAPIWrapper)  # type: ignore[arg-type] # 定义类属性 api_wrapper，类型为 InfoQuestAPIWrapper，使用 Field 的 default_factory 在实例化时自动创建，并忽略类型检查警告
    response_format: Literal["content_and_artifact"] = "content_and_artifact"  # 定义响应格式，固定为 "content_and_artifact"，表示返回内容和工件

    def __init__(self, **kwargs: Any) -> None:  # 定义初始化方法
        # 如果提供了 infoquest_api_key，则使用它创建 api_wrapper 实例
        if "infoquest_api_key" in kwargs:  # 检查传入参数中是否包含 infoquest_api_key
            kwargs["api_wrapper"] = InfoQuestAPIWrapper(  # 创建 InfoQuestAPIWrapper 实例并赋值给 api_wrapper
                infoquest_api_key=kwargs["infoquest_api_key"]  # 传入 API 密钥
            )
            logger.debug("API wrapper initialized with provided key")  # 记录调试日志，表示已使用提供的密钥初始化 API 包装器

        super().__init__(**kwargs)  # 调用父类 BaseTool 的初始化方法，传入剩余的参数

        logger.info(  # 记录工具初始化成功的日志信息
            "\n============================================\n"
            "🚀 BytePlus InfoQuest Search Initialization 🚀\n"
            "============================================"
        )
        
        # 准备初始化详细信息
        time_range_status = f"{self.time_range} days" if hasattr(self, 'time_range') and self.time_range > 0 else "Disabled"  # 判断并格式化时间范围状态
        site_filter = f"'{self.site}'" if hasattr(self, 'site') and self.site else "Disabled"  # 判断并格式化站点过滤状态
        
        initialization_details = (  # 组装初始化参数的详细信息字符串
            f"\n🔧 Tool Information:\n"
            f"├── Tool Name: {self.name}\n"
            f"├── Time Range Filter: {time_range_status}\n"
            f"└── Site Filter: {site_filter}\n"
            f"📊 Configuration Summary:\n"
            f"├── Response Format: {self.response_format}\n"
        )
        
        logger.info(initialization_details)  # 输出初始化详情日志
        logger.info("\n" + "*" * 70 + "\n")  # 输出分隔符日志

    def _run(  # 定义工具的同步执行方法 _run
            self,  # 实例方法的默认参数 self，指代当前对象实例
            query: str,  # 定义参数 query，类型为字符串，表示需要搜索的查询关键词
            run_manager: Optional[CallbackManagerForToolRun] = None,  # 定义可选参数 run_manager，用于 LangChain 工具运行时的回调管理，默认值为 None
    ) -> Tuple[Union[List[Dict[str, str]], str], Dict]:  # 声明方法的返回值类型为一个元组，包含处理后的结果（列表或字符串）和原始结果字典
        """Use the tool."""
        try:  # 开始 try 块，尝试执行 API 调用以捕获潜在的网络或接口错误
            logger.debug(f"Executing search with parameters: time_range={self.time_range}, site={self.site}")  # 记录调试日志，输出当前执行搜索的参数信息
            raw_results = self.api_wrapper.raw_results(  # 调用 api_wrapper 实例的 raw_results 方法，获取原始搜索数据
                query,  # 传入用户的搜索查询关键词
                self.time_range,  # 传入实例配置的时间范围过滤器
                self.site  # 传入实例配置的站点过滤器
            )
            logger.debug("Processing raw search results")  # 记录调试日志，表示开始处理原始搜索结果
            cleaned_results = self.api_wrapper.clean_results_with_images(raw_results["results"])  # 调用 clean_results_with_images 方法对原始结果中的 results 列表进行清洗和格式化（包含图片处理）

            result_json = json.dumps(cleaned_results, ensure_ascii=False)  # 将清洗后的结果序列化为 JSON 格式字符串，ensure_ascii=False 确保中文字符正常显示

            logger.info(  # 记录信息级别的日志，表示同步搜索执行完成，并输出结果数量
                f"Search tool execution completed | "
                f"mode=synchronous | "
                f"results_count={len(cleaned_results)}"
            )
            return result_json, raw_results  # 返回处理后的结果 JSON 字符串，以及未处理的原始结果数据字典，供后续链或模型使用
        except Exception as e:  # 捕获 try 块中抛出的任何继承自 Exception 的异常，并将异常对象赋值给 e
            logger.error(  # 使用日志记录器输出错误信息，记录同步搜索过程中发生的具体异常详情
                f"Search tool execution failed | "
                f"mode=synchronous | "
                f"error={str(e)}"
            )
            error_result = json.dumps({"error": repr(e)}, ensure_ascii=False)  # 将异常的 repr 表示封装成包含 error 键的字典，并序列化为 JSON 字符串
            return error_result, {}  # 发生异常时，提前返回包含错误信息的 JSON 字符串和空的原始结果字典

    async def _arun(  # 定义工具的异步执行方法 _arun，支持通过 asyncio 进行并发调用
            self,  # 实例方法的默认参数 self，指代当前对象实例
            query: str,  # 定义参数 query，类型为字符串，表示需要搜索的查询关键词
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,  # 定义可选参数 run_manager，用于异步执行时的回调管理，默认值为 None
    ) -> Tuple[Union[List[Dict[str, str]], str], Dict]:  # 声明方法的返回值类型与同步方法相同，为一个包含处理结果和原始结果的元组
        """Use the tool asynchronously."""
        if logger.isEnabledFor(logging.DEBUG):  # 判断当前日志级别是否开启了 DEBUG
            query_truncated = query[:50] + "..." if len(query) > 50 else query  # 截断过长的查询关键词，用于日志输出
            logger.debug(  # 记录调试日志，表示异步搜索工具开始执行
                f"Search tool execution started | "
                f"mode=asynchronous | "
                f"query={query_truncated}"
            )
        try:  # 开始 try 块，尝试异步调用 API 以捕获潜在的网络或接口错误
            logger.debug(f"Executing async search with parameters: time_range={self.time_range}, site={self.site}")  # 记录调试日志，输出异步执行搜索的参数信息

            raw_results = await self.api_wrapper.raw_results_async(  # 使用 await 异步调用 api_wrapper 的 raw_results_async 方法，获取原始搜索数据
                query,  # 传入用户的搜索查询关键词
                self.time_range,  # 传入实例配置的时间范围过滤器
                self.site  # 传入实例配置的站点过滤器
            )

            logger.debug("Processing raw async search results")  # 记录调试日志，表示开始处理异步返回的原始搜索结果
            cleaned_results = self.api_wrapper.clean_results_with_images(raw_results["results"])  # 调用 clean_results_with_images 方法清洗异步获取的原始数据

            result_json = json.dumps(cleaned_results, ensure_ascii=False)  # 将最终清洗后的字典数据序列化成 JSON 字符串，作为给模型或代理工具的最终文本输出

            logger.debug(  # 记录调试级别的日志信息，表示异步搜索执行完成，并输出结果数量
                f"Search tool execution completed | "
                f"mode=asynchronous | "
                f"results_count={len(cleaned_results)}"
            )

            return result_json, raw_results  # 返回序列化后的结果 JSON 字符串和最初的原始结果字典
        except Exception as e:  # 捕获异步执行过程中抛出的任何继承自 Exception 的异常
            logger.error(  # 记录异常日志，输出异步执行过程中发生的具体错误信息
                f"Search tool execution failed | "
                f"mode=asynchronous | "
                f"error={str(e)}"
            )
            error_result = json.dumps({"error": repr(e)}, ensure_ascii=False)  # 组装错误信息的 JSON 字符串，保留非 ASCII 字符（如中文错误信息）
            return error_result, {}  # 如果异步调用失败，则返回包含错误详情的字符串和一个空的原始结果字典
