
import json
import logging
from typing import Dict, List, Optional, Tuple, Union

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)

from langchain_community.tools.tavily_search.tool import TavilySearchResults
from pydantic import Field

from src.tools.tavily_search.tavily_search_api_wrapper import (
    EnhancedTavilySearchAPIWrapper,
)

logger = logging.getLogger(__name__)


class TavilySearchWithImages(TavilySearchResults):  # type: ignore[override, override] # 继承 TavilySearchResults 类，实现带有图片的 Tavily 搜索工具，并忽略类型覆盖警告
    """查询 Tavily Search API 并返回 JSON 格式的数据的工具

    配置:
        安装 ``langchain-openai`` 和 ``tavily-python``, 并设置环境变量 ``TAVILY_API_KEY``.

        .. code-block:: bash

            pip install -U langchain-community tavily-python
            export TAVILY_API_KEY="your-api-key"

    实例化:

        .. code-block:: python

            from langchain_tavily.tavily_search import TavilySearch

            tool = TavilySearch(
                max_results=5,
                include_answer=True,
                include_raw_content=True,
                include_images=True,
                include_image_descriptions=True,
                # search_depth="advanced",
                # include_domains = []
                # exclude_domains = []
            )

    直接传参调用:

        .. code-block:: python

            tool.invoke({'query': 'who won the last french open'})

        .. code-block:: json

            {
                "url": "https://www.nytimes.com...",
                "content": "Novak Djokovic won the last French Open by beating Casper Ruud ..."
            }

    通过tool_call调用:

        .. code-block:: python

            tool.invoke({"args": {'query': 'who won the last french open'}, "type": "tool_call", "id": "foo", "name": "tavily"})

        .. code-block:: python

            ToolMessage(
                content='{ "url": "https://www.nytimes.com...", "content": "Novak Djokovic won the last French Open by beating Casper Ruud ..." }',
                artifact={
                    'query': 'who won the last french open',
                    'follow_up_questions': None,
                    'answer': 'Novak ...',
                    'images': [
                        'https://www.amny.com/wp-content/uploads/2023/06/AP23162622181176-1200x800.jpg',
                        ...
                        ],
                    'results': [
                        {
                            'title': 'Djokovic ...',
                            'url': 'https://www.nytimes.com...',
                            'content': "Novak...",
                            'score': 0.99505633,
                            'raw_content': 'Tennis\nNovak ...'
                        },
                        ...
                    ],
                    'response_time': 2.92
                },
                tool_call_id='1',
                name='tavily_search_results_json',
            )

    """  # noqa: E501 # 忽略由于单行注释或字符串过长导致的 E501 代码风格检查错误

    include_image_descriptions: bool = False  # 定义类属性 include_image_descriptions，类型为布尔值，默认值为 False，用于控制是否在结果中包含图片描述
    """Include a image descriptions in the response.

    Default is False.
    """

    api_wrapper: EnhancedTavilySearchAPIWrapper = Field(  # 定义类属性 api_wrapper，类型为 EnhancedTavilySearchAPIWrapper，使用 Pydantic 的 Field 进行配置
        default_factory=EnhancedTavilySearchAPIWrapper  # 指定 default_factory 为 EnhancedTavilySearchAPIWrapper，在实例化时会自动调用该工厂类创建实例
    )  # type: ignore[arg-type] # 忽略由于传入类型与父类可能不兼容而产生的类型检查错误

    def _run(  # 定义工具的同步执行方法 _run
        self,  # 实例方法的默认参数 self，指代当前对象实例
        query: str,  # 定义参数 query，类型为字符串，表示需要搜索的查询关键词
        run_manager: Optional[CallbackManagerForToolRun] = None,  # 定义可选参数 run_manager，用于 LangChain 工具运行时的回调管理，默认值为 None
    ) -> Tuple[Union[List[Dict[str, str]], str], Dict]:  # 声明方法的返回值类型为一个元组，包含处理后的结果（列表或字符串）和原始结果字典
        """Use the tool."""
        # TODO: remove try/except, should be handled by BaseTool
        try:  # 开始 try 块，尝试执行 API 调用以捕获潜在的网络或接口错误
            raw_results = self.api_wrapper.raw_results(  # 调用 api_wrapper 实例的 raw_results 方法，并将返回的原始数据赋值给 raw_results 变量
                query,  # 传入用户的搜索查询关键词
                self.max_results,  # 传入实例配置的 max_results（最大返回结果数量）
                self.search_depth,  # 传入实例配置的 search_depth（搜索深度，如 basic 或 advanced）
                self.include_domains,  # 传入实例配置的 include_domains（指定只在这些域名中搜索）
                self.exclude_domains,  # 传入实例配置的 exclude_domains（排除这些域名的搜索结果）
                self.include_answer,  # 传入实例配置的 include_answer（是否在结果中包含直接的回答文本）
                self.include_raw_content,  # 传入实例配置的 include_raw_content（是否包含搜索网页的原始 HTML/文本内容）
                self.include_images,  # 传入实例配置的 include_images（是否在搜索结果中返回图片 URL）
                self.include_image_descriptions,  # 传入实例配置的 include_image_descriptions（是否同时返回图片的描述信息）
            )
        except Exception as e:  # 捕获 try 块中抛出的任何继承自 Exception 的异常，并将异常对象赋值给 e
            logger.error("Tavily search returned error: {}".format(e))  # 使用日志记录器输出错误信息，记录 Tavily 搜索过程中发生的具体异常详情
            error_result = json.dumps({"error": repr(e)}, ensure_ascii=False)  # 将异常的 repr 表示封装成包含 error 键的字典，并序列化为 JSON 字符串，ensure_ascii=False 确保中文字符正常显示
            return error_result, {}  # 发生异常时，提前返回包含错误信息的 JSON 字符串和空的原始结果字典
        cleaned_results = self.api_wrapper.clean_results_with_images(raw_results)  # 调用 api_wrapper 提供的 clean_results_with_images 方法，对原始结果进行清洗和格式化（包含图片处理）
        logger.debug(  # 使用日志记录器输出调试信息
            "sync: %s", json.dumps(cleaned_results, indent=2, ensure_ascii=False)  # 序列化清洗后的结果为格式化的 JSON 字符串（缩进2个空格），用于 sync 模式的调试日志记录
        )
        result_json = json.dumps(cleaned_results, ensure_ascii=False)  # 将最终清洗好的结果数据序列化为 JSON 格式字符串，便于上层应用或 Agent 解析使用
        return result_json, raw_results  # 返回处理后的结果 JSON 字符串，以及未处理的原始结果数据字典，供后续链或模型使用

    async def _arun(  # 定义工具的异步执行方法 _arun，支持通过 asyncio 进行并发调用
        self,  # 实例方法的默认参数 self，指代当前对象实例
        query: str,  # 定义参数 query，类型为字符串，表示需要搜索的查询关键词
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,  # 定义可选参数 run_manager，用于异步执行时的回调管理，默认值为 None
    ) -> Tuple[Union[List[Dict[str, str]], str], Dict]:  # 声明方法的返回值类型与同步方法相同，为一个包含处理结果和原始结果的元组
        """Use the tool asynchronously."""
        try:  # 开始 try 块，尝试异步调用 API 以捕获潜在的网络或接口错误
            raw_results = await self.api_wrapper.raw_results_async(  # 使用 await 异步调用 api_wrapper 的 raw_results_async 方法，获取原始搜索数据
                query,  # 传入用户的搜索查询关键词
                self.max_results,  # 传入实例配置的 max_results（最大返回结果数量）
                self.search_depth,  # 传入实例配置的 search_depth（搜索深度）
                self.include_domains,  # 传入实例配置的 include_domains（指定搜索的域名列表）
                self.exclude_domains,  # 传入实例配置的 exclude_domains（排除的域名列表）
                self.include_answer,  # 传入实例配置的 include_answer（是否包含直接回答）
                self.include_raw_content,  # 传入实例配置的 include_raw_content（是否包含原始网页内容）
                self.include_images,  # 传入实例配置的 include_images（是否返回图片）
                self.include_image_descriptions,  # 传入实例配置的 include_image_descriptions（是否返回图片描述）
            )
        except Exception as e:  # 捕获异步执行过程中抛出的任何继承自 Exception 的异常
            logger.error("Tavily search returned error: {}".format(e))  # 记录异常日志，输出具体的错误信息
            error_result = json.dumps({"error": repr(e)}, ensure_ascii=False)  # 组装错误信息的 JSON 字符串，保留非 ASCII 字符（如中文错误信息）
            return error_result, {}  # 如果异步调用失败，则返回包含错误详情的字符串和一个空的原始结果字典
        cleaned_results = self.api_wrapper.clean_results_with_images(raw_results)  # 调用 clean_results_with_images 方法清洗原始数据，确保图片和文本信息的结构符合预期
        logger.debug(  # 记录调试级别的日志信息
            "async: %s", json.dumps(cleaned_results, indent=2, ensure_ascii=False)  # 将异步获取并清洗的结果格式化为 JSON 字符串打印在日志中，便于排查异步流程问题
        )
        result_json = json.dumps(cleaned_results, ensure_ascii=False)  # 将最终清洗后的字典数据序列化成 JSON 字符串，作为给模型或代理工具的最终文本输出
        return result_json, raw_results  # 返回序列化后的结果 JSON 字符串和最初的原始结果字典
