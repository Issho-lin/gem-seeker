
import json
from typing import Dict, List, Optional

import aiohttp
import requests
from langchain_tavily._utilities import TAVILY_API_URL
from langchain_tavily.tavily_search import (
    TavilySearchAPIWrapper as OriginalTavilySearchAPIWrapper,
)

from src.tools.search_postprocessor import SearchResultPostProcessor
from src.tools.search import get_search_config

class EnhancedTavilySearchAPIWrapper(OriginalTavilySearchAPIWrapper):
    # 继承自 LangChain 原生的 Tavily 包装器，对其功能进行增强扩展（支持多模态和配置化后置处理）
    """
    1. 扩展 API 请求参数（打通图片搜索能力）
    - 重写同步的 raw_results 和异步的 raw_results_async 方法
    - 原生的 LangChain 封装主要面向纯文本，这里显式地将 include_images 和 include_image_descriptions 等高级参数透传给了 Tavily API，让搜索引擎能够返回图片数据
    2. 重塑返回数据结构（多模态标准化）
    - 重写 clean_results_with_images 方法，将 Tavily 杂乱的原始 JSON 响应拆解并组装成两种高度标准化的字典：
     - 网页文本 ：标记为 "type": "page" ，包含标题、内容、链接和相关性评分。
     - 图片信息 ：标记为 "type": "image_url" ，包含图片的 URL 和描述信息。
    3. 注入后置处理管道（结合 YAML 配置）
    - 在返回结果前，调用 get_search_config() 从 conf.yaml 中读取 min_score_threshold （最低分数阈值）和 max_content_length_per_page （单页最大长度）。
    - 将读取到的配置传递给自定义的 SearchResultPostProcessor ，对搜索结果进行最终的“清洗”。
    """
    def raw_results(
        self,
        query: str,  # 用户的搜索查询词
        max_results: Optional[int] = 5,  # 最大返回结果数，默认 5 条
        search_depth: Optional[str] = "advanced",  # 搜索深度，默认使用 advanced 获取更优质内容
        include_domains: Optional[List[str]] = [],  # 限定只在这些域名内搜索
        exclude_domains: Optional[List[str]] = [],  # 排除这些域名的搜索结果
        include_answer: Optional[bool] = False,  # 是否让 Tavily 自动生成一段简短回答
        include_raw_content: Optional[bool] = False,  # 是否包含网页的原始 HTML/长文本内容
        include_images: Optional[bool] = False,  # 【增强点】是否包含图片搜索结果
        include_image_descriptions: Optional[bool] = False,  # 【增强点】是否包含图片的描述信息
    ) -> Dict:
        # 构造请求 Tavily API 的参数字典
        params = {
            "api_key": self.tavily_api_key.get_secret_value(),  # 安全地从环境变量或配置中获取 API Key
            "query": query,
            "max_results": max_results,
            "search_depth": search_depth,
            "include_domains": include_domains,
            "exclude_domains": exclude_domains,
            "include_answer": include_answer,
            "include_raw_content": include_raw_content,
            "include_images": include_images,
            "include_image_descriptions": include_image_descriptions,
        }
        # 发起同步 POST 请求到 Tavily 搜索 API 路由
        response = requests.post(
            # type: ignore
            f"{TAVILY_API_URL}/search",
            json=params,  # 将参数序列化为 JSON 放到请求体中
        )
        response.raise_for_status()  # 防御性编程：如果 HTTP 状态码不是 200 系列，则立刻抛出异常
        return response.json()  # 将响应体解析为字典并返回

    async def raw_results_async(
        self,
        query: str,  # 用户的搜索查询词
        max_results: Optional[int] = 5,  # 最大返回结果数
        search_depth: Optional[str] = "advanced",  # 搜索深度
        include_domains: Optional[List[str]] = [],  # 限定包含域名
        exclude_domains: Optional[List[str]] = [],  # 限定排除域名
        include_answer: Optional[bool] = False,  # 是否包含回答
        include_raw_content: Optional[bool] = False,  # 是否包含原始内容
        include_images: Optional[bool] = False,  # 是否包含图片
        include_image_descriptions: Optional[bool] = False,  # 是否包含图片描述
    ) -> Dict:
        """异步从 Tavily 搜索 API 获取结果（支持高并发）"""

        # 定义一个内部异步闭包函数来执行实际的 HTTP 请求
        async def fetch() -> str:
            params = {
                "api_key": self.tavily_api_key.get_secret_value(),  # 同样安全获取 API Key
                "query": query,
                "max_results": max_results,
                "search_depth": search_depth,
                "include_domains": include_domains,
                "exclude_domains": exclude_domains,
                "include_answer": include_answer,
                "include_raw_content": include_raw_content,
                "include_images": include_images,
                "include_image_descriptions": include_image_descriptions,
            }
            # 使用 aiohttp 创建异步客户端会话，trust_env=True 允许读取系统级环境变量（如代理）
            async with aiohttp.ClientSession(trust_env=True) as session:
                # 发起异步 POST 请求
                async with session.post(f"{TAVILY_API_URL}/search", json=params) as res:
                    if res.status == 200:  # 检查响应状态
                        data = await res.text()  # 异步读取响应体文本
                        return data  # 返回包含 JSON 字符串的数据
                    else:
                        # 防御性抛错，携带状态码与原因
                        raise Exception(f"Error {res.status}: {res.reason}")

        results_json_str = await fetch()  # 等待异步请求完成
        return json.loads(results_json_str)  # 反序列化为字典并返回

    def clean_results_with_images(
        self, raw_results: Dict[str, List[Dict]]
    ) -> List[Dict]:
        """清洗 Tavily 搜索 API 返回的结果，提取标准化的文本和图片信息"""
        results = raw_results.get("results", [])  # 防御性获取网页结果列表
        clean_results = []  # 初始化用于存放清洗后结果的空列表
        
        # 1. 处理网页文本结果
        for result in results:
            # 构建标准化的网页结果字典
            clean_result = {
                "type": "page",  # 明确标记为网页文本类型
                "title": result.get("title", ""),  # 安全获取网页标题
                "url": result.get("url", ""),  # 安全获取网页链接
                "content": result.get("content", ""),  # 安全获取网页正文摘要
                "score": result.get("score", 0),  # 获取搜索相关性评分，用于后续过滤排序
            }
            # 使用海象运算符 (:=)，如果 API 返回了 raw_content 且非空，则追加到字典中
            if raw_content := result.get("raw_content"):
                clean_result["raw_content"] = raw_content
            clean_results.append(clean_result)  # 加入清洗结果列表
            
        # 2. 处理图片搜索结果
        images = raw_results.get("images", [])  # 防御性获取图片列表，防止键不存在报错
        for image in images:
            # 构建标准化的多模态图片字典，这种格式能够完美兼容 LLM Vision 输入
            clean_result = {
                "type": "image_url",  # 明确标记为图片链接类型
                "image_url": {"url": image.get("url", "")},  # 嵌套的字典格式
                "image_description": image.get("description", ""),  # 安全获取图片描述
            }
            clean_results.append(clean_result)  # 同样加入清洗结果列表

        # 3. 后置处理管道（过滤、去重、Base64清理与 Token 防护）
        search_config = get_search_config()  # 从外部（如 conf.yaml）加载搜索动态配置
        # 实例化后置处理器并执行处理逻辑
        clean_results = SearchResultPostProcessor(
            min_score_threshold=search_config.get("min_score_threshold"),  # 注入最低分数阈值以过滤低质量网页
            max_content_length_per_page=search_config.get(
                "max_content_length_per_page"
            ),  # 注入最大截断长度防止 LLM Context 溢出
        ).process_results(clean_results)  # 执行流水线操作

        return clean_results  # 返回最终干净、安全且标准化后的多模态搜索结果列表
