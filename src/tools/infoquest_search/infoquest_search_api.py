
import json
from typing import Any, Dict, List

import aiohttp
import requests
from langchain_core.utils import get_from_dict_or_env
from pydantic import BaseModel, ConfigDict, SecretStr, model_validator
import logging

logger = logging.getLogger(__name__)

INFOQUEST_API_URL = "https://search.infoquest.bytepluses.com"

class InfoQuestAPIWrapper(BaseModel): # 定义 InfoQuestAPIWrapper 类，继承自 BaseModel，用于封装 API 调用
    """Wrapper for InfoQuest Search API."""

    infoquest_api_key: SecretStr # 声明 infoquest_api_key 属性，类型为 SecretStr（自动隐藏其真实值的安全字符串）
    model_config = ConfigDict( # 定义该 Pydantic 模型的配置字典
        extra="forbid", # 配置为禁止传入模型中未定义的额外字段，以确保数据严格匹配
    ) # 结束模型配置字典的定义

    @model_validator(mode="before") # 使用 Pydantic 的验证器装饰器，在模型验证之前执行该方法
    @classmethod # 声明这是一个类方法，而非实例方法
    def validate_environment(cls, values: Dict) -> Any: # 定义 validate_environment 方法，接收字典并返回任意类型
        """Validate that api key and endpoint exists in environment.""" # 方法的文档字符串：验证环境变量中是否存在 API Key 和 Endpoint
        logger.info("Initializing BytePlus InfoQuest Product - Search API client") # 记录信息级别的日志，表示正在初始化 Search API 客户端

        infoquest_api_key = get_from_dict_or_env( # 调用函数从传入的 values 字典或环境变量中获取 API Key
            values, "infoquest_api_key", "INFOQUEST_API_KEY" # 依次尝试从字典键 infoquest_api_key 或环境变量 INFOQUEST_API_KEY 获取
        ) # 结束 get_from_dict_or_env 的参数列表
        values["infoquest_api_key"] = infoquest_api_key # 将获取到的 API Key 存入 values 字典，供后续实例化使用

        logger.info("BytePlus InfoQuest Product - Environment validation successful") # 记录日志，表示环境变量验证成功
        return values # 返回更新后的 values 字典，继续 Pydantic 的实例化过程

    def raw_results( # 定义 raw_results 方法
        self, # 实例方法的 self 参数
        query: str, # 接收字符串类型的搜索关键词参数
        time_range: int, # 接收整数类型的时间范围参数（如最近几天）
        site: str, # 接收字符串类型的特定站点搜索过滤参数
        output_format: str = "JSON", # 接收字符串类型的输出格式参数，默认值为 "JSON"
    ) -> Dict: # 指定方法返回一个字典类型的数据
        """Get results from the InfoQuest Search API synchronously.""" # 方法的文档字符串：同步获取 InfoQuest Search API 的结果
        if logger.isEnabledFor(logging.DEBUG): # 检查当前日志级别是否允许输出 DEBUG 级别的日志
            query_truncated = query[:50] + "..." if len(query) > 50 else query # 如果查询字符串超过 50 个字符，则进行截断并添加省略号
            logger.debug( # 记录 DEBUG 级别的日志信息
                f"InfoQuest - Search API request initiated | " # 日志前缀，表示发起 Search API 请求
                f"operation=search | " # 记录当前操作类型为 search
                f"query_truncated={query_truncated} | " # 记录被截断的查询字符串
                f"has_time_filter={time_range > 0} | " # 记录是否包含时间过滤条件
                f"has_site_filter={bool(site)} | " # 记录是否包含站点过滤条件
                f"request_type=sync" # 记录请求类型为同步 (sync)
            ) # 结束 DEBUG 日志记录

        headers = { # 定义 HTTP 请求的头部信息字典
            "Content-Type": "application/json", # 指定请求体的内容类型为 JSON
            "Authorization": f"Bearer {self.infoquest_api_key.get_secret_value()}", # 将 API Key 作为 Bearer Token 放入认证头中
        } # 结束 headers 字典的定义

        params = { # 定义 API 请求的参数字典
            "format": output_format, # 设置期望的响应格式
            "query": query # 设置搜索关键词
        } # 结束 params 字典的基础定义
        if time_range > 0: # 如果时间范围参数大于 0，说明需要进行时间过滤
            params["time_range"] = time_range # 将 time_range 参数添加到请求参数字典中
            logger.debug(f"InfoQuest - Applying time range filter: time_range_days={time_range}") # 记录添加时间过滤参数的日志

        if site != "": # 如果 site 参数不为空字符串，说明需要进行站点过滤
            params["site"] = site # 将 site 参数添加到请求参数字典中
            logger.debug(f"InfoQuest - Applying site filter: site={site}") # 记录添加站点过滤参数的日志

        response = requests.post( # 发起同步的 HTTP POST 请求
            f"{INFOQUEST_API_URL}", # 请求的 URL，即 InfoQuest 的 API 地址
            headers=headers, # 传入之前构造的请求头部
            json=params # 将 params 字典作为 JSON 请求体发送
        ) # 结束 requests.post 的调用
        response.raise_for_status() # 如果响应状态码不是 2xx（例如 404, 500），则抛出 HTTPError 异常

        # 打印部分响应数据用于调试
        response_json = response.json() # 将响应的 JSON 文本解析为 Python 字典对象
        if logger.isEnabledFor(logging.DEBUG): # 再次检查当前是否允许 DEBUG 级别的日志输出
            response_sample = json.dumps(response_json)[:200] + ("..." if len(json.dumps(response_json)) > 200 else "") # 将响应字典转为 JSON 字符串并截断为前 200 个字符
            logger.debug( # 记录 DEBUG 级别的日志信息
                f"Search API request completed successfully | " # 日志信息表示 API 请求已成功完成
                f"service=InfoQuest | " # 记录服务名称
                f"status=success | " # 记录状态为成功
                f"response_sample={response_sample}" # 记录部分响应内容样本
            ) # 结束 DEBUG 日志记录

        return response_json["search_result"] # 从响应字典中提取 "search_result" 字段并返回

    async def raw_results_async( # 定义 raw_results_async 异步方法
        self, # 实例方法的 self 参数
        query: str, # 接收字符串类型的搜索关键词参数
        time_range: int, # 接收整数类型的时间范围参数
        site: str, # 接收字符串类型的特定站点搜索过滤参数
        output_format: str = "JSON", # 接收字符串类型的输出格式参数，默认值为 "JSON"
    ) -> Dict: # 指定方法返回一个字典类型的数据
        """Get results from the InfoQuest Search API asynchronously.""" # 方法的文档字符串：异步获取 InfoQuest Search API 的结果

        if logger.isEnabledFor(logging.DEBUG): # 检查当前日志级别是否允许输出 DEBUG 级别的日志
            query_truncated = query[:50] + "..." if len(query) > 50 else query # 同样对过长的查询字符串进行截断
            logger.debug( # 记录 DEBUG 级别的日志信息
                f"BytePlus InfoQuest - Search API async request initiated | " # 日志前缀，表示发起异步 Search API 请求
                f"operation=search | " # 记录操作类型
                f"query_truncated={query_truncated} | " # 记录被截断的查询字符串
                f"has_time_filter={time_range > 0} | " # 记录是否包含时间过滤条件
                f"has_site_filter={bool(site)} | " # 记录是否包含站点过滤条件
                f"request_type=async" # 记录请求类型为异步 (async)
            ) # 结束 DEBUG 日志记录
        # Function to perform the API call # 注释：定义一个内部函数来执行实际的 API 调用
        async def fetch() -> str: # 定义一个名为 fetch 的异步内部函数，返回字符串
            headers = { # 定义 HTTP 请求的头部信息字典
                "Content-Type": "application/json", # 指定请求体内容类型为 JSON
                "Authorization": f"Bearer {self.infoquest_api_key.get_secret_value()}", # 将 API Key 作为 Bearer Token 放入认证头中
            } # 结束 headers 字典的定义
            params = { # 定义 API 请求的参数字典
                "format": output_format, # 设置期望的响应格式
                "query": query, # 设置搜索关键词
            } # 结束 params 字典的基础定义
            if time_range > 0: # 如果时间范围参数大于 0
                params["time_range"] = time_range # 将时间范围添加到参数字典中
                logger.debug(f"Applying time range filter in async request: {time_range} days") # 记录异步请求的时间过滤日志
            if site != "": # 如果站点参数不为空
                params["site"] = site # 将站点信息添加到参数字典中
                logger.debug(f"Applying site filter in async request: {site}") # 记录异步请求的站点过滤日志

            async with aiohttp.ClientSession(trust_env=True) as session: # 创建一个异步的 aiohttp 客户端会话，trust_env=True 表示信任环境变量代理
                async with session.post(f"{INFOQUEST_API_URL}", headers=headers, json=params) as res: # 发起异步 POST 请求
                    if res.status == 200: # 如果 HTTP 响应状态码为 200 (OK)
                        data = await res.text() # 异步读取响应体的纯文本数据
                        return data # 返回读取到的文本数据
                    else: # 如果响应状态码不是 200
                        raise Exception(f"Error {res.status}: {res.reason}") # 抛出包含状态码和错误原因的异常
        results_json_str = await fetch() # 等待内部异步函数 fetch() 的执行结果，得到 JSON 字符串

        # Print partial response for debugging # 注释：打印部分响应数据用于调试
        if logger.isEnabledFor(logging.DEBUG): # 检查当前日志级别是否允许输出 DEBUG 级别的日志
            response_sample = results_json_str[:200] + ("..." if len(results_json_str) > 200 else "") # 将字符串截断为前 200 个字符
            logger.debug( # 记录 DEBUG 级别的日志信息
                f"Async search API request completed successfully | " # 记录异步 API 请求已成功完成
                f"service=InfoQuest | " # 记录服务名称
                f"status=success | " # 记录状态为成功
                f"response_sample={response_sample}" # 记录部分响应内容样本
            ) # 结束 DEBUG 日志记录
        return json.loads(results_json_str)["search_result"] # 将 JSON 字符串反序列化为字典，并提取返回 "search_result" 字段

    def clean_results_with_images( # 定义 clean_results_with_images 方法，用于清理带有图片的搜索结果
        self, raw_results: List[Dict[str, Dict[str, Dict[str, Any]]]] # 接收名为 raw_results 的复杂嵌套列表/字典结构数据
    ) -> List[Dict]: # 指定方法返回一个字典列表
        """Clean results from InfoQuest Search API.""" # 方法的文档字符串：清理来自 InfoQuest Search API 的结果
        logger.debug("Processing search results") # 记录日志，表示开始处理搜索结果

        seen_urls = set() # 初始化一个空集合 seen_urls，用于存储已经处理过的 URL 以避免重复
        clean_results = [] # 初始化一个空列表 clean_results，用于存放清洗后的最终结果
        counts = {"pages": 0, "news": 0, "images": 0} # 初始化一个字典，用于统计不同类型的抓取数量（网页、新闻、图片）

        for content_list in raw_results: # 遍历传入的 raw_results 列表
            content = content_list["content"] # 从当前列表中提取 "content" 字段的值
            results = content["results"] # 从 content 字典中提取 "results" 字段，这通常包含实际的搜索结果数据


            if results.get("organic"): # 如果结果字典中包含 "organic"（自然搜索结果）字段
                organic_results = results["organic"] # 获取所有的自然搜索结果项
                for result in organic_results: # 遍历每一项自然搜索结果
                    clean_result = { # 构建清洗后的网页结果字典
                        "type": "page", # 设置结果类型为 "page" (网页)
                        "title": result["title"], # 提取标题字段
                        "url": result["url"], # 提取 URL 字段
                        "desc": result["desc"], # 提取描述字段
                    } # 结束清洗结果字典的构建
                    url = clean_result["url"] # 将当前结果的 URL 取出赋值给变量 url
                    if isinstance(url, str) and url and url not in seen_urls: # 检查 url 是否为字符串、是否非空，且尚未被处理过
                        seen_urls.add(url) # 将当前 URL 添加到已处理集合中
                        clean_results.append(clean_result) # 将清洗后的结果追加到最终列表中
                        counts["pages"] += 1 # 将网页类型计数器加 1

            if results.get("top_stories"): # 如果结果字典中包含 "top_stories"（热门新闻）字段
                news = results["top_stories"] # 获取热门新闻相关的数据字典
                for obj in news["items"]: # 遍历热门新闻的 "items" 列表
                    clean_result = { # 构建清洗后的新闻结果字典
                        "type": "news", # 设置结果类型为 "news" (新闻)
                        "time_frame": obj["time_frame"], # 提取发布时间范围字段
                        "title": obj["title"], # 提取新闻标题
                        "url": obj["url"], # 提取新闻 URL
                        "source": obj["source"], # 提取新闻来源
                    } # 结束清洗结果字典的构建
                    url = clean_result["url"] # 将当前结果的 URL 取出赋值给变量 url
                    if isinstance(url, str) and url and url not in seen_urls: # 检查 url 是否为字符串、是否非空，且尚未被处理过
                        seen_urls.add(url) # 将当前 URL 添加到已处理集合中
                        clean_results.append(clean_result) # 将清洗后的结果追加到最终列表中
                        counts["news"] += 1 # 将新闻类型计数器加 1

            if results.get("images"): # 如果结果字典中包含 "images"（图片结果）字段
                images = results["images"] # 获取图片相关的数据字典
                for image in images["items"]: # 遍历图片结果的 "items" 列表
                    clean_result = { # 构建清洗后的图片结果字典
                        "type": "image_url", # 设置结果类型为 "image_url" (图片链接)
                        "image_url": image["url"], # 提取图片链接
                        "image_description": image["alt"], # 提取图片的替代文本 (alt) 作为描述
                    } # 结束清洗结果字典的构建
                    url = clean_result["image_url"] # 将当前结果的图片链接取出赋值给变量 url
                    if isinstance(url, str) and url and url not in seen_urls: # 检查 url 是否为字符串、是否非空，且尚未被处理过
                        seen_urls.add(url) # 将当前图片 URL 添加到已处理集合中
                        clean_results.append(clean_result) # 将清洗后的图片结果追加到最终列表中
                        counts["images"] += 1 # 将图片类型计数器加 1

        logger.debug( # 记录结果处理完成的汇总信息日志
            f"Results processing completed | " # 记录前缀：结果处理完成
            f"total_results={len(clean_results)} | " # 记录清洗后的总结果数量
            f"pages={counts['pages']} | " # 记录处理的网页结果数量
            f"news_items={counts['news']} | " # 记录处理的新闻结果数量
            f"images={counts['images']} | " # 记录处理的图片结果数量
            f"unique_urls={len(seen_urls)}" # 记录去重后的唯一 URL 数量
        ) # 结束汇总信息的 DEBUG 日志记录

        return clean_results # 返回清洗、提取且去重后的字典列表
