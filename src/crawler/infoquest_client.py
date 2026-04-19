import json
import logging
import os
from typing import Dict, Any

import requests

logger = logging.getLogger(__name__)

class InfoQuestClient:
    """
    InfoQuest 抓取客户端：负责将“给定 URL”转换为可直接消费的网页内容字符串。

    这个类主要做三件事：
    1. 统一封装与 InfoQuest Reader API 的通信细节（请求头、请求体、鉴权、参数规范化）。
    2. 对响应结果做防御性处理（状态码校验、空响应校验、JSON 字段提取与多级回退）。
    3. 以稳定字符串结果返回给上游调用方，避免异常直接打断主流程。
    """
    
    def __init__(self, fetch_time: int = -1, timeout: int = -1, navi_timeout: int = -1):
        # 打印初始化横幅，便于在日志中快速识别 InfoQuest 客户端的启动时刻
        logger.info(
            "\n============================================\n"
            "🚀 BytePlus InfoQuest Crawler Initialization 🚀\n"
            "============================================"
        )
        
        # 保存抓取阶段超时配置（-1 表示不显式设置，由服务端默认策略处理）
        self.fetch_time = fetch_time
        # 保存请求总超时配置
        self.timeout = timeout
        # 保存导航超时配置（如页面跳转、渲染等待阶段）
        self.navi_timeout = navi_timeout
        # 预先记录 API Key 是否存在，供启动日志展示
        self.api_key_set = bool(os.getenv("INFOQUEST_API_KEY"))
        
        # 组织一段可读性更强的配置摘要日志，便于排查线上参数问题
        config_details = (
            f"\n📋 Configuration Details:\n"
            f"├── Fetch Timeout: {fetch_time} {'(Default: No timeout)' if fetch_time == -1 else '(Custom)'}\n"
            f"├── Timeout: {timeout} {'(Default: No timeout)' if timeout == -1 else '(Custom)'}\n"
            f"├── Navigation Timeout: {navi_timeout} {'(Default: No timeout)' if navi_timeout == -1 else '(Custom)'}\n"
            f"└── API Key: {'✅ Configured' if self.api_key_set else '❌ Not set'}"
        )
        
        # 打印配置摘要
        logger.info(config_details)
        # 打印分隔线，提升日志可读性
        logger.info("\n" + "*" * 70 + "\n")
    
    def crawl(self, url: str, return_format: str = "html") -> str:
        """
        执行 InfoQuest 抓取操作，将指定 URL 转换为可直接消费的网页内容字符串。
        """
        # 记录当前待抓取 URL
        logger.debug("Preparing request for URL: %s", url)
        
        # 构造请求头（Content-Type + 可选 Authorization）
        headers = self._prepare_headers()
        
        # 构造请求体（url、format 及可选超时参数）
        data = self._prepare_request_data(url, return_format)
        
        # 记录请求关键信息，方便定位请求参数问题
        logger.debug(
            "InfoQuest Crawler request prepared: endpoint=https://reader.infoquest.bytepluses.com, "
            "format=%s",
            data.get("format")
        )
        
        # 记录即将发起网络请求
        logger.debug("Sending crawl request to InfoQuest API")
        try:
            # 向 InfoQuest Reader 接口发送 POST 请求
            response = requests.post(
                "https://reader.infoquest.bytepluses.com",
                headers=headers,
                json=data
            )
            
            # 第一层防御：HTTP 状态码非 200 直接视为失败并返回错误字符串
            if response.status_code != 200:
                # 拼接状态码与响应体，便于快速定位失败原因
                error_message = f"InfoQuest API returned status {response.status_code}: {response.text}"
                # 记录错误日志
                logger.error(error_message)
                # 统一返回 Error: 前缀，方便上游做字符串层面的失败判断
                return f"Error: {error_message}"
            
            # 第二层防御：响应体为空也按失败处理，避免上游拿到空内容误判成功
            if not response.text or not response.text.strip():
                # 组织空响应错误信息
                error_message = "InfoQuest Crawler API returned empty response"
                # 记录包含 URL 的错误日志
                logger.error("BytePlus InfoQuest Crawler returned empty response for URL: %s", url)
                # 返回统一错误字符串
                return f"Error: {error_message}"
                
            # 优先尝试按 JSON 解析，以提取结构化字段中的正文内容
            try:
                # 将响应文本反序列化为 Python 对象
                response_data = json.loads(response.text)
                # 首选字段：reader_result（该字段通常是清洗后的主体内容）
                if "reader_result" in response_data:
                    # 命中首选字段，记录调试日志
                    logger.debug("Successfully extracted reader_result from JSON response")
                    # 返回正文内容给上游
                    return response_data["reader_result"]
                elif "content" in response_data:
                    # 次选字段：content（兼容某些返回结构）
                    logger.debug("Using content field as fallback")
                    # 返回 content 作为降级结果
                    return response_data["content"]
                else:
                    # 两个关键字段都不存在时，继续走后续逻辑回退到原始文本
                    logger.warning("Neither reader_result nor content field found in JSON response")
            except json.JSONDecodeError:
                # 响应不是 JSON 时，保留原始文本作为结果（兼容纯文本/HTML 响应）
                logger.debug("Response is not in JSON format, returning as-is")
                
            # 在 DEBUG 模式下打印部分样本，便于排障且避免日志过长
            if logger.isEnabledFor(logging.DEBUG):
                # 最多截取前 200 字符作为样本
                response_sample = response.text[:200] + ("..." if len(response.text) > 200 else "")
                # 记录响应长度与样本内容
                logger.debug(
                    "Successfully received response, content length: %d bytes, first 200 chars: %s",
                    len(response.text), response_sample
                )
            # 默认返回原始响应文本（在前面未命中结构化字段时作为最终回退）
            return response.text
        except Exception as e:
            # 捕获网络异常、序列化异常等未预期错误，保证接口稳定返回
            error_message = f"Request to InfoQuest API failed: {str(e)}"
            # 记录异常信息
            logger.error(error_message)
            # 返回统一错误字符串，避免抛异常打断上游流程
            return f"Error: {error_message}"
    
    def _prepare_headers(self) -> Dict[str, str]:
        """构造请求头。"""
        # 基础请求头：声明 JSON 请求体
        headers = {
            "Content-Type": "application/json",
        }
        
        # 若环境变量中存在 API Key，则注入 Bearer 鉴权头
        if os.getenv("INFOQUEST_API_KEY"):
            # 读取环境变量并写入 Authorization 头
            headers["Authorization"] = f"Bearer {os.getenv('INFOQUEST_API_KEY')}"
            # 记录鉴权头已注入
            logger.debug("API key added to request headers")
        else:
            # 未配置 API Key 时输出告警（有些环境可能允许匿名访问或走网关鉴权）
            logger.warning(
                "InfoQuest API key is not set. Provide your own key for authentication."
            )
        
        # 返回构造好的请求头
        return headers
    
    def _prepare_request_data(self, url: str, return_format: str) -> Dict[str, Any]:
        """构造请求体，并按约定格式化参数。"""
        # 规范化返回格式：内部常用 html，这里转换为服务端约定的 HTML
        if return_format and return_format.lower() == "html":
            # 命中 html 时统一转为大写
            normalized_format = "HTML"
        else:
            # 其他格式保持原值透传
            normalized_format = return_format
        
        # 先放入必填字段：目标 URL 与返回格式
        data = {"url": url, "format": normalized_format}
        
        # 收集可选超时参数：仅当值大于 0 时才下发，避免无意义配置污染请求体
        timeout_params = {}
        if self.fetch_time > 0:
            # 抓取阶段超时
            timeout_params["fetch_time"] = self.fetch_time
        if self.timeout > 0:
            # 请求总超时
            timeout_params["timeout"] = self.timeout
        if self.navi_timeout > 0:
            # 导航阶段超时
            timeout_params["navi_timeout"] = self.navi_timeout
        
        # 若存在有效超时参数，则记录日志并合并到请求体
        if timeout_params:
            logger.debug("Applying timeout parameters: %s", timeout_params)
            data.update(timeout_params)
        
        # 返回最终请求体
        return data
