import logging
import os

import requests

logger = logging.getLogger(__name__)


class JinaClient:
    """
    Jina 抓取客户端：负责将“给定 URL”提交给 Jina Reader，并返回网页读取结果字符串。
    """
    def crawl(self, url: str, return_format: str = "html") -> str:
        # 构造请求头：声明请求体是 JSON
        headers = {
            "Content-Type": "application/json",
            # 通过自定义头告诉 Jina 期望的返回格式（默认 html）
            "X-Return-Format": return_format,
        }
        # 如果环境变量里有 API Key，则附加 Bearer 鉴权头
        if os.getenv("JINA_API_KEY"):
            headers["Authorization"] = f"Bearer {os.getenv('JINA_API_KEY')}"
        else:
            logger.warning(
                "Jina API key is not set. Provide your own key to access a higher rate limit. See https://jina.ai/reader for more information."
            )
        # 请求体仅需传入目标 URL
        data = {"url": url}
        # 捕获网络层和运行时异常，保证函数始终返回字符串结果
        try:
            # 向 Jina Reader 发起 POST 请求
            response = requests.post("https://r.jina.ai/", headers=headers, json=data)
            
            # 第一层校验：HTTP 状态码非 200 直接判定为失败
            if response.status_code != 200:
                # 拼接状态码与响应内容，便于上游定位失败原因
                error_message = f"Jina API returned status {response.status_code}: {response.text}"
                logger.error(error_message)
                # 统一返回 Error 前缀，便于上游做失败分支判断
                return f"Error: {error_message}"
            
            # 第二层校验：响应体为空时同样视为失败
            if not response.text or not response.text.strip():
                # 组织空响应错误信息
                error_message = "Jina API returned empty response"
                logger.error(error_message)
                # 返回统一错误字符串，避免继续向下游传空内容
                return f"Error: {error_message}"
            
            # 正常路径：返回抓取到的文本内容
            return response.text
        except Exception as e:
            # 异常路径：将异常文本化，避免直接抛出中断上游流程
            error_message = f"Request to Jina API failed: {str(e)}"
            logger.error(error_message)
            # 返回统一错误字符串
            return f"Error: {error_message}"
