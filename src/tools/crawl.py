
import json
import logging
from typing import Annotated, Optional
from urllib.parse import urlparse

from langchain_core.tools import tool

from src.crawler import Crawler

from .decorators import log_io

logger = logging.getLogger(__name__)

def is_pdf_url(url: Optional[str]) -> bool:
    """Check if the URL points to a PDF file."""
    if not url:
        return False
    parsed_url = urlparse(url)
    return parsed_url.path.lower().endswith('.pdf')


@tool
@log_io
def crawl_tool(
    url: Annotated[str, "The url to crawl."],
) -> str:
    """Use this to crawl a url and get a readable content in markdown format."""
    # 接收一个 URL，抓取网页正文，并返回可读的 Markdown 文本摘要。

    # 如果传入的是 PDF 链接，则不进入网页抓取流程，直接返回说明信息
    # Special handling for PDF URLs
    if is_pdf_url(url):
        # 记录日志，说明当前 URL 被识别为 PDF 并跳过抓取
        logger.info(f"PDF URL detected, skipping crawling: {url}")
        # 构造统一的 JSON 返回结构，告诉调用方该链接是 PDF，无法直接爬取
        pdf_message = json.dumps({
            "url": url,
            "error": "PDF files cannot be crawled directly. Please download and view the PDF manually.",
            "crawled_content": None,
            "is_pdf": True
        })
        return pdf_message
    
    try:
        # 创建爬虫实例，并抓取目标 URL 的正文内容
        crawler = Crawler()
        article = crawler.crawl(url)
        # 将抓取结果转换为 Markdown，并截取前 100 个字符返回，避免内容过长
        return json.dumps({"url": url, "crawled_content": article.to_markdown()[:1000]})
    except BaseException as e:
        # 如果抓取过程中出现异常，则记录错误并将错误信息返回给调用方
        error_msg = f"Failed to crawl. Error: {repr(e)}"
        logger.error(error_msg)
        return error_msg
