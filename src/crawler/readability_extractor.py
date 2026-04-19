import logging

from readabilipy import simple_json_from_html_string

from .article import Article

logger = logging.getLogger(__name__)


class ReadabilityExtractor:
    """
    基于 Readability 算法从原始 HTML 中提取更干净的正文与标题，
    并封装为统一的 `Article` 对象返回，供后续 Markdown 转换和 LLM 消费。
    """
    def extract_article(self, html: str) -> Article:
        # 调用 readabilipy 将原始 HTML 提取为结构化字典（含 title/content 等字段）
        article = simple_json_from_html_string(html, use_readability=True)
        
        # 读取正文内容字段
        content = article.get("content")
        # 防御性兜底：正文为空时填充默认提示，避免下游拿到空内容
        if not content or not str(content).strip():
            logger.warning("Readability extraction returned empty content")
            content = "<p>No content could be extracted from this page</p>"
        
        # 读取标题字段
        title = article.get("title")
        # 防御性兜底：标题缺失时使用默认标题，保证 Article 数据完整
        if not title or not str(title).strip():
            title = "Untitled"
        
        # 统一封装为 Article 对象，交给后续 Markdown/消息转换链路使用
        return Article(
            title=title,
            html_content=content,
        )
