
import re
import logging

from src.config.tools import CrawlerEngine
from src.config import load_yaml_config
from src.crawler.article import Article
from src.crawler.infoquest_client import InfoQuestClient
from src.crawler.jina_client import JinaClient
from src.crawler.readability_extractor import ReadabilityExtractor

logger = logging.getLogger(__name__)


def safe_truncate(text: str, max_length: int = 500) -> str:
    """
    安全截断文本到指定最大长度，尽量避免破坏多字节字符边界。

    参数:
        text: 待截断的原始文本
        max_length: 允许保留的最大字符数

    返回:
        安全可用的截断文本，尽量避免编码相关问题
    """
    # 若输入本身为 None，直接透传，避免后续 len(None) 抛出异常
    if text is None:
        # 保持上游语义：空值输入仍返回空值
        return None
    
    # 若长度未超限，无需处理，直接返回原文
    if len(text) <= max_length:
        # 早返回可减少不必要的分支与字符串操作
        return text
    
    # 占位符是 "..."（长度 3），当 max_length 小于 3 时只能返回其前缀
    if max_length < 3:
        # 例如 max_length=2 时返回 ".."，保证总长度不超限
        return "..."[:max_length]
    
    # 优先使用标准库 textwrap.shorten：对 Unicode 与词边界处理更稳健
    try:
        # 延迟导入，只有需要截断时才加载该模块
        import textwrap
        # width 为总宽度上限，placeholder 会占用其中一部分长度
        return textwrap.shorten(text, width=max_length, placeholder="...")
    except (ImportError, TypeError):
        # 兜底路径：老版本环境或 textwrap 遇到类型问题时使用手动截断
        # 先预留 3 个字符给 "..."，正文只保留 max_length - 3
        truncated = text[:max_length - 3]
        # 去掉尾部可能残留的代理项（surrogate），避免出现不完整字符
        while truncated and ord(truncated[-1]) >= 0xD800 and ord(truncated[-1]) <= 0xDFFF:
            # 逐个回退，直到最后一个字符不再是代理项
            truncated = truncated[:-1]
        # 拼接省略号并返回最终结果
        return truncated + "..."


def is_html_content(content: str) -> bool:
    """
    检查给定内容是否为 HTML。

    使用一种更稳健的检测方法，检查常见的 HTML 模式，
    包括 DOCTYPE 声明、HTML 标签以及其他 HTML 标记。
    """
    # 第一层防御：空字符串、None、全空白都直接判定为非 HTML
    if not content or not content.strip():
        return False
    
    # 统一去掉首尾空白，避免前导换行/空格影响后续的起始匹配
    content = content.strip()
    
    # HTML 注释块通常以 <!-- 开头并包含 --> 结束，可作为 HTML 的强信号
    if content.startswith('<!--') and '-->' in content:
        return True
    
    # <!DOCTYPE html ...> 是标准 HTML 文档声明，忽略大小写提高兼容性
    if re.match(r'^<!DOCTYPE\s+html', content, re.IGNORECASE):
        return True
    
    # 某些页面会先声明 XML，再出现 <html>；这种场景也视作 HTML
    if content.startswith('<?xml') and '<html' in content:
        return True
    
    # 起始标签快速判定：覆盖最常见的根/结构/内容标签，降低误判成本
    html_start_patterns = [
        r'^<html',
        r'^<head',
        r'^<body',
        r'^<title',
        r'^<meta',
        r'^<link',
        r'^<script',
        r'^<style',
        r'^<div',
        r'^<p>',
        r'^<p\s',
        r'^<span',
        r'^<h[1-6]',
        r'^<!DOCTYPE',
        r'^<\!DOCTYPE',
    ]
    
    # 只要命中任一高置信起始模式，即可提前返回 True
    for pattern in html_start_patterns:
        if re.match(pattern, content, re.IGNORECASE):
            return True
    
    # 第二层兜底：若文本中存在形如 <...> 的标记，再进一步做细粒度校验
    if re.search(r'<[^>]+>', content):
        # 通过常见 HTML 属性/元素提高判定可信度，避免把普通 XML 误判为 HTML
        html_indicators = [
            r'href\s*=',
            r'src\s*=',
            r'class\s*=',
            r'id\s*=',
            r'<img\s',
            r'<a\s',
            r'<div',
            r'<p>',
            r'<p\s',
            r'<!DOCTYPE',
        ]
        
        # 命中任一指标即可确认是 HTML 片段
        for indicator in html_indicators:
            if re.search(indicator, content, re.IGNORECASE):
                return True
        
        # 兼容自闭合标签写法（XHTML/部分生成器常见），作为补充判据
        self_closing_tags = [
            r'<img\s+[^>]*?/>',
            r'<br\s*/?>',
            r'<hr\s*/?>',
            r'<input\s+[^>]*?/>',
            r'<meta\s+[^>]*?/>',
            r'<link\s+[^>]*?/>',
        ]
        
        # 自闭合标签命中同样可以确认 HTML
        for tag in self_closing_tags:
            if re.search(tag, content, re.IGNORECASE):
                return True
    
    # 所有启发式规则都未命中，保守返回 False
    return False


class Crawler:
    def crawl(self, url: str) -> Article:
        # 该方法负责抓取指定 URL 的网页内容，并将其整理为 Article 对象返回
        # 为了帮助 LLM 更好地理解网页内容，系统会先从 HTML 中提取较干净的文章正文，
        # 再将其转换为 Markdown，并进一步拆分为文本块和图片块，
        # 最终组织成一条统一的 LLM 输入消息。
        #
        # 当前系统支持多种爬虫引擎：
        # - Jina：接入方便，但在正文可读性提取方面有一定局限
        # - InfoQuest：字节系产品，支持更丰富的配置参数，
        #  例如 fetch_time、timeout 和 navi_timeout
        #
        # 这里不直接使用 Jina 自带的 Markdown 转换能力，
        # 而是使用我们自己的处理方案，以获得更好的正文提取效果。
        
        # 读取爬虫配置，决定当前使用哪一种底层抓取引擎
        # Get crawler configuration
        config = load_yaml_config("conf.yaml")
        crawler_config = config.get("CRAWLER_ENGINE", {})
        
        # 根据配置选择具体的爬虫客户端，并执行抓取获取 HTML 内容
        # Get the selected crawler tool based on configuration
        crawler_client = self._select_crawler_tool(crawler_config)
        html = self._crawl_with_tool(crawler_client, url)
        
        # 如果抓取结果为空，返回一个兜底的 Article，避免上层逻辑报错
        # Check if we got valid HTML content
        if not html or not html.strip():
            logger.warning(f"Empty content received from URL {url}")
            article = Article(
                title="Empty Content",
                html_content="<p>No content could be extracted from this page</p>"
            )
            article.url = url
            return article
        
        # 如果返回结果不是 HTML，则构造一个包含原始内容摘要的兜底 Article
        # Check if content is actually HTML using more robust detection
        if not is_html_content(html):
            logger.warning(f"Non-HTML content received from URL {url}, creating fallback article")
            # Return a simple article with the raw content (safely truncated)
            article = Article(
                title="Non-HTML Content",
                html_content=f"<p>This URL returned content that cannot be parsed as HTML. Raw content: {safe_truncate(html, 500)}</p>"
            )
            article.url = url
            return article
        
        try:
            # 对 HTML 做正文提取，尽量拿到更干净、适合后续处理的文章内容
            extractor = ReadabilityExtractor()
            article = extractor.extract_article(html)
        except Exception as e:
            # 如果正文提取失败，则退回到原始 HTML 的截断内容，保证流程不中断
            logger.error(f"Failed to extract article from {url}: {repr(e)}")
            # Fall back to a simple article with the raw HTML (safely truncated)
            article = Article(
                title="Content Extraction Failed",
                html_content=f"<p>Content extraction failed. Raw content: {safe_truncate(html, 500)}</p>"
            )
            article.url = url
            return article
        
        article.url = url
        return article
    
    def _select_crawler_tool(self, crawler_config: dict):
        # 从配置中读取爬虫引擎类型，默认使用 Jina
        # Only check engine from configuration file
        engine = crawler_config.get("engine", CrawlerEngine.JINA.value)
        
        if engine == CrawlerEngine.JINA.value:
            # 使用 Jina 作为抓取后端
            logger.info(f"Selecting Jina crawler engine")
            return JinaClient()
        elif engine == CrawlerEngine.INFOQUEST.value:
            # 使用 InfoQuest 作为抓取后端，并读取其专属超时参数
            logger.info(f"Selecting InfoQuest crawler engine")
            # Read timeout parameters directly from crawler_config root level
            # These parameters are only effective when engine is set to "infoquest"
            fetch_time = crawler_config.get("fetch_time", -1)
            timeout = crawler_config.get("timeout", -1)
            navi_timeout = crawler_config.get("navi_timeout", -1)
            
            # 如果配置了超时相关参数，则打印调试日志，方便排查抓取问题
            # Log the configuration being used
            if fetch_time > 0 or timeout > 0 or navi_timeout > 0:
                logger.debug(
                    f"Initializing InfoQuestCrawler with parameters: "
                    f"fetch_time={fetch_time}, "
                    f"timeout={timeout}, "
                    f"navi_timeout={navi_timeout}"
                )
            
            # 用配置参数初始化 InfoQuest 客户端
            # Initialize InfoQuestClient with the parameters from configuration
            return InfoQuestClient(
                fetch_time=fetch_time,
                timeout=timeout,
                navi_timeout=navi_timeout
            )
        else:
            # 对不支持的引擎直接抛错，避免静默失败
            raise ValueError(f"Unsupported crawler engine: {engine}")
    
    def _crawl_with_tool(self, crawler_client, url: str) -> str:
        # 统一封装实际抓取动作，并记录当前使用的抓取客户端
        logger.info(f"Crawling URL: {url} using {crawler_client.__class__.__name__}")
        try:
            # 调用底层客户端抓取网页，并要求返回 HTML 格式内容
            return crawler_client.crawl(url, return_format="html")
        except Exception as e:
            # 记录抓取失败日志，并将异常继续抛给上层处理
            logger.error(f"Failed to fetch URL {url} using {crawler_client.__class__.__name__}: {repr(e)}")
            raise
