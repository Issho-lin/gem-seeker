import logging
import os

from typing import Optional, List
from pathlib import Path

from langchain_community.tools import (
    BraveSearch,
    DuckDuckGoSearchResults,
    GoogleSerperRun,
    SearxSearchRun,
    WikipediaQueryRun,
    ArxivQueryRun
)
from langchain_community.utilities import (
    ArxivAPIWrapper,
    BraveSearchWrapper,
    GoogleSerperAPIWrapper,
    SearxSearchWrapper,
    WikipediaAPIWrapper,
)

from src.tools.decorators import create_logged_tool
from src.tools.tavily_search.tavily_search_with_images import TavilySearchWithImages
from src.tools.infoquest_search.infoquest_search_results import InfoQuestSearchResults

from src.config.loader import load_yaml_config
from src.config.tools import SearchEngine, SELECTED_SEARCH_ENGINE

logger = logging.getLogger(__name__)

# 带有志记录并且支持图片的 Tavily 搜索工具
LoggedTavilySearch = create_logged_tool(TavilySearchWithImages)
LoggedInfoQuestSearch = create_logged_tool(InfoQuestSearchResults)
LoggedDuckDuckGoSearch = create_logged_tool(DuckDuckGoSearchResults)
LoggedDuckDuckGoSearch = create_logged_tool(DuckDuckGoSearchResults)
LoggedBraveSearch = create_logged_tool(BraveSearch)
LoggedSerperSearch = create_logged_tool(GoogleSerperRun)
LoggedArxivSearch = create_logged_tool(ArxivQueryRun)
LoggedSearxSearch = create_logged_tool(SearxSearchRun)
LoggedWikipediaSearch = create_logged_tool(WikipediaQueryRun)


def get_search_config():
    # 防御性编程：基于当前文件位置动态计算 conf.yaml 的绝对路径，
    # 避免因执行命令的当前工作目录（CWD）不同而导致找不到配置文件的问题。
    config_path = str((Path(__file__).parent.parent.parent / "conf.yaml").resolve())
    config = load_yaml_config(config_path)
    search_config = config.get("SEARCH_ENGINE", {})
    return search_config


def get_web_search_tool(max_search_results: int):
    """
    基于系统配置获取指定的 Web 搜索引擎工具实例 (Factory Pattern)。
    
    根据 `SELECTED_SEARCH_ENGINE` 环境变量或全局配置，动态实例化并返回
    对应的已增强日志功能 (Logged) 的搜索工具。
    
    Args:
        max_search_results (int): 搜索引擎返回的最大结果数量。
        
    Returns:
        Tool: 封装好的搜索工具实例，通常用于 LangGraph / Agent 的工具列表。
        
    Raises:
        ValueError: 当配置了不支持的搜索引擎时抛出异常。
    """
    # 获取搜索配置字典，这里通过 .get() 获取可以避免 KeyError
    search_config = get_search_config()

    if SELECTED_SEARCH_ENGINE == SearchEngine.TAVILY.value:
        # 1. Tavily 搜索引擎配置 (AI-native 搜索引擎)
        # 采用防御性编程，使用 .get() 方法安全获取配置，并提供合理的默认值
        include_domains: Optional[List[str]] = search_config.get("include_domains", [])
        exclude_domains: Optional[List[str]] = search_config.get("exclude_domains", [])
        include_answer: bool = search_config.get("include_answer", False)
        search_depth: str = search_config.get("search_depth", "advanced")
        include_raw_content: bool = search_config.get("include_raw_content", True)
        
        # 多模态图片支持：根据配置决定是否拉取图片及图片描述，适配 LLM Vision 能力
        include_images: bool = search_config.get("include_images", True)
        include_image_descriptions: bool = include_images and search_config.get(
            "include_image_descriptions", True
        )

        # 返回注入了日志记录功能的 Tavily 搜索工具实例
        return LoggedTavilySearch(
            name="web_search",  # 统一工具名称为 "web_search"，便于 Agent 通过一致的工具名调用
            max_results=max_search_results,
            include_answer=include_answer,
            search_depth=search_depth,
            include_raw_content=include_raw_content,
            include_images=include_images,
            include_image_descriptions=include_image_descriptions,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
        )
    elif SELECTED_SEARCH_ENGINE == SearchEngine.INFOQUEST.value:
        # 2. InfoQuest 搜索引擎 (自定义或内部搜索引擎)
        # 获取时间范围和限定站点，默认不限制 (-1 / 空字符串)
        time_range = search_config.get("time_range", -1)
        site = search_config.get("site", "")
        logger.info(
            f"InfoQuest search configuration loaded: time_range={time_range}, site={site}"
        )
        return LoggedInfoQuestSearch(
            name="web_search",
            time_range=time_range,
            site=site,
        )
    elif SELECTED_SEARCH_ENGINE == SearchEngine.DUCKDUCKGO.value:
        # 3. DuckDuckGo 搜索引擎 (注重隐私保护，无需 API Key 即可轻量级调用)
        return LoggedDuckDuckGoSearch(
            name="web_search",
            num_results=max_search_results,
        )
    elif SELECTED_SEARCH_ENGINE == SearchEngine.BRAVE_SEARCH.value:
        # 4. Brave 搜索引擎
        # 从环境变量中安全读取 API Key 进行鉴权
        return LoggedBraveSearch(
            name="web_search",
            search_wrapper=BraveSearchWrapper(
                api_key=os.getenv("BRAVE_SEARCH_API_KEY", ""),
                search_kwargs={"count": max_search_results},
            ),
        )
    elif SELECTED_SEARCH_ENGINE == SearchEngine.SERPER.value:
        # 5. Google Serper 搜索引擎 (Google 搜索的非官方 API 封装)
        return LoggedSerperSearch(
            name="web_search",
            api_wrapper=GoogleSerperAPIWrapper(
                k=max_search_results,
                serper_api_key=os.getenv("SERPER_API_KEY", ""),
            ),
        )
    elif SELECTED_SEARCH_ENGINE == SearchEngine.ARXIV.value:
        # 6. Arxiv 论文检索引擎
        return LoggedArxivSearch(
            name="web_search",
            api_wrapper=ArxivAPIWrapper(
                top_k_results=max_search_results,
                load_max_docs=max_search_results,
                load_all_available_meta=True,  # 确保加载所有可用的论文元数据 (如作者、摘要、发布时间等)
            ),
        )
    elif SELECTED_SEARCH_ENGINE == SearchEngine.SEARX.value:
        # 7. Searx 搜索引擎 (开源、隐私友好的元搜索引擎，可聚合多个引擎结果)
        return LoggedSearxSearch(
            name="web_search",
            wrapper=SearxSearchWrapper(
                k=max_search_results,
            ),
        )
    elif SELECTED_SEARCH_ENGINE == SearchEngine.WIKIPEDIA.value:
        # 8. Wikipedia 维基百科搜索引擎
        # 从配置中提取语言环境，默认使用英文 (en)
        wiki_lang = search_config.get("wikipedia_lang", "en")
        
        # 限制维基百科返回的单篇文档最大字符数，这在控制大语言模型 Token 消耗和防止上下文超限上非常关键
        wiki_doc_content_chars_max = search_config.get(
            "wikipedia_doc_content_chars_max", 4000
        )
        return LoggedWikipediaSearch(
            name="web_search",
            api_wrapper=WikipediaAPIWrapper(
                lang=wiki_lang,
                top_k_results=max_search_results,
                load_all_available_meta=True,
                doc_content_chars_max=wiki_doc_content_chars_max,
            ),
        )
    else:
        # 兜底：如果配置了未知的搜索引擎，主动抛出异常，防止流程静默失败 (Fail-fast 原则)
        raise ValueError(f"Unsupported search engine: {SELECTED_SEARCH_ENGINE}")