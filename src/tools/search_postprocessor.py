import logging
import re
from typing import Dict, List

logger = logging.getLogger(__name__)


"""
## SearchResultPostProcessor的主要工作以及每一步工作的意义
### 1. 移除重复结果 (Remove Duplicates)
- 干的事情 ：通过维护一个 seen_urls 集合，根据搜索结果的 url （或图片结果的 image_url ）过滤掉来源相同的重复内容。
- 意义 ：不同的搜索引擎 API 有时会返回指向同一个网页的多个条目。去重可以避免相同的上下文被重复喂给 LLM，节省 LLM 的 Context Window（上下文窗口/Token），同时降低 LLM 产生重复或循环输出的风险。
### 2. 过滤低质量结果 (Filter Low Quality Results)
- 干的事情 ：根据初始化时传入的 min_score_threshold ，丢弃相关性评分（ score ）低于该阈值的网页结果。
- 意义 ：搜索 API 经常会返回一些仅仅是关键词命中但内容毫不相干的长尾结果。通过阈值过滤，可以确保只有最相关、最核心的信息进入下游，从而提高 LLM 最终回答的准确性和质量（即提高信噪比）。
### 3. 清理 Base64 图片数据 (Clean Base64 Images)
- 干的事情 ：使用正则表达式 r"data:image/[^;]+;base64,[a-zA-Z0-9+/=]+" ，扫描 content 、 raw_content 甚至 image_url 字段，将庞大的 base64 编码字符串替换为空格。
- 意义 ：这是该类 最关键的功能之一 。现代网页中经常内嵌 Base64 格式的小图标或图片。如果不加处理，这些动辄几万甚至几十万字符的无意义乱码会被一起送入 LLM。这不仅会迅速耗尽 Token 额度导致报错，还会严重干扰 LLM 对实际文本内容的理解。
### 4. 截断超长内容 (Truncate Long Content)
- 干的事情 ：根据 max_content_length_per_page 配置，对过长的文本内容（ content ）和图片描述（ image_description ）进行截断，并在末尾添加 ... 。对 raw_content 则允许双倍长度的截断。
- 意义 ：单篇网页的内容可能非常长（比如几万字的博客）。如果一篇网页就占满了 Token 限制，LLM 就无法参考其他网页的多样化视角。截断机制保证了信息的 广度优先于深度 ，让 Agent 能够看到更多不同来源的摘要信息。
### 5. 统一排序 (Sort by Score)
- 干的事情 ：最后将所有清洗完毕的结果按照相关性评分（ score ）从高到低进行降序排列。
- 意义 ：LLM 对输入上下文存在“注意力偏置”（通常对开头和结尾的信息关注度更高）。将最相关的结果排在最前面，有助于 LLM 更好地捕捉核心信息，提升回答质量。
"""


class SearchResultPostProcessor:
    """搜索结果后置处理器，用于对搜索结果进行过滤、清洗和截断等处理"""

    base64_pattern = r"data:image/[^;]+;base64,[a-zA-Z0-9+/=]+"  # 定义一个类属性正则表达式，用于匹配 base64 编码的图片数据格式

    def __init__(self, min_score_threshold: float, max_content_length_per_page: int):  # 初始化方法，接收最小分数阈值和每页最大内容长度作为参数
        """
        初始化后置处理器

        Args:
            min_score_threshold: 最小相关性分数阈值，低于该分数的搜索结果将被过滤
            max_content_length_per_page: 每页最大内容长度，超过该长度的文本将被截断
        """
        self.min_score_threshold = min_score_threshold  # 将传入的最小分数阈值赋值给实例属性
        self.max_content_length_per_page = max_content_length_per_page  # 将传入的最大内容长度赋值给实例属性

    def process_results(self, results: List[Dict]) -> List[Dict]:  # 定义处理搜索结果的主方法，接收结果字典列表并返回处理后的列表
        """
        处理搜索结果的主流程

        Args:
            results: 原始搜索结果列表

        Returns:
            处理后的结果列表
        """
        if not results:  # 如果传入的搜索结果为空（如 None 或空列表）
            return []  # 直接返回一个空列表，避免后续逻辑报错

        # 为了提高执行效率，将多个处理步骤合并在一次循环中进行
        cleaned_results = []  # 初始化一个空列表，用于存放清洗后符合要求的结果
        seen_urls = set()  # 初始化一个集合，用于记录已经处理过的 URL，以实现去重功能

        for result in results:  # 遍历原始搜索结果列表中的每一项
            # 1. 移除重复结果
            cleaned_result = self._remove_duplicates(result, seen_urls)  # 调用私有方法 _remove_duplicates 进行去重处理
            if not cleaned_result:  # 如果返回的结果为空字典（说明是重复项）
                continue  # 跳过当前项，继续处理下一个结果

            # 2. 过滤低质量（低分数）结果
            if (
                "page" == cleaned_result.get("type")  # 如果当前结果的类型是 "page"（网页）
                and self.min_score_threshold  # 并且当前处理器配置了 min_score_threshold 阈值
                and self.min_score_threshold > 0  # 并且该阈值大于 0（有效阈值）
                and cleaned_result.get("score", 0) < self.min_score_threshold  # 且当前结果的相关性分数低于设定的阈值（默认分数为 0）
            ):
                continue  # 认为该结果质量过低，跳过不加入最终结果中

            # 3. 清除内容中可能包含的 base64 编码的图片数据（因为这些数据通常非常庞大且无用）
            cleaned_result = self._remove_base64_images(cleaned_result)  # 调用私有方法 _remove_base64_images 进行清理
            if not cleaned_result:  # 如果清理后返回空字典（如某些包含无法处理的 base64 图片结果）
                continue  # 跳过当前项

            # 4. 如果配置了最大内容长度，对过长的内容进行截断处理
            if (
                self.max_content_length_per_page  # 检查是否配置了截断长度
                and self.max_content_length_per_page > 0  # 且截断长度是有效的大于 0 的数值
            ):
                cleaned_result = self._truncate_long_content(cleaned_result)  # 调用私有方法 _truncate_long_content 进行内容截断

            if cleaned_result:  # 如果经过上述所有步骤后，当前结果依然有效
                cleaned_results.append(cleaned_result)  # 将处理干净的结果追加到清理后的结果列表中

        # 5. 根据相关性分数对最终结果进行降序排序
        sorted_results = sorted(  # 使用 Python 内置的 sorted 函数
            cleaned_results, key=lambda x: x.get("score", 0), reverse=True  # 按照字典中的 "score" 字段进行排序，如果不存在则视为 0；reverse=True 表示降序
        )

        logger.info(  # 使用日志记录器打印信息级别的日志
            f"Search result post-processing: {len(results)} -> {len(sorted_results)}"  # 记录后置处理的统计信息，如“原始数量 -> 处理后数量”
        )
        return sorted_results  # 返回最终处理并排序完毕的结果列表

    def _remove_duplicates(self, result: Dict, seen_urls: set) -> Dict:  # 定义私有方法，基于 URL 去除重复的搜索结果
        """移除重复的结果"""

        url = result.get("url")  # 尝试从结果中获取常规的 "url" 字段
        if not url:  # 如果没有获取到常规的 url
            image_url_val = result.get("image_url", "")  # 尝试获取 "image_url" 字段的值
            if isinstance(image_url_val, dict):  # 如果 image_url 的值是一个字典（某些 API 的特殊返回格式）
                url = image_url_val.get("url", "")  # 从字典中提取实际的 "url" 字符串
            else:
                url = image_url_val  # 否则直接将 image_url_val 作为 URL

        if url and url not in seen_urls:  # 如果提取到了 URL，并且该 URL 不在之前处理过的 seen_urls 集合中
            seen_urls.add(url)  # 将这个新的 URL 加入集合，以便后续判断重复
            return result.copy()  # 返回该结果的浅拷贝，表示它是一个新的有效结果
        elif not url:
            # 对于那些根本没有 URL 的结果（无法判断重复性），选择保留它们
            return result.copy()  # 返回结果的浅拷贝

        return {}  # 如果 URL 已存在于 seen_urls 集合中，说明是重复项，返回空字典表示丢弃该结果

    def _remove_base64_images(self, result: Dict) -> Dict:  # 定义私有方法，用于根据结果类型移除 base64 编码的图片
        """从内容中移除 base64 编码的图片"""

        if "page" == result.get("type"):  # 判断当前结果的类型是否为 "page"（网页结果）
            cleaned_result = self.processPage(result)  # 如果是网页，调用 processPage 方法进行特定的清洗处理
        elif "image" == result.get("type"):  # 判断当前结果的类型是否为 "image"（图片结果）
            cleaned_result = self.processImage(result)  # 如果是图片，调用 processImage 方法进行特定的清洗处理
        else:
            # 对于其他类型（如果存在），保持原样不做 base64 替换处理
            cleaned_result = result.copy()  # 创建原始结果的浅拷贝，以防修改原数据

        return cleaned_result  # 返回根据类型清洗后的结果字典

    def _truncate_long_content(self, result: Dict) -> Dict:  # 定义私有方法，用于截断过长的内容字段
        """截断长内容"""

        truncated_result = result.copy()  # 对结果进行浅拷贝

        # 截断 content 字段的长度
        if "content" in truncated_result:  # 检查结果中是否有 content 字段
            content = truncated_result["content"]  # 获取 content 字符串
            if len(content) > self.max_content_length_per_page:  # 如果 content 长度超过了配置的单页最大长度
                truncated_result["content"] = (  # 对 content 进行切片截断
                    content[: self.max_content_length_per_page] + "..."  # 截取最大长度并加上省略号
                )
                logger.info(  # 记录截断日志，包含来源 URL 以便于追踪
                    f"Truncated long content from search result: {result.get('url', 'unknown')}"
                )

        # 截断 raw_content 字段的长度（其允许的长度可以稍微长一些）
        if "raw_content" in truncated_result:  # 检查结果中是否有 raw_content 字段
            raw_content = truncated_result["raw_content"]  # 获取 raw_content 字符串
            if len(raw_content) > self.max_content_length_per_page * 2:  # 如果 raw_content 长度超过了配置最大长度的 2 倍
                truncated_result["raw_content"] = (  # 对 raw_content 进行切片截断
                    raw_content[: self.max_content_length_per_page * 2] + "..."  # 截取 2 倍最大长度并加上省略号
                )
                logger.info(  # 记录截断日志，包含来源 URL
                    f"Truncated long raw content from search result: {result.get('url', 'unknown')}"
                )

        return truncated_result  # 返回截断处理后的结果字典

    def processPage(self, result: Dict) -> Dict:  # 定义处理网页类型结果的具体方法
        """处理网页类型的结果"""  # 文档字符串：处理网页类型的结果
        # 清理 content 字段中的 base64 图片
        cleaned_result = result.copy()  # 对传入的结果进行浅拷贝，避免修改原始对象

        if "content" in result:  # 检查结果字典中是否包含 "content" 字段
            original_content = result["content"]  # 提取原始的 content 字符串内容
            cleaned_content = re.sub(self.base64_pattern, " ", original_content)  # 使用正则表达式将内容中所有匹配的 base64 图片数据替换为一个空格
            cleaned_result["content"] = cleaned_content  # 将清理后的内容更新到新的结果字典中

            # 如果移除了大量的 base64 数据，记录调试日志
            if len(cleaned_content) < len(original_content) * 0.8:  # 判断如果清理后的长度小于清理前的 80%（说明移除了非常多的字符）
                logger.debug(  # 打印调试级别的日志
                    f"Removed base64 images from search content: {result.get('url', 'unknown')}"  # 记录该 URL 对应的 content 中移除了 base64 图片
                )

        # 清理 raw_content 字段中的 base64 图片
        if "raw_content" in cleaned_result:  # 检查清洗结果字典中是否包含 "raw_content" 字段
            original_raw_content = cleaned_result["raw_content"]  # 提取原始的 raw_content 字符串内容
            cleaned_raw_content = re.sub(self.base64_pattern, " ", original_raw_content)  # 同样使用正则表达式将 raw_content 中的 base64 图片数据替换为空格
            cleaned_result["raw_content"] = cleaned_raw_content  # 更新清理后的 raw_content 到字典中

            # 如果移除了大量的 base64 数据，记录调试日志
            if len(cleaned_raw_content) < len(original_raw_content) * 0.8:  # 判断清理后长度是否锐减（低于原来的 80%）
                logger.debug(  # 打印调试级别的日志
                    f"Removed base64 images from search raw content: {result.get('url', 'unknown')}"  # 记录该 URL 对应的 raw_content 中移除了 base64 图片
                )

        return cleaned_result  # 返回处理完 content 和 raw_content 的网页结果字典

    def processImage(self, result: Dict) -> Dict:  # 定义处理图片类型结果的具体方法
        """处理图片类型结果，清理 base64 数据和过长的字段"""  # 文档字符串：处理图片类型结果，清理 base64 数据和过长的字段
        cleaned_result = result.copy()  # 对结果字典进行浅拷贝以防修改原数据

        # 如果存在 image_url 字段，移除其中的 base64 编码数据
        if "image_url" in cleaned_result and isinstance(  # 检查字典中是否有 image_url 键，并且其值是一个字符串类型
            cleaned_result["image_url"], str
        ):
            # 检查 image_url 中是否包含 base64 数据标识
            if "data:image" in cleaned_result["image_url"]:  # 如果 image_url 字符串中包含 "data:image" 前缀
                original_image_url = cleaned_result["image_url"]  # 保存原始的 image_url 值
                cleaned_image_url = re.sub(self.base64_pattern, " ", original_image_url)  # 尝试使用正则表达式替换掉 image_url 中的 base64 数据
                if len(cleaned_image_url) == 0 or not cleaned_image_url.startswith(  # 检查清理后的 image_url 是否变为空，或者是否不再以 "http" 开头（说明这是一个纯 base64 图片，没有有效的网络 URL）
                    "http"
                ):
                    logger.debug(  # 打印调试日志，说明该图片 URL 被清理后失效
                        f"Removed base64 data from image_url and the cleaned_image_url is empty or not start with http, origin image_url: {result.get('image_url', 'unknown')}"
                    )
                    return {}  # 如果图片 URL 无效，直接返回空字典，表示废弃这条图片搜索结果
                cleaned_result["image_url"] = cleaned_image_url  # 如果清理后 URL 仍有效（极少见情况，通常要么是 http 要么是 data:image），更新字典
                logger.debug(  # 打印调试日志，记录 image_url 中的 base64 数据被成功移除
                    f"Removed base64 data from image_url: {result.get('image_url', 'unknown')}"
                )

        # 截断非常长的图片描述字段
        if "image_description" in cleaned_result and isinstance(  # 检查是否存在 image_description 字段，并且它是一个字符串
            cleaned_result["image_description"], str
        ):
            if (
                self.max_content_length_per_page  # 检查是否配置了最大截断长度
                and len(cleaned_result["image_description"])  # 并且当前图片描述的长度
                > self.max_content_length_per_page  # 超过了配置的最大截断长度
            ):
                cleaned_result["image_description"] = (  # 对图片描述进行切片截断
                    cleaned_result["image_description"][
                        : self.max_content_length_per_page  # 截取从开头到最大长度限制的部分
                    ]
                    + "..."  # 在截断末尾添加省略号，表示内容未完
                )
                logger.info(  # 打印信息级别日志，记录截断操作
                    f"Truncated long image description from search result: {result.get('image_url', 'unknown')}"
                )

        return cleaned_result  # 返回处理好的图片结果字典
