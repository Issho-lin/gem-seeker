
import re
from urllib.parse import urljoin

from markdownify import markdownify as md


class Article:
    """
    表示一次网页抓取后的标准化文章对象，负责在“原始 HTML”与“LLM 可消费消息”之间做转换。

    工作流程：
    1. 初始化阶段保存标题与 HTML 正文（URL 在外部赋值后用于资源补全）。
    2. `to_markdown()` 将 HTML 转为 Markdown，并在内容为空时提供兜底文本。
    3. `to_message()` 基于 Markdown 拆分文本块与图片块，将相对图片地址补全为绝对 URL，
       最终返回稳定的多模态消息列表（始终保证非空）。
    """
    # 原始页面 URL（用于把 Markdown 中的相对图片路径补全为绝对路径）
    url: str

    def __init__(self, title: str, html_content: str):
        # 页面标题（通常来自正文提取器）
        self.title = title
        # 页面 HTML 正文（或兜底内容）
        self.html_content = html_content

    def to_markdown(self, including_title: bool = True) -> str:
        # 统一输出为 Markdown，便于后续 LLM 消费
        markdown = ""
        if including_title:
            # 可选地把标题注入为一级标题，增强上下文可读性
            markdown += f"# {self.title}\n\n"
        
        # 防御性兜底：若正文为空，返回占位文本，避免下游拿到空串
        if self.html_content is None or not str(self.html_content).strip():
            markdown += "*No content available*\n"
        else:
            # 将 HTML 转为 Markdown，降低后续处理复杂度
            markdown += md(self.html_content)
        
        return markdown

    def to_message(self) -> list[dict]:
        # 匹配 Markdown 图片语法：![alt](url)
        image_pattern = r"!\[.*?\]\((.*?)\)"

        # 目标输出：多模态消息片段列表（文本块 + 图片块）
        content: list[dict[str, str]] = []
        # 基于统一 Markdown 结果再做二次结构化，避免重复转换逻辑
        markdown = self.to_markdown()
        
        # 二次兜底：Markdown 为空时，返回可用文本消息
        if not markdown or not markdown.strip():
            return [{"type": "text", "text": "No content available"}]
        
        # 使用带捕获组的 split：奇数位是图片 URL，偶数位是文本
        parts = re.split(image_pattern, markdown)

        for i, part in enumerate(parts):
            if i % 2 == 1:
                # 将相对图片路径基于页面 URL 解析为绝对地址
                image_url = urljoin(self.url, part.strip())
                content.append({"type": "image_url", "image_url": {"url": image_url}})
            else:
                # 过滤空白文本，减少无意义消息片段
                text_part = part.strip()
                if text_part:
                    content.append({"type": "text", "text": text_part})

        # 最终兜底：确保函数始终返回非空消息数组
        if not content:
            content = [{"type": "text", "text": "No content available"}]
        
        return content
