
import json
import logging
import re
from typing import Any

import json_repair

logger = logging.getLogger(__name__)


def sanitize_args(args: Any) -> str:
    """
    对工具调用 (Tool Call) 的参数进行清洗转义，防止特殊字符引发解析或渲染问题。

    在处理 LLM 返回的 JSON 或工具调用参数时，大括号 {} 和中括号 []
    经常会与前端渲染框架（如 Vue/React）、模板引擎（如 Jinja2）或日志解析器发生语法冲突。
    此函数将这些敏感的括号字符替换为对应的 HTML 实体编码 (HTML Entities)。

    Args:
        args: 包含工具调用参数的原始字符串（或任意类型）

    Returns:
        str: 清洗并转义后的参数字符串。如果输入不是字符串，则返回空字符串进行防御。
    """
    # 防御性校验：如果传入的不是字符串（例如被提前反序列化成了 dict 或 None），
    # 直接返回空字符串，避免后续调用 .replace() 时引发 AttributeError 导致系统崩溃
    if not isinstance(args, str):
        return ""
    else:
        # 链式调用 replace，将特殊字符转义为 HTML 实体编码
        return (
            args.replace("[", "&#91;")
            .replace("]", "&#93;")
            .replace("{", "&#123;")
            .replace("}", "&#125;")
        )


def _extract_json_from_content(content: str) -> str:
    """
    从可能包含额外无用字符（如思考过程或 Markdown 代码块标识）的文本中提取合法的 JSON 字符串。
    
    实现一个微型状态机，逐个字符解析文本，
    尝试寻找最后一个导致括号 {} 或 [] 平衡闭合的合法位置，并在此处进行截断。
    这能有效解决大模型在输出 JSON 之后又“啰嗦”附加无关说明导致解析失败的问题。
    比如：
    当你给大模型一个 Prompt 比如： 请输出一个包含计划的 JSON，格式如 {"plan": "..."} 。
    你期望得到的回复是完美的：{"plan": "step 1"}
    但实际上，不同的模型（尤其是 DeepSeek-R1 这类推理模型，或者未经过严格格式微调的基础模型），经常会给出以下几种 非标准 回复：
    场景 1：加上了客套话和 Markdown 标记
    - 好的，没问题。以下是为您生成的计划：{"plan": "step 1"}，如果需要修改，请随时告诉我。
    场景 2：前缀包含思考过程
    - 用户想要一个计划，我需要输出 JSON。{"plan": "step 1"}
    如果你拿着上面这两种包含额外文本的字符串，直接扔给 Python 的内置库 json.loads(content) ，程序会立刻抛出 json.decoder.JSONDecodeError 异常，导致你的整个 Agent 工作流崩溃。
    
    Args:
        content: 可能包含合法 JSON 及冗余字符的原始字符串
        
    Returns:
        str: 提取出的有效 JSON 字符串；如果提取失败则返回原字符串
    """
    content = content.strip()
    
    # 尝试寻找一个完整的 JSON 对象或数组
    # 目标是找到可能构成合法 JSON 的最后一个右括号 (closing brace/bracket)
    
    # 初始化状态机的各个计数器与布尔标志位
    brace_count = 0          # 大括号 {} 的嵌套层级
    bracket_count = 0        # 中括号 [] 的嵌套层级
    seen_opening_brace = False     # 是否遇到过左大括号 '{'
    seen_opening_bracket = False   # 是否遇到过左中括号 '['
    in_string = False        # 当前游标是否正处于双引号字符串 ("...") 内部
    escape_next = False      # 下一个字符是否被反斜杠 (\) 转义
    last_valid_end = -1      # 记录最后一个合法的闭合括号在原字符串中的索引位置
    
    # 逐个字符遍历整个字符串内容
    for i, char in enumerate(content):
        # 1. 转义字符处理分支
        if escape_next:
            # 如果上一个字符是反斜杠，那么当前字符无论是引号还是括号都不具备语法含义
            # 直接跳过，并将转义标志复位
            escape_next = False
            continue
        
        # 2. 识别转义前缀
        if char == '\\':
            # 遇到反斜杠，将转义标志置为 True，作用于下一个字符
            escape_next = True
            continue
        
        # 3. 字符串边界处理分支
        if char == '"' and not escape_next:
            # 遇到非转义的双引号，触发状态翻转：
            # 如果当前在字符串外，则进入字符串内部；如果已在内部，则跳出字符串
            in_string = not in_string
            continue
        
        # 4. 字符串内容忽略分支
        if in_string:
            # 只要游标正处于 JSON 的双引号字符串内部，
            # 其中出现的任何 {} 或 [] 都不应被视为结构标识，直接跳过
            continue
        
        # 5. 结构解析分支（仅在非字符串内部生效）
        if char == '{':
            brace_count += 1
            seen_opening_brace = True
        elif char == '}':
            brace_count -= 1
            # 只有当且仅当：
            # a) 之前遇到过左大括号 (排除非法开头的异常情况)
            # b) 当前大括号计数归零 (说明所有的嵌套对象已完全闭合)
            # 此时才将该位置标记为一个可能的合法结束点
            if brace_count == 0 and seen_opening_brace:
                last_valid_end = i
        elif char == '[':
            bracket_count += 1
            seen_opening_bracket = True
        elif char == ']':
            bracket_count -= 1
            # 只有当且仅当：
            # a) 之前遇到过左中括号
            # b) 当前中括号计数归零 (说明所有的嵌套数组已完全闭合)
            # 此时才将该位置标记为一个可能的合法结束点
            if bracket_count == 0 and seen_opening_bracket:
                last_valid_end = i
    
    # 如果找到了至少一个合法的闭合点
    if last_valid_end > 0:
        # 对原始字符串进行切片截断 (截取到闭合括号的位置)
        truncated = content[:last_valid_end + 1]
        # 如果截断后的字符串与原字符串不同，说明成功移除了尾部的“冗余噪音”
        if truncated != content:
            logger.debug(f"Truncated content from {len(content)} to {len(truncated)} chars")
        return truncated
    
    # 兜底降级策略：如果没有找到合法的闭合点，原样返回，交由外层的 try-catch 继续处理
    return content


def repair_json_output(content: str) -> str:
    """
    修复并规范化 LLM 输出的非标准或损坏的 JSON 字符串。

    作为大模型输出解析的终极防线，它主要处理以下三种复杂场景：
    1. 冗余字符：JSON 结构前后附加了自然语言解释或 Markdown 标记。
    2. 结构不完整：大模型由于 Token 限制被截断，导致右括号缺失。
    3. 格式畸形：量化模型 (Quantized Models) 偶尔输出的非法逗号、缺失引号等语法错误。
    
    Args:
        content (str): 可能包含 JSON 结构但存在语法错误的原始字符串

    Returns:
        str: 修复并重新格式化后的纯净 JSON 字符串；如果彻底无法修复，则退回原始输入
    """
    content = content.strip()
    
    # 防御性校验：如果输入为空字符串，直接返回，避免后续处理引发异常
    if not content:
        return content

    # 第一道防线 (我们之前分析过的函数)：
    # 尝试剥离前后可能存在的 Markdown 标记或自然语言噪音，提取核心的 {} 或 [] 块
    content = _extract_json_from_content(content)

    try:
        # 第二道防线：使用第三方的 json_repair 库进行深度语法修复
        # 这个库非常强大，能自动补全缺失的括号、引号，修复多余的逗号等常见 LLM 幻觉问题
        repaired_content = json_repair.loads(content)
        
        # 结果校验：我们期望 LLM 返回的是结构化的字典 (对象) 或列表 (数组)。
        # 如果 repair 之后变成了一个基础类型 (如单纯的字符串或数字)，说明模型压根没按指令输出 JSON 结构，
        # 此时修复失去了意义，记录警告并返回原始字符串供上层逻辑（如重试机制）处理。
        if not isinstance(repaired_content, dict) and not isinstance(repaired_content, list):
            logger.warning("Repaired content is not a valid JSON object or array.")
            return content
            
        # 规范化输出：将修复并转换为 Python 字典/列表的对象，重新序列化为标准的 JSON 字符串。
        # ensure_ascii=False 确保中文字符不被转义为 \uXXXX，提高可读性
        content = json.dumps(repaired_content, ensure_ascii=False)
    except Exception as e:
        # 兜底降级：如果连 json_repair 都无法挽救（例如彻头彻尾的乱码），
        # 捕获异常，打印调试日志，并将“烂摊子”原样抛回给调用方
        logger.debug(f"JSON repair failed: {e}")

    return content


def sanitize_tool_response(content: str, max_length: int = 50000) -> str:
    """
    清洗并裁剪工具调用 (Tool Call) 的返回结果，防止非法字符和超长文本破坏工作流。
    
    这个函数主要负责四件事（防御性编程流水线）：
    1. 去除首尾的空白字符。
    2. 如果返回结果看起来像 JSON，尝试提取合法的核心结构，剔除尾部的无关噪音。
    3. 强制截断超长的响应内容，防止引发 LLM 的 Token 溢出 (Context Window Overflow)。
    4. 使用正则清理某些量化模型 (Quantized Models) 可能会产生的不可见控制字符 (乱码)。
    
    Args:
        content: 工具执行后返回的原始内容
        max_length: 允许的最大字符长度 (默认 50000，约等于一篇文章的长度)
        
    Returns:
        str: 清洗且安全截断后的内容字符串
    """
    # 1. 判空处理：如果内容为空，直接返回
    if not content:
        return content
    
    content = content.strip()
    
    # 2. 噪音剥离：如果返回内容以大括号或中括号开头，说明工具返回的极大概率是一个 JSON
    # 此时调用状态机函数，尝试提取合法的 JSON 块，砍掉可能附带的日志或自然语言后缀
    if content.startswith('{') or content.startswith('['):
        content = _extract_json_from_content(content)
    
    # 3. 长度截断 (防止 Token 溢出)：
    # 当工具（比如网页搜索、文件读取）返回了巨量数据时，如果原样塞给 LLM，
    # 极易导致超出模型的 Context Window 限制，引发 API 报错。
    if len(content) > max_length:
        logger.warning(f"Tool response truncated from {len(content)} to {max_length} chars")
        # 截断到指定长度，去掉尾部可能的残缺空白，并加上省略号提示模型内容已截断
        content = content[:max_length].rstrip() + "..."
    
    # 4. 乱码清理 (防范量化模型幻觉)：
    # 量化模型 (如 4-bit/8-bit 压缩模型) 在推理时偶尔会出现输出损坏 (Output Corruption)，
    # 产生一些人类不可见、但会导致 JSON 解析器或终端渲染崩溃的 ASCII 控制字符。
    # 这里通过正则表达式匹配 \x00-\x1F (除换行 \n \r 外) 和 \x7F-\x9F 范围内的非法字符。
    garbage_patterns = [
        r'[\x00-\x08\x0B-\x0C\x0E-\x1F\x7F-\x9F]',  # Control characters
    ]
    
    for pattern in garbage_patterns:
        # 将匹配到的乱码字符直接替换为空字符串 (即彻底删除)
        content = re.sub(pattern, '', content)
    
    return content
