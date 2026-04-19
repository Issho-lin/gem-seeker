
import logging
import os
from typing import Annotated, Optional

from langchain_core.tools import tool
from langchain_experimental.utilities import PythonREPL

from .decorators import log_io


def _is_python_repl_enabled() -> bool:
    """判断是否启用 Python REPL 工具（通过环境变量开关控制）。"""
    # 读取环境变量 ENABLE_PYTHON_REPL；若未配置则默认使用 "false"（即关闭）。
    env_enabled = os.getenv("ENABLE_PYTHON_REPL", "false").lower()
    # 兼容多种常见“开启”写法；命中任意一个即视为启用。
    if env_enabled in ("true", "1", "yes", "on"):
        return True
    # 其余值统一视为未启用。
    return False


# 初始化 REPL 实例与模块级日志器：
# - 当开关开启时创建 PythonREPL；
# - 当开关关闭时置为 None，避免误执行。
repl: Optional[PythonREPL] = PythonREPL() if _is_python_repl_enabled() else None
logger = logging.getLogger(__name__)

# 把“执行一段 Python 代码”的能力暴露成一个可被 Agent 调用的工具 。
@tool
@log_io
def python_repl_tool(
    code: Annotated[
        str, "The python code to execute to do further analysis or calculation."
    ],
):
    """Use this to execute python code and do data analysis or calculation. If you want to see the output of a value,
    you should print it out with `print(...)`. This is visible to the user."""
    # """
    # 使用该工具执行 Python 代码，用于数据分析或计算任务。

    # 说明：
    # - 若希望某个变量值在返回结果中可见，需要在代码中显式使用 `print(...)` 输出。
    # - 工具返回给用户的内容来自代码执行结果（含标准输出文本）。
    # """

    # 第一步：先检查工具开关；若未启用则直接返回，避免继续执行代码。
    if not _is_python_repl_enabled():
        error_msg = "Python REPL tool is disabled. Please enable it in environment configuration."
        logger.warning(error_msg)
        return f"Tool disabled: {error_msg}"

    # 预留的输入类型校验逻辑（当前注释状态）：
    # 目标是防御非字符串输入，给出结构化错误信息。
    # if not isinstance(code, str):
    #     error_msg = f"Invalid input: code must be a string, got {type(code)}"
    #     logger.error(error_msg)
    #     return f"Error executing code:\n```python\n{code}\n```\nError: {error_msg}"

    # 第二步：记录开始执行日志，便于排查耗时与失败阶段。
    logger.info("Executing Python code")
    try:
        # 通过 PythonREPL 执行用户传入的代码字符串。
        result = repl.run(code)
        # 第三步：基于关键字做一次轻量错误识别（覆盖部分“未抛异常但返回错误文本”的场景）。
        if isinstance(result, str) and ("Error" in result or "Exception" in result):
            logger.error(result)
            return f"Error executing code:\n```python\n{code}\n```\nError: {result}"
        # 执行成功则记录成功日志。
        logger.info("Code execution successful")
    except BaseException as e:
        # 捕获执行过程中抛出的异常，统一转换为可读错误返回。
        error_msg = repr(e)
        logger.error(error_msg)
        return f"Error executing code:\n```python\n{code}\n```\nError: {error_msg}"

    # 第四步：将成功结果封装为统一格式，方便上游展示与追踪。
    result_str = f"Successfully executed:\n```python\n{code}\n```\nStdout: {result}"
    # 返回最终文本结果给调用方（Agent/工作流节点）。
    return result_str
