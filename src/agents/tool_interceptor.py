
import json
import logging
from typing import Any, List, Optional

from langchain_core.tools import BaseTool
from langgraph.types import interrupt

from src.utils.log_sanitizer import (
    sanitize_feedback,
    sanitize_log_input,
    sanitize_tool_name,
)

logger = logging.getLogger(__name__)


class ToolInterceptor:
    """工具调用拦截器：按配置在指定工具执行前触发人工中断确认。"""

    def __init__(self, interrupt_before_tools: Optional[List[str]] = None):
        """使用“执行前需中断确认”的工具名列表初始化拦截器。

        Args:
            interrupt_before_tools: 需要在执行前触发中断的工具名称列表。
                                    如果为 None 或空列表，则不触发中断。
        """
        # 若调用方未提供列表，则使用空列表，避免后续出现 None 判断分支
        self.interrupt_before_tools = interrupt_before_tools or []
        # 记录当前拦截配置，便于排查为什么某工具会/不会被拦截
        logger.info(
            f"ToolInterceptor initialized with interrupt_before_tools: {self.interrupt_before_tools}"
        )

    def should_interrupt(self, tool_name: str) -> bool:
        """判断当前工具在执行前是否需要触发中断确认。

        Args:
            tool_name: 正在被调用的工具名

        Returns:
            bool: 若应触发中断则返回 True，否则返回 False
        """
        # 核心规则：工具名在配置名单中即触发中断
        should_interrupt = tool_name in self.interrupt_before_tools
        # 命中时记录信息日志
        if should_interrupt:
            logger.info(f"Tool '{tool_name}' marked for interrupt")
        # 返回最终判断结果
        return should_interrupt

    @staticmethod
    def _format_tool_input(tool_input: Any) -> str:
        """将工具输入格式化为适合在中断提示中展示的字符串。

        优先尝试转为 JSON 提升可读性，失败时回退为字符串表示。

        Args:
            tool_input: 工具调用输入参数

        Returns:
            str: 格式化后的输入文本
        """
        # None 输入直接给出占位提示，避免展示为 "None" 不直观
        if tool_input is None:
            return "No input"

        # 第一优先级：尽量按 JSON 序列化，便于人工审批时阅读结构化参数
        try:
            # dict/list/tuple 这类结构化对象，优先以美化 JSON 输出
            if isinstance(tool_input, (dict, list, tuple)):
                return json.dumps(tool_input, indent=2, default=str)
            # 已经是字符串则原样返回，避免二次包裹引号
            elif isinstance(tool_input, str):
                return tool_input
            else:
                # 其他未知类型统一走 str()，作为稳妥兜底
                return str(tool_input)
        except (TypeError, ValueError):
            # JSON 序列化失败时兜底转字符串，确保函数不会因格式化抛错
            return str(tool_input)

    @staticmethod
    def wrap_tool(
        tool: BaseTool, interceptor: "ToolInterceptor"
    ) -> BaseTool:
        """为工具创建包装器并注入中断确认逻辑。

        Args:
            tool: 待包装的工具实例
            interceptor: 拦截器实例

        Returns:
            BaseTool: 注入拦截能力后的工具实例
        """
        # 保存原始执行函数，后续审批通过后仍需调用它
        original_func = tool.func
        # 清洗工具名用于日志，防止控制字符污染日志输出
        safe_tool_name = sanitize_tool_name(tool.name)
        # 记录即将包装该工具
        logger.debug(f"Wrapping tool '{safe_tool_name}' with interrupt capability")

        def intercepted_func(*args: Any, **kwargs: Any) -> Any:
            """执行带中断检查的工具调用。"""
            # 读取当前真实工具名
            tool_name = tool.name
            # 生成日志安全版本的工具名
            safe_tool_name_local = sanitize_tool_name(tool_name)
            # 记录进入拦截执行流程
            logger.debug(f"[ToolInterceptor] Executing tool: {safe_tool_name_local}")
            
            # 取出本次工具输入：优先位置参数第一个，否则使用关键字参数字典
            tool_input = args[0] if args else kwargs
            # 将输入格式化为可展示文本（供中断提示与日志使用）
            tool_input_repr = ToolInterceptor._format_tool_input(tool_input)
            # 对日志中的输入做长度与内容清洗，避免敏感信息/超长日志
            safe_tool_input = sanitize_log_input(tool_input_repr, max_length=100)
            # 输出安全化后的输入日志
            logger.debug(f"[ToolInterceptor] Tool input: {safe_tool_input}")

            # 判断该工具是否需要在执行前中断确认
            should_interrupt = interceptor.should_interrupt(tool_name)
            # 记录本次判定结果
            logger.debug(f"[ToolInterceptor] should_interrupt={should_interrupt} for tool '{safe_tool_name_local}'")
            
            # 若命中拦截名单，则进入人工审批流程
            if should_interrupt:
                # 记录将触发中断
                logger.info(
                    f"[ToolInterceptor] Interrupting before tool '{safe_tool_name_local}'"
                )
                # 记录中断提示摘要
                logger.debug(
                    f"[ToolInterceptor] Interrupt message: About to execute tool '{safe_tool_name_local}' with input: {safe_tool_input}..."
                )
                
                # 触发 LangGraph interrupt，等待用户反馈（批准/拒绝）
                try:
                    # 将工具名和完整输入展示给用户做审批
                    feedback = interrupt(
                        f"About to execute tool: '{tool_name}'\n\nInput:\n{tool_input_repr}\n\nApprove execution?"
                    )
                    # 对反馈文本做日志安全清洗
                    safe_feedback = sanitize_feedback(feedback)
                    # 输出安全化后的反馈（超长时截断）
                    logger.debug(f"[ToolInterceptor] Interrupt returned with feedback: {f'{safe_feedback[:100]}...' if safe_feedback and len(safe_feedback) > 100 else safe_feedback if safe_feedback else 'None'}")
                except Exception as e:
                    # 中断流程出现异常时记录并继续抛出，交由上层处理
                    logger.error(f"[ToolInterceptor] Error during interrupt: {str(e)}")
                    raise

                # 记录即将解析审批结果
                logger.debug(f"[ToolInterceptor] Processing feedback approval for '{safe_tool_name_local}'")
                
                # 解析用户反馈是否表示“同意执行”
                is_approved = ToolInterceptor._parse_approval(feedback)
                # 记录审批布尔结果
                logger.info(f"[ToolInterceptor] Tool '{safe_tool_name_local}' approval decision: {is_approved}")
                
                # 若未通过审批，直接返回拒绝结果，不调用原工具
                if not is_approved:
                    logger.warning(f"[ToolInterceptor] User rejected execution of tool '{safe_tool_name_local}'")
                    return {
                        # 错误信息：明确说明是用户拒绝而非工具执行异常
                        "error": f"Tool execution rejected by user",
                        # 回传被拒绝的工具名，便于上游判断
                        "tool": tool_name,
                        # 状态字段：显式标记为 rejected
                        "status": "rejected",
                    }

                # 审批通过，继续执行原始工具函数
                logger.info(f"[ToolInterceptor] User approved execution of tool '{safe_tool_name_local}', proceeding")

            # 审批通过或无需审批时，执行原始工具逻辑
            try:
                # 记录即将调用原函数
                logger.debug(f"[ToolInterceptor] Calling original function for tool '{safe_tool_name_local}'")
                # 调用原工具函数并获取结果
                result = original_func(*args, **kwargs)
                # 记录执行成功
                logger.info(f"[ToolInterceptor] Tool '{safe_tool_name_local}' execution completed successfully")
                # 统计结果字符串长度，便于观察返回规模
                result_len = len(str(result))
                # 输出结果长度日志
                logger.debug(f"[ToolInterceptor] Tool result length: {result_len}")
                # 返回工具执行结果给上游
                return result
            except Exception as e:
                # 原工具执行失败时记录异常并向上抛出
                logger.error(f"[ToolInterceptor] Error executing tool '{safe_tool_name_local}': {str(e)}")
                raise

        # 将工具的 func 替换为拦截函数
        # 这里用 object.__setattr__ 绕过 Pydantic 对模型字段赋值的限制
        logger.debug(f"Attaching intercepted function to tool '{safe_tool_name}'")
        object.__setattr__(tool, "func", intercepted_func)

        # 若工具实现了 _run，同步替换，保证不同调用入口都能触发拦截
        if hasattr(tool, '_run'):
            logger.debug(f"Also wrapping _run method for tool '{safe_tool_name}'")
            # 覆盖 _run，避免仅替换 func 时出现拦截失效
            object.__setattr__(tool, "_run", intercepted_func)

        # 返回已完成包装的工具
        return tool

    @staticmethod
    def _parse_approval(feedback: str) -> bool:
        """解析用户反馈文本，判断是否批准工具执行。

        Args:
            feedback: 用户反馈原文

        Returns:
            bool: 表示批准返回 True，否则返回 False
        """
        # 空反馈按拒绝处理，避免“无确认即执行”
        if not feedback:
            logger.warning("Empty feedback received, treating as rejection")
            return False

        # 统一转小写并去除首尾空白，便于关键词匹配
        feedback_lower = feedback.lower().strip()

        # 批准关键词白名单（命中任意一个即视为批准）
        approval_keywords = [
            "approved",
            "approve",
            "yes",
            "proceed",
            "continue",
            "ok",
            "okay",
            "accepted",
            "accept",
            "[approved]",
        ]

        # 逐个匹配关键词
        for keyword in approval_keywords:
            # 命中批准关键词则立即返回 True
            if keyword in feedback_lower:
                return True

        # 未命中任何批准关键词时默认拒绝（安全优先）
        logger.warning(
            f"No approval keywords found in feedback: {feedback}. Treating as rejection."
        )
        return False


def wrap_tools_with_interceptor(
    tools: List[BaseTool], interrupt_before_tools: Optional[List[str]] = None
) -> List[BaseTool]:
    """批量为工具列表注入“执行前中断确认”能力。

    Args:
        tools: 需要包装的工具列表
        interrupt_before_tools: 需要在执行前触发中断确认的工具名列表

    Returns:
        List[BaseTool]: 包装后的工具列表（若某项包装失败则保留原工具）
    """
    # 若未配置任何需要中断的工具，直接返回原列表，避免不必要开销
    if not interrupt_before_tools:
        logger.debug("No tool interrupts configured, returning tools as-is")
        return tools

    # 记录本次批量包装任务的规模与目标工具名单
    logger.info(
        f"Wrapping {len(tools)} tools with interrupt logic for: {interrupt_before_tools}"
    )
    # 创建共享拦截器实例，复用同一份中断配置
    interceptor = ToolInterceptor(interrupt_before_tools)

    # 存放最终输出的工具列表（成功包装或失败回退后的结果）
    wrapped_tools = []
    # 逐个工具尝试注入拦截能力
    for tool in tools:
        try:
            # 调用单工具包装方法进行函数替换
            wrapped_tool = ToolInterceptor.wrap_tool(tool, interceptor)
            # 包装成功则加入结果列表
            wrapped_tools.append(wrapped_tool)
            logger.debug(f"Wrapped tool: {tool.name}")
        except Exception as e:
            # 单个工具包装失败只记录错误，不中断整批流程
            logger.error(f"Failed to wrap tool {tool.name}: {str(e)}")
            # 失败回退：保留原工具，保证工具集可继续使用
            wrapped_tools.append(tool)

    # 记录批量包装结束状态
    logger.info(f"Successfully wrapped {len(wrapped_tools)} tools")
    # 返回最终工具列表
    return wrapped_tools
