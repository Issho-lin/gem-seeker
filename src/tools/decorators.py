import logging
from typing import Type, TypeVar, Any

T = TypeVar("T")

logger = logging.getLogger(__name__)

class LoggedToolMixin:
    """一个混入类（Mixin），专门用于为任何工具动态添加日志记录功能。"""

    def _log_operation(self, method_name: str, *args: Any, **kwargs: Any) -> None:
        """这是一个内部辅助方法，用于统一格式化并记录工具被调用时的参数信息。"""
        # 获取当前实例的类名，并把 "Logged" 前缀去掉，还原出真实工具的名称（如 LoggedWebSearchTool -> WebSearchTool）
        tool_name = self.__class__.__name__.replace("Logged", "")
        
        # 将位置参数（args）和关键字参数（kwargs）拼接成一个字符串
        # 1. *(str(arg) for arg in args) : 将位置参数全部转为字符串并解包
        # 2. *(f"{k}={v}" for k, v in kwargs.items()) : 将关键字参数转为 'key=value' 格式并解包
        # 最后用逗号和空格 ", " 将它们连接起来
        params = ", ".join(
            [*(str(arg) for arg in args), *(f"{k}={v}" for k, v in kwargs.items())]
        )
        
        # 使用 logger 记录一条 DEBUG 级别的日志，指明哪个工具的哪个方法被调用了，以及传入了什么参数
        logger.debug(f"Tool {tool_name}.{method_name} called with parameters: {params}")

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        """重写（拦截）工具的核心执行方法 _run，在执行前后注入日志逻辑。"""
        
        # 1. 拦截：在工具实际执行之前，先调用辅助方法记录输入参数
        self._log_operation("_run", *args, **kwargs)
        
        # 2. 委托：使用 super()._run 沿着 MRO（方法解析顺序）调用下一个类的 _run 方法
        # 也就是真正去执行原本那个工具（如 WebSearchTool）的核心逻辑，并获取返回值
        result = super()._run(*args, **kwargs)
        
        # 3. 拦截：在工具成功执行之后，记录工具返回的结果
        # 同样去掉了类名中的 "Logged" 前缀以保持日志整洁
        logger.debug(
            f"Tool {self.__class__.__name__.replace('Logged', '')} returned: {result}"
        )
        
        # 将原工具的执行结果原封不动地返回给调用方（大模型智能体）
        return result


def create_logged_tool(base_tool_class: Type[T]) -> Type[T]:
    """
    这是一个工厂函数，用于动态创建一个带有日志记录功能的新工具类。
    
    Args:
        base_tool_class: 原始的工具类（如 WebSearchTool），需要被注入日志功能
        
    Returns:
        返回一个新的类，该类通过多重继承，同时继承了 LoggedToolMixin 和原始的 base_tool_class
    """

    # 在函数内部动态定义一个新的类 `LoggedTool`
    # 它使用了 Python 的多重继承（Multiple Inheritance）：
    # 1. 继承 LoggedToolMixin（通常提供重写的 _run/_arun 方法，用于拦截并记录日志）
    # 2. 继承 base_tool_class（保留原工具的所有核心逻辑和属性）
    # 注意：在 Python 的 MRO（方法解析顺序）中，左边的父类优先级更高
    # 因此，当调用 run/arun 时，会优先执行 LoggedToolMixin 中的拦截器逻辑
    class LoggedTool(LoggedToolMixin, base_tool_class):
        pass

    # 为了便于调试和避免类名冲突，给这个动态创建的新类设置一个更具描述性的名字
    # 例如：如果传入的是 `CalculatorTool`，新类的名字将被动态修改为 `LoggedCalculatorTool`
    LoggedTool.__name__ = f"Logged{base_tool_class.__name__}"

    return LoggedTool