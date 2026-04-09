import logging
from src.config.loader import get_str_env, get_int_env

logger = logging.getLogger(__name__)


def get_recursion_limit(default: int = 25) -> int:
    """
    从环境变量中获取递归限制，如果没有设置或无效则使用默认值。

    Args:
        default: 如果环境变量未设置或无效时的默认递归限制。

    Returns:
        int: 要使用的递归限制。
    """
    # 以字符串形式获取环境变量 "AGENT_RECURSION_LIMIT" 的值，如果不存在则使用转换为字符串的 default 值
    env_value_str = get_str_env("AGENT_RECURSION_LIMIT", str(default))
    
    # 以整数形式获取环境变量 "AGENT_RECURSION_LIMIT" 的值，如果不存在或无法转换则使用 default 值
    parsed_limit = get_int_env("AGENT_RECURSION_LIMIT", default)

    # 如果解析出的限制值大于 0（有效限制）
    if parsed_limit > 0:
        # 记录一条 info 级别的日志，说明递归限制已被设置为何值
        logger.info(f"Recursion limit set to: {parsed_limit}")
        # 返回这个有效的限制值
        return parsed_limit
    else:
        # 否则（小于等于 0），记录一条 warning 级别的警告日志
        logger.warning(
            # 说明环境变量中读取到的值是非正数（无效的）
            f"AGENT_RECURSION_LIMIT value '{env_value_str}' (parsed as {parsed_limit}) is not positive. "
            # 说明将退回到使用默认值
            f"Using default value {default}."
        )
        # 返回默认的限制值
        return default