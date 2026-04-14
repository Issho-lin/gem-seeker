import os
import yaml
from typing import Dict, Any

def get_bool_env(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}


def get_str_env(name: str, default: str = "") -> str:
    val = os.getenv(name)
    return default if val is None else str(val).strip()


def get_int_env(name: str, default: int = 0) -> int:
    val = os.getenv(name)
    if val is None:
        return default
    try:
        return int(val.strip())
    except ValueError:
        print(f"Invalid integer value for {name}: {val}. Using default {default}.")
        return default


def replace_env_vars(value) -> str:  # 定义一个用于替换字符串中环境变量占位符的函数
    """Replace environment variables in string values."""  # 文档字符串：说明此函数用于替换字符串值中的环境变量
    if not isinstance(value, str):  # 防御性编程：检查传入的值是否为字符串类型
        return value  # 如果不是字符串（如整数、布尔值），直接原样返回，不作处理
    if value.startswith("$"):  # 判断字符串是否以 "$" 符号开头，以此识别环境变量占位符
        env_var = value[1:]  # 截取 "$" 之后的字符，获取实际的环境变量名称
        return os.getenv(env_var, env_var)  # 调用 os.getenv 获取环境变量的值，如果环境变量不存在，则返回原变量名作为降级(fallback)处理
    return value  # 如果字符串不以 "$" 开头，说明是普通字符串，直接原样返回

def process_dict(config: Dict[str, Any]) -> Dict[str, Any]:  # 定义一个用于递归处理配置字典的函数，返回处理后的字典
    """Recursively process dictionary to replace environment variables."""  # 文档字符串：递归处理字典，以替换所有的环境变量占位符
    if not config:  # 检查传入的字典是否为空或为 None
        return {}  # 如果为空，直接返回一个空字典，避免后续操作报错
    result = {}  # 初始化一个空字典，用于存储处理后的新键值对
    for key, value in config.items():  # 遍历配置字典中的每一个键值对
        if isinstance(value, dict):  # 判断当前值是否也是一个字典（即发生了字典嵌套）
            result[key] = process_dict(value)  # 如果是嵌套字典，递归调用 process_dict 处理内部字典
        elif isinstance(value, str):  # 如果当前值是一个字符串类型
            result[key] = replace_env_vars(value)  # 调用 replace_env_vars 函数替换其中可能的 "$" 环境变量占位符
        else:  # 如果当前值既不是字典也不是字符串（例如数字、列表等）
            result[key] = value  # 直接将该值赋给结果字典，不作任何修改
    return result  # 返回所有值均已处理完毕的完整结果字典


_config_cache: Dict[str, Dict[str, Any]] = {}  # 定义一个模块级的全局变量，用于缓存已加载的配置文件内容，避免频繁进行磁盘 I/O 读取

def load_yaml_config(file_path: str) -> Dict[str, Any]:  # 定义加载 YAML 配置文件的核心函数，接收文件路径并返回配置字典
    """加载并处理 YAML 配置文件。"""  # 文档字符串：说明函数功能，已在之前翻译为中文
    # 如果文件不存在，返回{}  # 原有注释：文件存在性检查的说明
    if not os.path.exists(file_path):  # 使用 os.path 检查指定的配置文件路径在磁盘上是否存在
        return {}  # 如果文件不存在，则静默返回空字典作为默认配置

    # 检查缓存中是否已存在配置  # 原有注释：缓存检查说明
    if file_path in _config_cache:  # 以文件路径作为键，检查是否已经在全局缓存字典中
        return _config_cache[file_path]  # 如果命中缓存，直接返回内存中解析好的字典，提升加载性能

    # 如果缓存中不存在，则加载并处理配置  # 原有注释：文件加载说明
    with open(file_path, "r") as f:  # 以只读模式("r")安全地打开配置文件，使用 with 语句确保文件句柄自动关闭
        config = yaml.safe_load(f)  # 使用 yaml.safe_load 解析文件内容，防止任意代码执行的风险（相比于 yaml.load）
    processed_config = process_dict(config)  # 将解析得到的原始配置字典传入 process_dict，递归替换其中的环境变量

    # 将处理后的配置存入缓存  # 原有注释：缓存写入说明
    _config_cache[file_path] = processed_config  # 以文件路径为键，将完全处理好的配置字典写入全局缓存
    return processed_config  # 返回最终可供应用程序使用的配置字典