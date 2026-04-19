import os
import logging
import httpx

from pathlib import Path
from typing import Dict, Any

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_deepseek import ChatDeepSeek

from src.llms.providers.dashscope import ChatDashscope
from src.config.agents import LLMType
from src.config.loader import load_yaml_config
from src.llms.config import ALLOWED_LLM_CONFIG_KEYS, get_model_token_limit_defaults

logger = logging.getLogger(__name__)

_llm_cache: dict[LLMType, BaseChatModel] = {}

def _get_config_file_path() -> str:
    """获取配置文件路径"""
    return str((Path(__file__).parent.parent.parent / "conf.yaml").resolve())


def _get_llm_type_config_keys() -> dict[str, str]:
    """获取LLM类型到配置键的映射"""
    return {
        "reasoning": "REASONING_MODEL",
        "basic": "BASIC_MODEL",
        "vision": "VISION_MODEL",
        "code": "CODE_MODEL",
    }


def _get_env_llm_conf(llm_type: str) -> Dict[str, Any]:
    """
    从环境变量中获取大语言模型 (LLM) 的配置。
    环境变量应遵循以下格式：{LLM_TYPE}__{KEY}
    例如：BASIC_MODEL__api_key, BASIC_MODEL__base_url
    """
    prefix = f"{llm_type.upper()}_MODEL__"
    conf = {}
    for key, value in os.environ.items():
        if key.startswith(prefix):
            # 剥离环境变量的前缀，并将剩余的真实键名提取出来并转换为小写 。
            conf_key = key[len(prefix) :].lower()
            conf[conf_key] = value
    return conf


def _create_llm_use_conf(llm_type: LLMType, conf: Dict[str, Any]) -> BaseChatModel:
    """使用配置字典实例化对应的大语言模型 (LLM) 客户端。"""
    # 获取系统中定义的 LLM 类型与配置键名的映射关系 (例如 basic -> llm, reasoning -> reasoning_llm)
    llm_type_config_keys = _get_llm_type_config_keys()
    # 根据传入的 llm_type，查找其在配置文件中对应的顶级键名
    config_key = llm_type_config_keys.get(llm_type)

    # 防御性校验：如果传入的类型未注册，抛出异常，防止无效实例化
    if not config_key:
        raise ValueError(f"Unknown LLM type: {llm_type}")

    # 安全地从全局配置字典中提取特定模型的配置，如果不存在则返回空字典
    llm_conf = conf.get(config_key, {})
    # 防御性校验：确保提取到的配置是字典类型，防止因 YAML 格式错误导致后续操作崩溃
    if not isinstance(llm_conf, dict):
        raise ValueError(f"Invalid LLM configuration for {llm_type}: {llm_conf}")

    # 获取特定于当前大模型的环境变量配置 (作为动态覆盖层)
    env_conf = _get_env_llm_conf(llm_type)

    # 优先级合并：将 YAML 配置与环境变量合并。后者会覆盖前者 (类似于 JS 的 { ...llm_conf, ...env_conf })
    merged_conf = {**llm_conf, **env_conf}

    # 白名单防御机制 (Issue #411)：过滤掉所有非 LLM 客户端初始化所需的参数，防止传给 LangChain 底层 Pydantic 模型时抛出验证错误
    # 首先，构建全小写的白名单集合，提升后续查找效率 (O(1))
    allowed_keys_lower = {k.lower() for k in ALLOWED_LLM_CONFIG_KEYS}
    # 筛选出当前配置中不在白名单内的“非法”参数
    unexpected_keys = [key for key in merged_conf.keys() if key.lower() not in allowed_keys_lower]
    # 遍历非法参数列表
    for key in unexpected_keys:
        # 将非法参数从最终配置中剥离 (pop)
        removed_value = merged_conf.pop(key)
        # 记录警告日志，提示用户检查 conf.yaml 配置是否错位
        logger.warning(
            f"Removed unexpected LLM configuration key '{key}'. "
            f"This key is not a valid LLM parameter and may have been placed in the wrong section of conf.yaml. "
            f"Valid LLM config keys include: model, api_key, base_url, max_retries, temperature, etc."
        )

    # 移除 token_limit，因为它是应用层用于流控的参数，并不是传给 LLM 客户端的初始化参数
    if "token_limit" in merged_conf:
        merged_conf.pop("token_limit")

    # 防御性校验：经过过滤后，如果配置为空，说明完全没有有效参数，无法实例化
    if not merged_conf:
        raise ValueError(f"No configuration found for LLM type: {llm_type}")

    # 默认值注入：如果没有设置最大重试次数，则默认设置为 3，以应对常见的 API 限流 (Rate Limit 429) 或网络波动
    if "max_retries" not in merged_conf:
        merged_conf["max_retries"] = 3

    # 提取 SSL 验证标志，默认开启。使用 pop 提取的同时从字典中移除，避免作为多余参数传给 LangChain
    verify_ssl = merged_conf.pop("verify_ssl", True)

    # 应对内网环境或自签证书场景：如果禁用了 SSL 验证，则手动实例化 httpx 客户端并注入
    if not verify_ssl:
        # 创建同步请求客户端，关闭 SSL 验证
        http_client = httpx.Client(verify=False)
        # 创建异步请求客户端，关闭 SSL 验证
        http_async_client = httpx.AsyncClient(verify=False)
        # 将这两个客户端注入配置，LangChain 底层检测到后会优先使用它们进行网络请求
        merged_conf["http_client"] = http_client
        merged_conf["http_async_client"] = http_async_client

    # 提取平台标识并转小写，用于进行不同模型提供商的差异化路由
    platform = merged_conf.get("platform", "").lower()
    # 兼容两种常见的 Google 平台命名风格
    is_google_aistudio = platform == "google_aistudio" or platform == "google-aistudio"

    # ========= 下方开始进行不同模型供应商 (Provider) 的适配器 (Adapter) 路由 =========

    if is_google_aistudio:
        # 针对 Google AI Studio (Gemini) 平台的特定处理
        # 浅拷贝配置，避免在当前分支修改数据影响其他逻辑（尽管这里是 return 返回，但保持良好的隔离习惯）
        gemini_conf = merged_conf.copy()

        # 参数映射：将通用的 api_key 转换为 LangChain ChatGoogleGenerativeAI 所需的 google_api_key
        if "api_key" in gemini_conf:
            gemini_conf["google_api_key"] = gemini_conf.pop("api_key")

        # 剔除冗余参数：Google AI Studio 使用官方 SDK，不支持自定义 base_url 和 platform 字段
        gemini_conf.pop("base_url", None)
        gemini_conf.pop("platform", None)

        # 剔除不支持的客户端参数：Google 官方 SDK 内部实现暂不支持直接注入自定义的 httpx 客户端
        gemini_conf.pop("http_client", None)
        gemini_conf.pop("http_async_client", None)

        # 解包字典实例化并返回 Gemini 客户端
        return ChatGoogleGenerativeAI(**gemini_conf)

    # 针对 Azure OpenAI 平台的处理：检测配置中是否显式设置了端点，或者是否存在特定的环境变量
    if "azure_endpoint" in merged_conf or os.getenv("AZURE_OPENAI_ENDPOINT"):
        return AzureChatOpenAI(**merged_conf)

    # 针对阿里云百炼 (Dashscope) 平台的处理：通过检测 base_url 中的特征字符串来判定
    if "base_url" in merged_conf and "dashscope." in merged_conf["base_url"]:
        # 针对百炼平台的特定模型行为配置
        if llm_type == "reasoning":
            # 如果是推理模型 (如 DeepSeek-R1)，通过 extra_body 开启其特有的思维链 (Thinking) 输出
            merged_conf["extra_body"] = {"enable_thinking": True}
        else:
            # 普通模型则显式关闭该特性
            merged_conf["extra_body"] = {"enable_thinking": False}
        return ChatDashscope(**merged_conf)

    # 针对官方 DeepSeek 的处理：因为 DeepSeek 官方支持的 LangChain 类名为 ChatDeepSeek
    if llm_type == "reasoning":
        # 参数映射：ChatDeepSeek 要求的地址参数名为 api_base 而不是 base_url
        merged_conf["api_base"] = merged_conf.pop("base_url", None)
        return ChatDeepSeek(**merged_conf)
    else:
        # 默认回退 (Fallback) 策略：使用最通用、兼容性最好的 OpenAI 客户端实现
        return ChatOpenAI(**merged_conf)


def get_llm_by_type(llm_type: LLMType) -> BaseChatModel:
    """
    根据类型获取大语言模型 (LLM) 实例。如果已缓存，则返回缓存实例。
    (类似于单例模式或静态工厂方法，避免重复实例化导致资源浪费)
    """
    # 检查内存中的全局缓存字典 _llm_cache 是否已经存在该类型的 LLM 实例
    if llm_type in _llm_cache:
        # 如果存在，直接返回缓存的实例 (Cache Hit)
        return _llm_cache[llm_type]

    # Cache Miss 的情况：从文件系统中加载 YAML 配置文件
    conf = load_yaml_config(_get_config_file_path())
    # 根据读取到的配置和请求的类型，实例化一个新的 LLM 对象
    llm = _create_llm_use_conf(llm_type, conf)
    # 将新实例化的 LLM 对象存入全局缓存字典中，以便下次直接复用
    _llm_cache[llm_type] = llm
    # 返回新实例化的 LLM 对象
    return llm


def _infer_token_limit_from_model(model_name: str) -> int:
    """
    从模型名称推断出一个合理的 token 限制。
    当配置文件中没有显式配置 token_limit 时，这个兜底机制能防止上下文溢出错误。
    
    Args:
        model_name: 配置文件中的模型名称
        
    Returns:
        基于已知模型能力返回一个保守的 token 限制值
    """
    # 防御性编程：如果传入的模型名称为空，直接返回一个安全默认值
    if not model_name:
        return 100000  # Safe default (安全默认值，通常主流模型都支持 100k 以上)
    
    # 将模型名称转为小写，以便进行不区分大小写的子串匹配
    model_name_lower = model_name.lower()
    # 从配置或常量中获取预设的各大模型 token 限制字典
    defaults = get_model_token_limit_defaults()
    
    # Try exact or prefix matches
    # 遍历预设字典，尝试进行关键字匹配 (例如只要包含 'gpt-4' 就给 128k)
    for key, limit in defaults.items():
        # 如果预设的 key (如 'claude-3') 存在于当前模型名称中
        if key in model_name_lower:
            # 则返回该模型对应的安全 token 上限
            return limit
    
    # Return safe default if no match found
    # 如果遍历完所有预设规则都没有匹配上，则返回字典中配置的全局通用默认值
    return defaults["default"]


def get_llm_token_limit_by_type(llm_type: str) -> int:
    """
    获取指定大语言模型 (LLM) 类型的最大 token 限制。
    
    优先级顺序:
    1.conf.yaml配置文件中显式配置的 token_limit，最高优先级
    2. 根据模型名称推断出的已知能力上限
    3. 绝对安全的兜底默认值：10万 token
    
    这能在即使没有配置 token_limit 的情况下，有效防止 token 上下文溢出错误 。

    Args:
        llm_type (str): LLM 的类别 (e.g., 'basic', 'reasoning', 'vision', 'code').

    Returns:
        int: 指定大语言模型类别的最大 token 限制（通常是一个保守的估计值）。
    """
    # 获取 LLM 类型到配置键名的映射字典 (例如 'basic' 对应 'basic_model_config')
    llm_type_config_keys = _get_llm_type_config_keys()
    # 根据传入的类型找到对应的配置键名
    config_key = llm_type_config_keys.get(llm_type)

    # 从文件系统中加载并解析完整的 YAML 配置文件
    conf = load_yaml_config(_get_config_file_path())
    # 获取该特定模型类别的配置块，如果不存在则默认为空字典
    model_config = conf.get(config_key, {})
    
    # First priority: explicitly configured token_limit
    # 第一优先级：用户在 YAML 中显式配置了 `token_limit` 字段
    if "token_limit" in model_config:
        configured_limit = model_config["token_limit"]
        # 如果配置的值不为空，则直接使用用户的显式配置
        if configured_limit is not None:
            return configured_limit
    
    # Second priority: infer from model name
    # 第二优先级：如果用户没配置 token_limit，则尝试获取用户配置的模型名称 (如 "gpt-4o")
    model_name = model_config.get("model")
    if model_name:
        # 调用智能推断函数，根据模型名字猜出一个合理的 token 上限
        inferred_limit = _infer_token_limit_from_model(model_name)
        return inferred_limit
    
    # Fallback: safe default
    # 最终兜底：如果既没配置 limit，也没配置 model 名字，返回全局最安全的默认值 (100k)
    return get_model_token_limit_defaults()["default"]