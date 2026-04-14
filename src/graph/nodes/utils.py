import logging

logger = logging.getLogger(__name__)

def needs_clarification(state: dict) -> bool:
    """
    根据当前状态（state）检查是否需要澄清（即是否需要向用户追问）。
    集中管理用于确定何时继续澄清的逻辑。
    用于判断“是否还需要继续向用户追问（澄清问题）”
    """
    # 是否启用了追问功能。
    if not state.get("enable_clarification", False):
        return False
    # 当前已经进行了多少轮追问，默认值是 0（表示还没开始追问）。
    clarification_rounds = state.get("clarification_rounds", 0)
    # 追问是否已经彻底完成。
    is_clarification_complete = state.get("is_clarification_complete", False)
    # 系统允许的最大追问轮数，防止 AI 死循环一直问用户，默认值是 3 轮。
    max_clarification_rounds = state.get("max_clarification_rounds", 3)

    # 已经开始追问，且追问未完成，且当前追问轮数不能超过最大追问轮数。
    return (
        clarification_rounds > 0
        and not is_clarification_complete
        and clarification_rounds <= max_clarification_rounds
    )


def preserve_state_meta_fields(state: State) -> dict:
    """
    提取在状态流转（转换）过程中应当被保留的元数据/配置字段。
    
    这些字段对于工作流的连续性至关重要，并且应当被显式地包含在所有的 Command.update 字典中，以防止它们被重置为默认值。
    
    Args:
        state: Current state object
        
    Returns:
        Dict of meta fields to preserve
    """
    return {
        "locale": state.get("locale", "zh-CN"),
        "research_topic": state.get("research_topic", ""),
        "clarified_research_topic": state.get("clarified_research_topic", ""),
        "clarification_history": state.get("clarification_history", []),
        "enable_clarification": state.get("enable_clarification", False),
        "max_clarification_rounds": state.get("max_clarification_rounds", 3),
        "clarification_rounds": state.get("clarification_rounds", 0),
        "resources": state.get("resources", []),
    }


def validate_and_fix_plan(plan, enforce_web_search: bool = False, enable_web_search: bool = True) -> dict:
    """
    行为：接收一个由 LLM 生成的计划（ plan 字典），并对其进行两步核心的修复：
    1. 字段补全（修复缺失的 step_type ）
    - 遍历计划中的每一个步骤（ step ），检查是否缺少 step_type 字段或该字段为空。
    - 如果缺失，它会根据该步骤是否需要网络搜索（ need_search ）来进行 逻辑反推 。
    - 如果 need_search 为 True ，就推断这个步骤的类型是 research （研究）；否则推断为 analysis （分析）。
    2. 强制执行网络搜索要求
    - 在 enforce_web_search （强制搜索）和 enable_web_search （全局搜索开关）同时开启时，检查整个计划中是否至少有一个步骤开启了 need_search=True
    - 情况 A ：有步骤，但都不联网。函数会找到 第一个 类型为 research 的步骤，强行把它的 need_search 改为 True 。
    - 情况 B ：有步骤，但连 research 类型的步骤都没有，强行把计划的 第 1 个步骤 篡改为 research 类型，并开启联网。
    - 情况 C ：LLM生成了一个空计划（没有步骤）。函数会“无中生有”，直接为计划塞入一个名为 "Initial Research" 的默认搜索步骤。

    目的：
    1. 防止工作流崩溃或死循环（路由安全性） 
    - 在 LangGraph 中，通常会有条件边（Conditional Edges）根据 step_type 来决定下一个执行的节点（例如：如果是 research 就交给 Researcher Agent，如果是 analysis 就交给 Analyzer Agent）。
    - 如果 LLM 漏掉了这个字段，图的路由逻辑就会报错或者陷入死胡同。
    2. 抑制大模型的“幻觉”与“偷懒”
    - 有时候，用户的问题明明需要查阅最新资料（比如“今天某某公司的股价是多少”），但 LLM Planner 可能会过度自信，生成一个纯分析而不包含任何搜索动作的计划，试图依靠自己的预训练权重“幻觉”出答案。

    Args:
        plan: 需要被验证的计划字典
        enforce_web_search: 如果为 True，确保至少有一个步骤需要 need_search=True
        enable_web_search: 如果为 False，跳过网络搜索强制执行（优先级高）

    Returns:
        验证并修复后的计划字典
    """
    if not isinstance(plan, dict):
        return plan

    steps = plan.get("steps", [])

    # ============================================================
    # 修复缺失的 step_type 字段
    # ============================================================
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        
        # 如果步骤缺少 step_type 字段，或者 step_type 字段为空
        if "step_type" not in step or not step.get("step_type"):
            # 根据 need_search 值推断 step_type，need_search=True 时为 research，否则为 analysis
            inferred_type = "research" if step.get("need_search", False) else "analysis"
            step["step_type"] = inferred_type

    # ============================================================
    # 强制执行网络搜索要求
    # 如果网络搜索功能被禁用了，则跳过此强制执行逻辑 (enable_web_search=False 具有最高优先级)
    # ============================================================
    if enforce_web_search and enable_web_search:
        # 检查是否有任何一个步骤（step）的 need_search 字段为 true（只检查类型为字典的步骤）
        has_search_step = any(
            step.get("need_search", False)
            for step in steps 
            if isinstance(step, dict)
        )

        # 如果当前计划没有任何网络搜索步骤，且计划步骤列表(steps)不为空
        if not has_search_step and steps:
            # 确保第一个研究步骤（research）开启了网络搜索
            # 遍历所有的步骤，idx是索引，step是具体的步骤字典
            for idx, step in enumerate(steps):
                # 检查当前步骤是否是字典类型，并且它的 step_type 是不是 "research"
                if isinstance(step, dict) and step.get("step_type") == "research":
                    # 找到了！强行把这个研究步骤的 "need_search" 设置为 True
                    step["need_search"] = True
                    # 记录一条日志，说明在哪个索引位置强制开启了网络搜索
                    logger.info(f"Enforced web search on research step at index {idx}")
                    # 既然已经找到了第一个并开启了搜索，就不需要再继续遍历了，跳出循环
                    break
            # 这个 else 是和上面的 for 循环配对的 (for-else语法)。
            # 如果上面的 for 循环完整执行完毕(没有被 break 打断)，就会执行这里的代码。
            # 换句话说，这意味着：虽然有步骤，但没有任何一个步骤的 step_type 是 "research"。
            else:
                # 兜底策略：如果不存在任何研究步骤，就把计划里的第一个步骤强行转换为开启网络搜索的研究步骤。
                # 这确保了按照业务要求，至少会有一个步骤执行网络搜索。
                # 检查第一个步骤（索引为 0）是否是字典类型
                if isinstance(steps[0], dict):
                    # 强行把第一个步骤的类型改成 "research"
                    steps[0]["step_type"] = "research"
                    # 强行给第一个步骤开启网络搜索
                    steps[0]["need_search"] = True
                    # 记录一条日志，说明把第一个步骤强转成了网络搜索研究步骤
                    logger.info(
                        "Converted first step to research with web search enforcement"
                    )
        # 另一种情况：如果当前计划没有任何网络搜索步骤，而且计划步骤列表(steps)本身就是空的
        elif not has_search_step and not steps:
            # 记录一条警告日志，说明大模型生成了一个没有步骤的空计划，现在要添加一个默认步骤
            logger.warning("Plan has no steps. Adding default research step.")
            # 强行给计划创建一个步骤列表，里面塞入一个写死的、默认开启网络搜索的初始研究步骤
            plan["steps"] = [
                {
                    "need_search": True,                  # 开启网络搜索
                    "title": "Initial Research",          # 步骤标题：初始研究
                    "description": "Gather information about the topic", # 步骤描述：收集关于主题的信息
                    "step_type": "research",              # 步骤类型：研究
                }
            ]

    return plan