"""EPG 设定（Lu 等，Equilibrium Policy Generalization，NeurIPS 2025 的有出口追逃）下用到的工具，都是本项目自己写的，
不含 EPG 原仓库的代码。

    exploit    最强逃逸者（最佳响应）：给定追捕方的策略，求逃逸者的最大逃脱概率；训练时找漏洞用它
    ceiling    精确求解器（追捕方先走、逃逸者看到再走的与或搜索），给网络打标签
    heuristic  EPG 论文的匹配启发式（按论文和原代码的行为重新实现）
    data       读 EPG 原仓库的地图：训练图库里的 152 张地牢训练图来自那里，要先下载（见 README）
"""

from .heuristic import FixedExitEvader, MatchingEvader, MatchingPlan, MatchingPursuers, make_plan

__all__ = ["MatchingPursuers", "MatchingEvader", "FixedExitEvader", "MatchingPlan", "make_plan"]
