"""批量运行：同一个环境配置跑很多局，汇总成统计量。

追捕与逃逸策略一般是随机的，单局结果没有意义；报告结果时应当跑几百局取平均并带上置信区间。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

from .engine import PursuitEnv
from .types import Result, ScenarioError


@dataclass(frozen=True)
class BatchSummary:
    """多局实验的汇总。

    episodes         局数
    reasons          各终止原因出现的次数（键为 ALL_CAPTURED / ALL_RESOLVED / TIMEOUT）
    mean_steps       平均步数
    captured_rate    被捕人数 / 逃逸者总人次
    escaped_rate     逃脱人数 / 逃逸者总人次
    unresolved_rate  超时未决人数 / 逃逸者总人次
    pursuer_score    每局“未逃脱比例”的平均值（超时未逃脱算追捕方得分，文献通行约定）
    pursuer_score_ci 上面这个平均值的 95% 置信区间（正态近似；只有 1 局时等于平均值本身）
    seeds            各局使用的种子
    results          各局的结果对象；keep_results=False 时为空
    """

    episodes: int
    reasons: Mapping[str, int]
    mean_steps: float
    captured_rate: float
    escaped_rate: float
    unresolved_rate: float
    pursuer_score: float
    pursuer_score_ci: Tuple[float, float]
    seeds: Tuple[int, ...]
    results: Tuple[Result, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "reasons", MappingProxyType(dict(self.reasons)))

    def summary(self) -> str:
        low, high = self.pursuer_score_ci
        reasons = "，".join(f"{k} {v}" for k, v in sorted(self.reasons.items()))
        return "\n".join([
            f"共 {self.episodes} 局，平均 {self.mean_steps:.2f} 步",
            f"终止原因：{reasons}",
            f"逃逸者结局：被捕 {self.captured_rate:.1%} / 逃脱 {self.escaped_rate:.1%} "
            f"/ 未决 {self.unresolved_rate:.1%}",
            f"追捕方得分（未逃脱比例）：{self.pursuer_score:.3f}，95% 置信区间 [{low:.3f}, {high:.3f}]",
        ])

    def to_dict(self) -> dict:
        return {
            "episodes": self.episodes,
            "reasons": dict(self.reasons),
            "mean_steps": self.mean_steps,
            "captured_rate": self.captured_rate,
            "escaped_rate": self.escaped_rate,
            "unresolved_rate": self.unresolved_rate,
            "pursuer_score": self.pursuer_score,
            "pursuer_score_ci": list(self.pursuer_score_ci),
            "seeds": list(self.seeds),
        }


def summarize(results: Sequence[Result]) -> BatchSummary:
    """把若干局的结果汇总成 BatchSummary。"""
    if not results:
        raise ScenarioError("没有可汇总的结果")
    n = len(results)
    reasons: dict = {}
    for r in results:
        reasons[r.reason.name] = reasons.get(r.reason.name, 0) + 1
    total = sum(r.n_evaders for r in results)
    scores = [r.pursuer_score for r in results]
    mean = sum(scores) / n
    if n > 1:
        var = sum((s - mean) ** 2 for s in scores) / (n - 1)
        half = 1.96 * math.sqrt(var / n)
    else:
        half = 0.0
    return BatchSummary(
        episodes=n,
        reasons=reasons,
        mean_steps=sum(r.steps for r in results) / n,
        captured_rate=sum(r.n_captured for r in results) / total,
        escaped_rate=sum(r.n_escaped for r in results) / total,
        unresolved_rate=sum(r.n_active for r in results) / total,
        pursuer_score=mean,
        pursuer_score_ci=(max(0.0, mean - half), min(1.0, mean + half)),
        seeds=tuple(r.seed for r in results),
        results=tuple(results),
    )


def run_batch(
    env: PursuitEnv,
    episodes: Optional[int] = None,
    *,
    seeds: Optional[Iterable[int]] = None,
    base_seed: int = 0,
    keep_results: bool = True,
) -> BatchSummary:
    """用同一个环境配置连续运行多局，每局换一个种子。

    episodes   局数；种子取 base_seed, base_seed+1, ...
    seeds      直接指定每局的种子（与 episodes 二选一）

    注意：种子只影响随机初始位置和算法自身的随机性。如果初始位置全部写死、
    算法又都是确定性的，那么每一局都完全相同，跑多少局都没有意义。
    """
    if (episodes is None) == (seeds is None):
        raise ScenarioError("episodes 和 seeds 必须且只能给一个")
    if seeds is None:
        if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
            raise ScenarioError("episodes 必须是不小于 1 的整数")
        seed_list: List[int] = [base_seed + i for i in range(episodes)]
    else:
        seed_list = list(seeds)
        if not seed_list:
            raise ScenarioError("seeds 不能为空")
    results = [env.run(seed=s) for s in seed_list]
    summary = summarize(results)
    if not keep_results:
        object.__setattr__(summary, "results", ())
    return summary
