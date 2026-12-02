"""公共类型：角色、状态、规则配置、事件、结果与异常。"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional, Tuple


# --------------------------------------------------------------------------- #
# 异常
# --------------------------------------------------------------------------- #
class PursuitEnvError(Exception):
    """本包所有异常的基类。"""


class MapError(PursuitEnvError):
    """地图数据不合法（不连通、自环、缺少出口等）。"""


class ScenarioError(PursuitEnvError):
    """角色配置或调用顺序不合法。"""


class IllegalActionError(PursuitEnvError):
    """算法返回了非法动作（仅在 on_illegal="raise" 时抛出）。"""


class PolicyError(PursuitEnvError):
    """算法在执行过程中抛出了异常（仅在 on_illegal="raise" 时抛出）。"""


class IllegalActionWarning(UserWarning):
    """on_illegal="stay" 时，非法动作被改为原地停留所给出的告警。"""


class ScenarioWarning(UserWarning):
    """配置可用但值得注意，例如开局即有逃逸者处于抓捕范围内。"""


# --------------------------------------------------------------------------- #
# 枚举
# --------------------------------------------------------------------------- #
class Role(enum.Enum):
    PURSUER = "pursuer"
    EVADER = "evader"


class EvaderStatus(enum.Enum):
    ACTIVE = "active"      # 自由行动
    CAPTURED = "captured"  # 已被捕，退出游戏
    ESCAPED = "escaped"    # 已从出口逃脱，退出游戏


class CaptureMethod(enum.Enum):
    RANGE = "range"  # 落入某名追捕者的抓捕半径
    SWAP = "swap"    # 与半径为 0 的追捕者沿同一条边对穿


class TerminationReason(enum.Enum):
    ALL_CAPTURED = "all_captured"  # 所有逃逸者均被捕
    ALL_RESOLVED = "all_resolved"  # 没有自由的逃逸者，且至少一人逃脱
    TIMEOUT = "timeout"            # 达到 max_steps 时仍有自由的逃逸者


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AgentSpec:
    """一个角色的静态配置。

    start 为 None 表示每局开始时按种子随机抽取初始节点。
    capture_radius 只对追捕者有意义；逃逸者恒为 None。
    """

    id: int
    role: Role
    start: Optional[int] = None
    capture_radius: Optional[int] = None
    name: str = ""


@dataclass(frozen=True)
class RuleConfig:
    """规则配置。

    max_steps        超时阈值：最多执行的时间步数（必填，>= 1）。
    settle_on_reset  True：初始化后立即做一次抓捕/逃脱结算；
                     False：拒绝“开局即有逃逸者处于抓捕范围内或位于出口”的配置。
    on_illegal       "raise"：非法动作或算法异常直接中止实验；
                     "stay"：视为原地停留并给出告警。
    """

    max_steps: int
    settle_on_reset: bool = True
    on_illegal: str = "raise"

    def __post_init__(self) -> None:
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int):
            raise ValueError("max_steps 必须是整数")
        if self.max_steps < 1:
            raise ValueError("max_steps 必须不小于 1")
        if self.on_illegal not in ("raise", "stay"):
            raise ValueError('on_illegal 只能是 "raise" 或 "stay"')

    def to_dict(self) -> dict:
        return {
            "max_steps": self.max_steps,
            "settle_on_reset": self.settle_on_reset,
            "on_illegal": self.on_illegal,
        }


# --------------------------------------------------------------------------- #
# 事件
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CaptureEvent:
    """一次抓捕。

    node 是逃逸者被捕时所在的节点（对穿抓捕中为它移动后的节点）；
    pursuers 是所有满足抓捕条件的追捕者。
    """

    step: int
    evader: int
    node: int
    method: CaptureMethod
    pursuers: Tuple[int, ...]

    kind = "capture"

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "step": self.step,
            "evader": self.evader,
            "node": self.node,
            "method": self.method.value,
            "pursuers": list(self.pursuers),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CaptureEvent":
        return cls(int(data["step"]), int(data["evader"]), int(data["node"]),
                   CaptureMethod(data["method"]), tuple(int(p) for p in data["pursuers"]))


@dataclass(frozen=True)
class EscapeEvent:
    """一次逃脱：逃逸者在抓捕结算之后仍自由且位于出口节点。"""

    step: int
    evader: int
    node: int

    kind = "escape"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "step": self.step, "evader": self.evader, "node": self.node}

    @classmethod
    def from_dict(cls, data: dict) -> "EscapeEvent":
        return cls(int(data["step"]), int(data["evader"]), int(data["node"]))


def event_from_dict(data: dict):
    """把 to_dict() 的结果还原成事件对象。"""
    kind = data.get("kind")
    if kind == "capture":
        return CaptureEvent.from_dict(data)
    if kind == "escape":
        return EscapeEvent.from_dict(data)
    raise ValueError(f"无法识别的事件类型：{kind!r}")


# --------------------------------------------------------------------------- #
# 结果
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EvaderOutcome:
    """一名逃逸者的结局。仍为 ACTIVE（超时未决）时 step 为 None，node 为其最后所在节点。"""

    status: EvaderStatus
    step: Optional[int] = None
    node: Optional[int] = None
    method: Optional[CaptureMethod] = None
    pursuers: Tuple[int, ...] = ()

    def to_dict(self) -> dict:
        return {
            "status": self.status.value,
            "step": self.step,
            "node": self.node,
            "method": self.method.value if self.method else None,
            "pursuers": list(self.pursuers),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EvaderOutcome":
        method = data.get("method")
        return cls(EvaderStatus(data["status"]), data.get("step"), data.get("node"),
                   CaptureMethod(method) if method else None,
                   tuple(int(p) for p in data.get("pursuers", ())))


@dataclass(frozen=True)
class Result:
    """一次实验的结果。环境只报告事实，不判定胜负。"""

    reason: TerminationReason
    steps: int
    outcomes: Mapping[int, EvaderOutcome]
    seed: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "outcomes", MappingProxyType(dict(self.outcomes)))

    def _count(self, status: EvaderStatus) -> int:
        return sum(1 for o in self.outcomes.values() if o.status is status)

    @property
    def n_captured(self) -> int:
        return self._count(EvaderStatus.CAPTURED)

    @property
    def n_escaped(self) -> int:
        return self._count(EvaderStatus.ESCAPED)

    @property
    def n_active(self) -> int:
        return self._count(EvaderStatus.ACTIVE)

    @property
    def n_evaders(self) -> int:
        return len(self.outcomes)

    @property
    def escape_rate(self) -> float:
        """逃脱人数占逃逸者总数的比例。"""
        return self.n_escaped / len(self.outcomes)

    @property
    def pursuer_score(self) -> float:
        """追捕方得分 = 未逃脱的比例（被捕或超时未逃脱都算追捕方得分）。

        这是文献里的通行约定（超时算追捕方成功），只是一个便捷的汇总量；
        环境本身不判定胜负，需要别的计分方式时请直接使用 outcomes。
        """
        return 1.0 - self.escape_rate

    def summary(self) -> str:
        lines = [
            f"终止原因: {self.reason.name}  总步数: {self.steps}  种子: {self.seed}",
            f"被捕 {self.n_captured} / 逃脱 {self.n_escaped} / 未决 {self.n_active}",
        ]
        for eid in sorted(self.outcomes):
            o = self.outcomes[eid]
            if o.status is EvaderStatus.CAPTURED:
                how = "范围" if o.method is CaptureMethod.RANGE else "对穿"
                lines.append(
                    f"  逃逸者 {eid}: 第 {o.step} 步在节点 {o.node} 被捕"
                    f"（{how}，追捕者 {list(o.pursuers)}）"
                )
            elif o.status is EvaderStatus.ESCAPED:
                lines.append(f"  逃逸者 {eid}: 第 {o.step} 步从出口 {o.node} 逃脱")
            else:
                lines.append(f"  逃逸者 {eid}: 未决，最后位于节点 {o.node}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "reason": self.reason.value,
            "steps": self.steps,
            "seed": self.seed,
            "outcomes": {str(k): v.to_dict() for k, v in sorted(self.outcomes.items())},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Result":
        outcomes = {int(k): EvaderOutcome.from_dict(v) for k, v in data["outcomes"].items()}
        return cls(TerminationReason(data["reason"]), int(data["steps"]), outcomes, int(data["seed"]))
