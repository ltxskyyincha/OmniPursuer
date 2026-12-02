"""带必胜证书的追捕方：平时照另一个追捕方（例如贪心追击）走，一旦当前局面有必胜证书就锁定它，此后一直照它走。

必胜证书用 Voronoi 博弈追捕的封堵方案（voronoi_core）：先查匹配启发式的“必封”（每个够得着的出口各分一名不晚于
逃逸者到的追捕者），再搜更一般的封堵方案（守住几个咽喉点）。锁定之后，守点的追捕者沿最短路走到守点等着，
其余的人沿最短路追逃逸者；之后不论逃逸者怎么走，都会被抓到或撑到时限。所以凡是原来的追捕方守得住的局面，
这里也守得住；原来的追捕方走进了有证书的局面却没守住的，这里能补上。

    team = CertifiedPursuers(greedy_pursuer)
    env.bind_role(Role.PURSUER, team)

只支持 1 名自由的逃逸者。需要 numpy。
"""

from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

from ..types import ScenarioError
from ..view import WorldView

__all__ = ["CertifiedPursuers"]


class CertifiedPursuers:
    """团队算法：把同一个对象绑定给全部追捕者。base 是没有证书时用的追捕方（团队算法或单人算法都行）。

    seal_first   先查必封再搜封堵方案（默认 True）
    plan_budget  搜索一次封堵方案最多展开的分支数（默认 3000，与 VoronoiGamePursuers 相同）

    ``locked`` 是锁定的方案（追捕者标识 -> 守点；{} 表示对局对追捕方已有结果）；没锁定时是 None。
    ``stats`` 计数：base_steps（照 base 走的步数）、plan_steps（照方案走的步数）。
    """

    def __init__(self, base, *, seal_first: bool = True, plan_budget: int = 3000) -> None:
        self.base = base
        self.seal_first = bool(seal_first)
        self.plan_budget = plan_budget
        self.locked: Optional[Dict[int, int]] = None
        self.stats: Dict[str, int] = {"base_steps": 0, "plan_steps": 0}
        self._core: Any = None
        self._core_key: Optional[tuple] = None
        self._view: Optional[WorldView] = None
        self._actions: Optional[Dict[int, int]] = None

    def reset(self, view: WorldView, agent_id: int, rng: random.Random) -> None:
        if agent_id == min(view.pursuers()):
            self.locked, self._view, self._actions = None, None, None
        reset = getattr(self.base, "reset", None)
        if reset is not None:
            reset(view, agent_id, rng)

    def core(self, view: WorldView):
        """这张地图、这组抓捕半径和时限上的 VoronoiGameCore，按需重建。"""
        from .voronoi_core import VoronoiGameCore

        radii = tuple(view.capture_radius(p) for p in view.pursuers())
        key = (radii, view.max_steps)
        if self._core is None or self._core_key is None or self._core_key[0] is not view.graph \
                or self._core_key[1:] != key:
            self._core = VoronoiGameCore(view.graph, radii, view.max_steps, plan_budget=self.plan_budget,
                                         seal_first=self.seal_first)
            self._core_key = (view.graph,) + key
        return self._core

    @staticmethod
    def _state(view: WorldView) -> Tuple[int, Tuple[int, ...], int]:
        evaders = view.active_evaders()
        if len(evaders) != 1:
            raise ScenarioError(f"CertifiedPursuers 只支持 1 名自由的逃逸者，现在有 {len(evaders)} 名")
        return (view.position(evaders[0]), tuple(view.position(p) for p in view.pursuers()),
                view.max_steps - view.step)

    def certificate(self, view: WorldView) -> Optional[Dict[int, int]]:
        """当前局面的必胜证书（追捕者编号 0..k−1 -> 守点；{} 表示对局对追捕方已有结果）；没有时返回 None。"""
        e, P, tau = self._state(view)
        return self.core(view).certified_plan(e, P, tau)

    def __call__(self, view: WorldView, agent_id: int) -> int:
        if self._view is not view:
            self._view, self._actions = view, None
            if view.active_evaders():
                if self.locked is None:
                    plan = self.certificate(view)
                    if plan is not None:
                        self.locked = plan
                if self.locked is not None:
                    e, P, _ = self._state(view)
                    steps = self.core(view).plan_steps(self.locked, e, P)
                    pursuers = view.pursuers()
                    self._actions = {p: view.node_to_action(p, int(step[0])) for p, step in zip(pursuers, steps)}
            self.stats["plan_steps" if self._actions is not None else "base_steps"] += 1
        if self._actions is not None:
            if agent_id not in self._actions:
                raise ScenarioError(f"角色 {agent_id} 不是追捕者：CertifiedPursuers 只能绑定给追捕者")
            return self._actions[agent_id]
        return self.base(view, agent_id)
