"""Voronoi 博弈追捕：项目组设计的追捕算法（团队算法，不需要训练）。

出处：项目组为 GraphChase 写的 PursuerVoronoiGameAgent。
这里按 pursuit-env 的接口重写：输入是只读快照 WorldView，输出是动作编号；算法本身不变，
计算都在 voronoi_core.VoronoiGameCore 里，方法名和计算顺序与原实现一一对应。

每一步，对 1 名自由的逃逸者和 k 名追捕者（无权图）：

1. **封堵方案。** 找一组守点 S（每名追捕者至多守一个），使逃逸者在剩余步数内去任何出口的每条路线都经过 S，
   并且每个守点都能被分到它的追捕者不晚于逃逸者地纳入抓捕范围。找到了，守点的追捕者沿最短路走过去等着，
   其余追捕者去追逃逸者；之后不论逃逸者怎么走，都会被抓到或撑到时限。守出口本身是 S = 出口 的特例，
   所以匹配启发式“必封”的局面这里一定也有方案；守点还可以是离逃逸者更近的路口，一个人封住几个出口。
2. **一步矩阵博弈。** 找不到方案时，行是追捕方的联合动作（各自停留或走到一个邻居），列是逃逸者下一步所在节点，
   每格给双方走完之后的局面打分（越大对追捕方越不利）：
     0  逃逸者被抓、剩余步数内到不了任何出口，或者追捕者能一对一地分到每个够得着的出口且都不晚于逃逸者；
     1  逃逸者在出口上，或者有个够得着的出口，逃逸者比每名追捕者都先到；
     其余为很小的数，按字典序比较：a. 出口余量（追捕者不少于够得着的出口时，最好的一对一分配里最紧的出口，
     逃逸者步数减追捕者步数）；b. 逃逸者 Voronoi 区域的长度（图上含边的内部、离逃逸者严格更近的点，逐条边精确计算）。
3. 每种联合动作都可能让逃逸者必然逃脱时，按这个矩阵博弈的最优混合策略出招（线性规划）；否则选最坏情况最小的
   联合动作，并列时均匀随机。

按本环境的规则做的三处推广（原实现所在的 GraphChase 里半径都是 0、没有对穿，推广后与原实现相同）：

* 抓捕半径：追捕者 i 让节点 v 进入抓捕范围最少要 d(p_i, v) − r_i 步，原实现里“追捕者到 v 的步数”都换成它。
* 对穿：半径为 0 的追捕者与逃逸者在一条边上互换位置，打分时算抓到。
* 时限：剩余步数取 view.max_steps − view.step，打分时的 T 取 view.max_steps。

限制：只支持 1 名自由的逃逸者（与原实现相同），场上有多名时报错；联合动作逐一枚举，数量是各追捕者
“停留 + 邻居数”的乘积，适合几名追捕者的规模。需要 numpy 和 scipy（pip install numpy scipy）；
不装也能 import 本模块，构造对象时才报错。
"""

from __future__ import annotations

import importlib.util
import itertools
import random
from typing import Any, Dict, List, Optional, Tuple

from ..types import ScenarioError
from ..view import WorldView

__all__ = ["VoronoiGamePursuers"]


class VoronoiGamePursuers:
    """Voronoi 博弈追捕的追捕方。团队算法：把同一个对象绑定给全部追捕者。

        team = VoronoiGamePursuers()
        env.bind_role(Role.PURSUER, team)

    每一步在第一次被调用时算出全队的动作并缓存，同一步内的其余调用直接取结果。随机性（最短路有几条时选哪条、
    混合策略的抽样）用引擎在每局开始时交给编号最小的追捕者的随机数发生器，同一种子下可复现。

    同一个对象可以在不同的局、不同的地图之间复用：地图、各追捕者的抓捕半径或时限变了，就重建计算核心；
    同一张地图上的封堵方案和博弈策略按局面缓存，跨局复用。

    mixed            "auto"（默认）：只在每种联合动作都可能让逃逸者必然逃脱时才解混合策略；True：总是解
    cell_weight      细分打分的权重（默认 0.01，远小于 1）
    plan_budget      搜索一次封堵方案最多展开的分支数（默认 3000）
    cache_limit      博弈策略缓存的条数上限（默认 20000）
    max_joint_moves  联合动作数的上限（默认 200000），超过就报错
    seal_first       先查匹配启发式的“必封”再搜封堵方案（默认 True）。必封是封堵方案的特例，
                     人多时搜索可能在预算内找不到它，先查能补上，也省掉这些局面的搜索。面对最强逃逸者的守住率
                     不会变差。False 与原实现相同
    game_pursuers    矩阵博弈里只让离逃逸者最近的这么多名追捕者选动作，其余的人守分到的出口或追逃逸者
                     （默认 None，全体参与，与原实现相同）。人多时快得多，但不再是全体的最优应对

    查看决策过程：``last_plan`` 是本步的封堵方案（追捕者标识 -> 守点；{} 表示对局对追捕方已有结果；
    None 表示没有方案、改走矩阵博弈），``stats`` 是累计的计数。
    """

    def __init__(self, mixed="auto", cell_weight: float = 0.01, plan_budget: int = 3000,
                 cache_limit: int = 20000, max_joint_moves: int = 200_000, seal_first: bool = True,
                 game_pursuers: Optional[int] = None) -> None:
        if mixed not in (True, "auto"):
            raise ValueError('mixed 只能是 True（总是解混合策略）或 "auto"（需要时才解）')
        if game_pursuers is not None and int(game_pursuers) < 1:
            raise ValueError("game_pursuers 至少是 1")
        missing = [m for m in ("numpy", "scipy") if importlib.util.find_spec(m) is None]
        if missing:
            raise ImportError(f"VoronoiGamePursuers 需要 {'、'.join(missing)}：pip install numpy scipy")
        self.mixed = mixed
        self.cell_weight = cell_weight
        self.plan_budget = plan_budget
        self.cache_limit = cache_limit
        self.max_joint_moves = max_joint_moves
        self.seal_first = bool(seal_first)
        self.game_pursuers = None if game_pursuers is None else int(game_pursuers)
        self.stats: Dict[str, int] = {"plan_steps": 0, "game_steps": 0, "mixed_states": 0, "game_states": 0,
                                      "plan_budget_hit": 0, "seal_plans": 0}
        self.last_plan: Optional[Dict[int, int]] = None
        self._core: Any = None
        self._core_key: Optional[tuple] = None
        self._rng: Optional[random.Random] = None
        self._view: Optional[WorldView] = None
        self._targets: Dict[int, int] = {}

    # ---- 引擎接口 -------------------------------------------------------------------------------
    def reset(self, view: WorldView, agent_id: int, rng: random.Random) -> None:
        pursuers = view.pursuers()
        if pursuers and agent_id == pursuers[0]:
            self._rng = rng
        self._view = None
        self.last_plan = None

    def __call__(self, view: WorldView, agent_id: int) -> int:
        target = self.decide(view).get(agent_id)
        if target is None:
            raise ScenarioError(f"角色 {agent_id} 不是追捕者；VoronoiGamePursuers 只能绑定给追捕者")
        return view.node_to_action(agent_id, target)

    # ---- 决策 -----------------------------------------------------------------------------------
    def core(self, view: WorldView):
        """这张地图、这组抓捕半径和时限上的计算核心（voronoi_core.VoronoiGameCore），按需重建。"""
        from .voronoi_core import VoronoiGameCore

        radii = tuple(view.capture_radius(p) for p in view.pursuers())
        if self._core is None or self._core_key is None or self._core_key[0] is not view.graph \
                or self._core_key[1:] != (radii, view.max_steps):
            self._core = VoronoiGameCore(view.graph, radii, view.max_steps, mixed=self.mixed,
                                         cell_weight=self.cell_weight, plan_budget=self.plan_budget,
                                         cache_limit=self.cache_limit, max_joint_moves=self.max_joint_moves,
                                         seal_first=self.seal_first, game_pursuers=self.game_pursuers,
                                         stats=self.stats)
            self._core_key = (view.graph, radii, view.max_steps)
        return self._core

    @staticmethod
    def state(view: WorldView) -> Tuple[int, Tuple[int, ...], int]:
        """(逃逸者所在节点, 各追捕者所在节点, 剩余步数)。场上自由的逃逸者不是正好 1 名时报错。"""
        evaders = view.active_evaders()
        if len(evaders) != 1:
            raise ScenarioError(f"VoronoiGamePursuers 只支持 1 名自由的逃逸者，现在有 {len(evaders)} 名")
        e = view.position(evaders[0])
        P = tuple(view.position(p) for p in view.pursuers())
        return e, P, view.max_steps - view.step  # type: ignore[return-value]

    def blocking_plan(self, view: WorldView) -> Optional[Dict[int, int]]:
        """当前局面的封堵方案：追捕者标识 -> 守点；{} 表示对局对追捕方已有结果；None 表示没有方案。

        seal_first 时先查必封（守点就是出口），与 decide 用的是同一份方案。
        """
        e, P, tau = self.state(view)
        plan = self.core(view).certified_plan(e, P, tau)
        if plan is None:
            return None
        pursuers = view.pursuers()
        return {pursuers[i]: v for i, v in plan.items()}

    def sure_capture(self, view: WorldView) -> bool:
        """是否有封堵方案：照方案走，不论逃逸者怎么走都会被抓到或撑到时限。"""
        return self.blocking_plan(view) is not None

    def decide(self, view: WorldView) -> Dict[int, int]:
        """本步全队的去向：追捕者标识 -> 下一步所在节点（同一个快照只算一次）。"""
        if self._view is view:
            return self._targets
        pursuers = view.pursuers()
        if not view.active_evaders():
            targets = {p: view.position(p) for p in pursuers}
        else:
            if self._rng is None:                 # 没有经过引擎的 reset（例如被别的算法直接调用）
                self._rng = random.Random(0)
            rng = self._rng
            core = self.core(view)
            e, P, tau = self.state(view)
            plan = core.certified_plan(e, P, tau)
            if plan is not None:
                self.stats["plan_steps"] += 1
                self.last_plan = {pursuers[i]: v for i, v in plan.items()}
                moves = [step[0] if len(step) == 1 else step[rng.randrange(len(step))]
                         for step in core.plan_steps(plan, e, P)]
            else:
                self.last_plan = None
                self.stats["game_steps"] += 1
                joint, prob = core.game_strategy(e, P, tau)
                moves = list(joint[_pick(prob, rng)])
            targets = {p: int(v) for p, v in zip(pursuers, moves)}  # type: ignore[assignment]
        self._view, self._targets = view, targets
        return targets

    def joint_distribution(self, view: WorldView) -> List[Tuple[Dict[int, int], float]]:
        """本步全队出招的概率分布：[(追捕者标识 -> 动作编号, 概率)]，就是 decide 抽样所用的分布。

        给“对会应变的逃逸者精确求值”之类的分析用；不改变对象的状态，也不消耗随机数。
        """
        pursuers = view.pursuers()
        if not view.active_evaders():
            return [({p: 0 for p in pursuers}, 1.0)]
        core = self.core(view)
        e, P, tau = self.state(view)
        plan = core.certified_plan(e, P, tau)
        if plan is not None:
            steps = core.plan_steps(plan, e, P)
            p_each = 1.0
            for s in steps:
                p_each /= len(s)
            rows = [tuple(c) for c in itertools.product(*steps)]
            prob = [p_each] * len(rows)
        else:
            joint, probs = core.game_strategy(e, P, tau)
            rows = [tuple(int(v) for v in r) for r in joint]
            prob = [float(x) for x in probs]
        return [({p: view.node_to_action(p, int(v)) for p, v in zip(pursuers, row)}, pr)
                for row, pr in zip(rows, prob)]


def _pick(prob, rng: random.Random) -> int:
    """按概率 prob 抽一个下标（用 Python 的随机数发生器，与引擎的种子体系一致）。"""
    u = rng.random()
    acc = 0.0
    for i, p in enumerate(prob):
        acc += float(p)
        if u < acc:
            return i
    return len(prob) - 1
