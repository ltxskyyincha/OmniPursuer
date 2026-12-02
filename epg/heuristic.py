"""EPG 的匹配启发式（有出口的追逃），移植到 pursuit-env。

出处：Lu 等，Equilibrium Policy Generalization，NeurIPS 2025，第 3.2.2 节与附录 B；
原实现在 EPG 原仓库 ``multi-exit/5vs1-pursuer/worker.py`` 的 ``select_node_heuristic``。

思路：对每个出口只看“有没有追捕者来得及守住它”。追捕者 j 守得住出口 x，当且仅当它把 x
纳入抓捕范围所需的步数不超过逃逸者到达 x 的步数。把“守得住”当作边，追捕者与出口构成
二部图；按出口离逃逸者由近到远，尽量多地给出口各配一名不同的追捕者。同样多的出口有多种
分法时，取追捕者总步数最少的一种。

相对原实现的两处推广（在原论文的设定下与原实现的规则一致）：

* 抓捕半径：守住 x 所需步数取 ``max(0, d(p_j, x) - r_j)``；半径全为 0 时就是原来的距离比较。
* 多名逃逸者：出口的时限取所有自由逃逸者中最早的到达步数；够不着任何出口的追捕者去追最近的逃逸者。

本模块只依赖 pursuit_env，不需要 numpy、networkx 或 torch，对追捕者、出口、逃逸者的数量没有限制。
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from pursuit_env import ScenarioError, WorldView

__all__ = ["MatchingPlan", "make_plan", "MatchingPursuers", "MatchingEvader", "FixedExitEvader"]

VARIANTS = ("paper", "code")


@dataclass(frozen=True)
class MatchingPlan:
    """某一时刻的匹配结果。

    exits      出口，按逃逸方最早到达步数升序（并列时按节点编号升序）
    tau        出口 -> 逃逸方最早到达步数
    coverable  追捕者 -> 它守得住的出口（保持 exits 的顺序）
    guards     出口 -> 被指派去守它的追捕者（匹配上的那部分）
    targets    追捕者 -> 本步要去的节点：匹配上的去自己的出口；有边但没匹配上的去它守得住的
               第一个出口；一个出口都守不住的去追最近的逃逸者
    chasing    追捕者 -> 它在追的逃逸者（只含一个出口都守不住的追捕者）
    in_time    逃逸方在剩余步数内到得了的出口（tau 不超过剩余步数）
    open_exits in_time 里没有任何追捕者守得住的出口。非空时，走最短路的逃逸者必定能从中逃脱
    """

    exits: Tuple[int, ...]
    tau: Dict[int, int]
    coverable: Dict[int, Tuple[int, ...]]
    guards: Dict[int, int]
    targets: Dict[int, int]
    chasing: Dict[int, int]
    in_time: Tuple[int, ...]
    open_exits: Tuple[int, ...]

    @property
    def sealed(self) -> bool:
        """是否“必封”：逃逸方在时限内到得了的每个出口，都分到了一名不同的、来得及的追捕者。

        时限内一个出口都到不了时也算必封。没有自由逃逸者时为 False。
        """
        return bool(self.exits) and all(x in self.guards for x in self.in_time)


def _cover_steps(view: WorldView, pursuer: int, node: int) -> int:
    """追捕者把 node 纳入抓捕范围最少需要几步。"""
    return max(0, view.graph.distance(view.position(pursuer), node) - view.capture_radius(pursuer))


def _min_cost_assignment(cost: List[List[int]]) -> List[int]:
    """匈牙利算法：行数不超过列数，给每一行分配一个不同的列，使总代价最小。返回每一行分到的列。"""
    n, m = len(cost), len(cost[0])
    inf = float("inf")
    u, v = [0] * (n + 1), [0] * (m + 1)
    owner, way = [0] * (m + 1), [0] * (m + 1)       # owner[j]：列 j 当前分给哪一行（从 1 计）
    for i in range(1, n + 1):
        owner[0] = i
        j0 = 0
        best = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = owner[j0], inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < best[j]:
                        best[j], way[j] = cur, j0
                    if best[j] < delta:
                        delta, j1 = best[j], j
            for j in range(m + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    best[j] -= delta
            j0 = j1
            if owner[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            owner[j0] = owner[j1]
            j0 = j1
    columns = [0] * n
    for j in range(1, m + 1):
        if owner[j]:
            columns[owner[j] - 1] = j - 1
    return columns


def make_plan(view: WorldView, variant: str = "paper") -> MatchingPlan:
    """按当前快照计算匹配方案。没有自由逃逸者时返回空方案。

    variant="paper"  按论文的描述：先去掉没人守得住的出口，再对剩下的出口按顺序匹配
    variant="code"   按原代码的行为：不去掉，匹配在第一个配不上的出口处停止。
                     离逃逸者最近的出口没人守得住时，一个出口都不会被正式指派
    """
    if variant not in VARIANTS:
        raise ScenarioError(f"variant 只能是 {VARIANTS} 之一")
    graph = view.graph
    pursuers = view.pursuers()
    evaders = view.active_evaders()
    if not evaders:
        return MatchingPlan((), {}, {p: () for p in pursuers}, {}, {}, {}, (), ())

    evader_nodes = [view.position(e) for e in evaders]
    tau = {x: min(graph.distance(v, x) for v in evader_nodes) for x in graph.exits}
    exits = tuple(sorted(graph.exits, key=lambda x: (tau[x], x)))
    coverable = {p: tuple(x for x in exits if _cover_steps(view, p, x) <= tau[x]) for p in pursuers}
    covered = {x for xs in coverable.values() for x in xs}
    remaining = view.max_steps - view.step
    in_time = tuple(x for x in exits if tau[x] <= remaining)
    open_exits = tuple(x for x in in_time if x not in covered)

    # 按顺序逐个加入出口，用增广路维护最大匹配；第一个配不上的出口处停止
    order = [x for x in exits if x in covered] if variant == "paper" else list(exits)
    guard_of: Dict[int, int] = {}      # 出口 -> 追捕者
    exit_of: Dict[int, int] = {}       # 追捕者 -> 出口

    def augment(x: int, seen: set) -> bool:
        for p in pursuers:
            if x not in coverable[p] or p in seen:
                continue
            seen.add(p)
            if p not in exit_of or augment(exit_of[p], seen):
                guard_of[x], exit_of[p] = p, x
                return True
        return False

    matched: List[int] = []
    for x in order:
        if not augment(x, set()):
            break
        matched.append(x)

    # 这些出口怎么分给追捕者通常不止一种分法：取总步数最少的一种，避免舍近求远的交叉指派
    if matched:
        big = 10 ** 9
        cost = [[_cover_steps(view, p, x) if x in coverable[p] else big for p in pursuers] for x in matched]
        columns = _min_cost_assignment(cost)
        guard_of = {x: pursuers[j] for x, j in zip(matched, columns)}
        exit_of = {p: x for x, p in guard_of.items()}

    targets: Dict[int, int] = {}
    chasing: Dict[int, int] = {}
    for p in pursuers:
        if p in exit_of:
            targets[p] = exit_of[p]
        elif coverable[p]:
            targets[p] = coverable[p][0]
        else:   # 一个出口都守不住：追最近的逃逸者（按进入抓捕范围所需步数，并列取标识小的）
            prey = min(evaders, key=lambda e: (_cover_steps(view, p, view.position(e)), e))
            chasing[p] = prey
            targets[p] = view.position(prey)
    return MatchingPlan(exits, tau, coverable, guard_of, targets, chasing, in_time, open_exits)


class MatchingPursuers:
    """EPG 匹配启发式的追捕方。团队算法：把同一个对象绑定给全部追捕者。

        team = MatchingPursuers()
        env.bind_role(Role.PURSUER, team)

    每一步按当前位置重新匹配。守出口的追捕者走到“出口进入自己抓捕范围”为止，之后原地不动；
    它是确定性的，而且封住出口后不会主动去抓人（在“超时算追捕方成功”的约定下这没有问题）。
    """

    def __init__(self, variant: str = "paper") -> None:
        if variant not in VARIANTS:
            raise ScenarioError(f"variant 只能是 {VARIANTS} 之一")
        self.variant = variant
        self._view: Optional[WorldView] = None
        self._plan: Optional[MatchingPlan] = None

    def reset(self, view: WorldView, agent_id: int, rng: random.Random) -> None:
        self._view = self._plan = None

    def plan(self, view: WorldView) -> MatchingPlan:
        """本步的匹配方案（同一个快照只算一次）。"""
        if self._view is not view:
            self._plan = make_plan(view, self.variant)
            self._view = view
        return self._plan  # type: ignore[return-value]

    def __call__(self, view: WorldView, agent_id: int) -> int:
        target = self.plan(view).targets.get(agent_id)
        if target is None:
            return 0
        me = view.position(agent_id)
        chasing = agent_id in self.plan(view).chasing
        # 守出口：出口已在抓捕范围内就不动。追人：一直贴上去
        if not chasing and view.graph.distance(me, target) <= view.capture_radius(agent_id):
            return 0
        if me == target:
            return 0
        return view.node_to_action(agent_id, view.graph.next_hop(me, target))


class MatchingEvader:
    """EPG 给匹配启发式配的逃逸方参考策略。无状态，可以绑定给任意多名逃逸者，各自独立决策。

    有出口没人守得住：去其中最近的一个（优先选剩余步数内到得了的）。否则去最近的、当前不在
    任何追捕者抓捕范围内的出口（原实现是“没有追捕者站着的出口”，半径为 0 时两者相同）；
    连这样的出口也没有时原地不动（原实现在这种情况下会报错）。
    """

    def __call__(self, view: WorldView, agent_id: int) -> int:
        graph = view.graph
        me = view.position(agent_id)
        exits = sorted(graph.exits, key=lambda x: (graph.distance(me, x), x))
        open_exits = [x for x in exits
                      if all(_cover_steps(view, p, x) > graph.distance(me, x) for p in view.pursuers())]
        remaining = view.max_steps - view.step
        reachable = [x for x in open_exits if graph.distance(me, x) <= remaining]
        if open_exits:
            goal = (reachable or open_exits)[0]
        else:
            free = [x for x in exits if not view.in_capture_range(x)]
            if not free:
                return 0
            goal = free[0]
        return view.node_to_action(agent_id, graph.next_hop(me, goal))


class FixedExitEvader:
    """开局选定一个出口，沿最短路走过去，不理会追捕者。EPG 测试时用的就是这种逃逸者。

    exit_node  指定出口的节点编号；None 表示每局开始时在所有出口里随机选一个
    """

    def __init__(self, exit_node: Optional[int] = None) -> None:
        self.exit_node = exit_node
        self._goal: Dict[int, int] = {}

    def reset(self, view: WorldView, agent_id: int, rng: random.Random) -> None:
        if self.exit_node is None:
            self._goal[agent_id] = rng.choice(view.graph.exits)
        else:
            if not view.graph.is_exit(self.exit_node):
                raise ScenarioError(f"节点 {self.exit_node} 不是出口")
            self._goal[agent_id] = self.exit_node

    def __call__(self, view: WorldView, agent_id: int) -> int:
        goal = self._goal.get(agent_id, self.exit_node)
        if goal is None:
            raise ScenarioError("FixedExitEvader 没有指定出口，且没有经过 reset()")
        me = view.position(agent_id)
        return 0 if me == goal else view.node_to_action(agent_id, view.graph.next_hop(me, goal))
