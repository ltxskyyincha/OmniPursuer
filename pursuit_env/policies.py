"""内置算法。

算法是签名为 ``policy(view, agent_id) -> int`` 的可调用对象：
输入只读快照和自己的标识，输出动作编号（0 = 停留，k = 移动到第 k 个邻居）。

这些实现同时也是接口用法的示例：无状态算法写成普通函数，
需要记忆或随机数的算法写成带 ``__call__`` 和 ``reset`` 的类。
"""

from __future__ import annotations

import random
from typing import Dict

from .view import WorldView

__all__ = [
    "stay",
    "RandomWalk",
    "greedy_pursuer",
    "shortest_path_evader",
    "cautious_evader",
]


def stay(view: WorldView, agent_id: int) -> int:
    """始终原地停留。适用于任何角色。"""
    return 0


class RandomWalk:
    """在合法动作中均匀随机选择。适用于任何角色。

    一个实例可以绑定给多个角色；每个角色使用引擎在每局开始时
    通过 ``reset`` 传入的独立随机数发生器，因此同一种子下结果可复现。
    """

    def __init__(self) -> None:
        self._rngs: Dict[int, random.Random] = {}

    def reset(self, view: WorldView, agent_id: int, rng: random.Random) -> None:
        self._rngs[agent_id] = rng

    def __call__(self, view: WorldView, agent_id: int) -> int:
        rng = self._rngs.get(agent_id)
        if rng is None:   # 没有经过引擎的 reset（例如被别的算法直接调用）
            rng = self._rngs[agent_id] = random.Random(agent_id)
        return rng.choice(view.legal_actions(agent_id))


def greedy_pursuer(view: WorldView, agent_id: int) -> int:
    """追捕者：沿最短路追向最近的自由逃逸者（距离相同取标识最小者）。"""
    me = view.position(agent_id)
    targets = [view.position(e) for e in view.active_evaders()]
    if not targets:
        return 0
    goal = min(targets, key=lambda v: view.graph.distance(me, v))
    return view.node_to_action(agent_id, view.graph.next_hop(me, goal))


def shortest_path_evader(view: WorldView, agent_id: int) -> int:
    """逃逸者：沿最短路前往最近的出口（距离相同取编号最小的出口），不理会追捕者。"""
    me = view.position(agent_id)
    goal = min(view.graph.exits, key=lambda x: view.graph.distance(me, x))
    return view.node_to_action(agent_id, view.graph.next_hop(me, goal))


def cautious_evader(view: WorldView, agent_id: int) -> int:
    """逃逸者：优先去“自己能抢先到达”的出口；没有则远离追捕者。

    出口 x 是安全的，当且仅当自己到 x 的步数小于每名追捕者把 x 纳入抓捕范围
    所需的步数（追捕者到 x 的距离减去其抓捕半径）。抓捕先于逃脱，所以必须严格小于。

    没有安全出口时，在“停留或移动到邻居”中选择离抓捕范围最远的节点；
    并列时选离最近出口更近的，再并列选编号最小的。
    """
    graph = view.graph
    me = view.position(agent_id)

    safe = [x for x in graph.exits if graph.distance(me, x) < view.capture_margin(x)]
    if safe:
        goal = min(safe, key=lambda x: (graph.distance(me, x), x))
        return view.node_to_action(agent_id, graph.next_hop(me, goal))

    def score(node: int):
        to_exit = min(graph.distance(node, x) for x in graph.exits)
        return (-view.capture_margin(node), to_exit, node)

    best = min((me,) + graph.neighbors(me), key=score)
    return view.node_to_action(agent_id, best)
