"""只读快照：算法的唯一输入。

快照每步生成一次，所有算法共享同一个对象。它提供全局信息，不做可见范围过滤；
算法认为自己不该知道的数据，不读即可。所有字段都是不可变结构，试图修改会抛出异常。
"""

from __future__ import annotations

from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Optional, Sequence, Tuple

from .graph_map import GraphMap
from .types import EvaderStatus, Role, RuleConfig, ScenarioError


@dataclass(frozen=True)
class AgentInfo:
    """快照中一个角色的信息。

    position        当前节点；已被捕或已逃脱的逃逸者为 None（不再占据任何节点）
    status          逃逸者的状态；追捕者恒为 None
    capture_radius  追捕者的抓捕半径；逃逸者恒为 None
    """

    id: int
    role: Role
    position: Optional[int]
    status: Optional[EvaderStatus]
    capture_radius: Optional[int]
    name: str = ""

    @property
    def in_game(self) -> bool:
        return self.position is not None


@dataclass(frozen=True)
class StepRecord:
    """一个时间步结束时的记录。

    step       步数；0 表示初始状态（含初始结算）
    positions  各角色在本步结束时的位置（已退出的逃逸者为 None）
    actions    本步各角色执行的动作编号；初始状态为空
    events     本步发生的抓捕与逃脱事件
    notes      本步的告警说明（例如被改为停留的非法动作）
    """

    step: int
    positions: Mapping[int, Optional[int]]
    actions: Mapping[int, int]
    events: Tuple = ()
    notes: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "positions", MappingProxyType(dict(self.positions)))
        object.__setattr__(self, "actions", MappingProxyType(dict(self.actions)))
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "notes", tuple(self.notes))

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "positions": {str(k): v for k, v in sorted(self.positions.items())},
            "actions": {str(k): v for k, v in sorted(self.actions.items())},
            "events": [e.to_dict() for e in self.events],
            "notes": list(self.notes),
        }


class ReadOnlySequence(SequenceABC):
    """对列表的只读包装：可以索引、切片、遍历，不能修改。"""

    __slots__ = ("_items", "_length")

    def __init__(self, items: Sequence, length: Optional[int] = None) -> None:
        self._items = items
        # 固定长度：快照生成之后底层列表继续增长，也不会影响这份快照看到的历史
        self._length = len(items) if length is None else length

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self._items[i] for i in range(*index.indices(self._length)))
        if index < 0:
            index += self._length
        if not 0 <= index < self._length:
            raise IndexError("history 索引越界")
        return self._items[index]

    def __repr__(self) -> str:
        return f"<history: {self._length} 条记录>"


@dataclass(frozen=True)
class WorldView:
    """某一时刻的全局只读快照。"""

    step: int
    max_steps: int
    graph: GraphMap
    rules: RuleConfig
    agents: Tuple[AgentInfo, ...]
    history: Sequence[StepRecord] = field(default=(), repr=False)

    # -- 角色查询 ----------------------------------------------------------- #
    def agent(self, agent_id: int) -> AgentInfo:
        if isinstance(agent_id, bool) or not isinstance(agent_id, int) \
                or not 0 <= agent_id < len(self.agents):
            raise ScenarioError(f"角色 {agent_id!r} 不存在")
        return self.agents[agent_id]

    def position(self, agent_id: int) -> Optional[int]:
        """角色当前所在节点；已退出游戏的逃逸者返回 None。"""
        return self.agent(agent_id).position

    def role(self, agent_id: int) -> Role:
        return self.agent(agent_id).role

    def status(self, agent_id: int) -> Optional[EvaderStatus]:
        """逃逸者的状态；追捕者返回 None。"""
        return self.agent(agent_id).status

    def capture_radius(self, agent_id: int) -> Optional[int]:
        """追捕者的抓捕半径；逃逸者返回 None。"""
        return self.agent(agent_id).capture_radius

    def pursuers(self) -> Tuple[int, ...]:
        return tuple(a.id for a in self.agents if a.role is Role.PURSUER)

    def evaders(self) -> Tuple[int, ...]:
        """所有逃逸者（不论状态）。"""
        return tuple(a.id for a in self.agents if a.role is Role.EVADER)

    def active_evaders(self) -> Tuple[int, ...]:
        """仍然自由的逃逸者。"""
        return tuple(a.id for a in self.agents if a.status is EvaderStatus.ACTIVE)

    def acting_agents(self) -> Tuple[int, ...]:
        """本步需要给出动作的角色：全部追捕者和仍然自由的逃逸者。"""
        return tuple(a.id for a in self.agents if a.in_game)

    # -- 动作编号 ----------------------------------------------------------- #
    def _node_of(self, agent_id: int) -> int:
        node = self.agent(agent_id).position
        if node is None:
            raise ScenarioError(f"角色 {agent_id} 已退出游戏，没有可用动作")
        return node

    def legal_actions(self, agent_id: int) -> Tuple[int, ...]:
        """当前合法的动作编号：0 为停留，k 为移动到第 k 个邻居（邻居按编号升序）。"""
        return tuple(range(self.graph.degree(self._node_of(agent_id)) + 1))

    def action_mask(self, agent_id: int) -> Tuple[bool, ...]:
        """长度为 max_degree + 1 的合法动作掩码，供定长离散动作空间使用。"""
        n_legal = self.graph.degree(self._node_of(agent_id)) + 1
        return tuple(a < n_legal for a in range(self.graph.max_degree + 1))

    def action_to_node(self, agent_id: int, action: int) -> int:
        """动作编号 -> 目标节点。"""
        node = self._node_of(agent_id)
        neighbors = self.graph.neighbors(node)
        if isinstance(action, bool) or not isinstance(action, int) \
                or not 0 <= action <= len(neighbors):
            raise ValueError(f"角色 {agent_id} 在节点 {node} 没有动作 {action!r}")
        return node if action == 0 else neighbors[action - 1]

    def node_to_action(self, agent_id: int, target: int) -> int:
        """目标节点 -> 动作编号；target 不是当前节点或其邻居时报错。"""
        node = self._node_of(agent_id)
        if target == node:
            return 0
        neighbors = self.graph.neighbors(node)
        try:
            return neighbors.index(target) + 1
        except ValueError:
            raise ValueError(
                f"节点 {target!r} 不是角色 {agent_id} 所在节点 {node} 的邻居"
            ) from None

    # -- 抓捕范围 ----------------------------------------------------------- #
    def capture_margin(self, node: int) -> int:
        """节点 node 距离“被某名追捕者的抓捕范围覆盖”还差多少步。

        取所有追捕者中 (到 node 的距离 - 抓捕半径) 的最小值；结果 <= 0 表示
        node 当前已在抓捕范围内。
        """
        return min(
            self.graph.distance(a.position, node) - a.capture_radius
            for a in self.agents if a.role is Role.PURSUER
        )

    def in_capture_range(self, node: int) -> bool:
        """节点 node 当前是否处于某名追捕者的抓捕范围内。"""
        return self.capture_margin(node) <= 0
