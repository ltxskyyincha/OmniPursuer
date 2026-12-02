"""引擎：唯一持有可变状态的模块，驱动时间步循环。

单步结算顺序固定为：移动 -> 抓捕 -> 逃脱 -> 终止检查。
"""

from __future__ import annotations

import operator
import random
import warnings
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from . import rules as _rules
from .graph_map import GraphMap
from .recorder import Recorder
from .types import (
    AgentSpec,
    CaptureEvent,
    EscapeEvent,
    EvaderOutcome,
    EvaderStatus,
    IllegalActionError,
    IllegalActionWarning,
    PolicyError,
    Result,
    Role,
    RuleConfig,
    ScenarioError,
    ScenarioWarning,
    TerminationReason,
)
from .view import AgentInfo, StepRecord, WorldView

Policy = Callable[[WorldView, int], int]

_MISSING = object()


class PursuitEnv:
    """图上追逃运行环境。

    典型用法::

        env = PursuitEnv(gmap, rules=RuleConfig(max_steps=50), seed=0)
        p0 = env.add_agent(Role.PURSUER, start=3)
        e0 = env.add_agent(Role.EVADER, start=24)
        env.bind(p0, greedy_pursuer)
        env.bind(e0, shortest_path_evader)
        result = env.run()
    """

    def __init__(self, graph: GraphMap, rules: RuleConfig, seed: Optional[int] = None) -> None:
        if not isinstance(graph, GraphMap):
            raise TypeError("graph 必须是 GraphMap")
        if not isinstance(rules, RuleConfig):
            raise TypeError("rules 必须是 RuleConfig")
        self._graph = graph
        self._rules = rules
        self._seed: Optional[int] = self._check_seed(seed)
        self._agents: List[AgentSpec] = []
        self._policies: Dict[int, Policy] = {}

        # 以下为一局之内的可变状态，由 reset() 初始化
        self._started = False
        self._episode_seed: Optional[int] = None
        self._step = 0
        self._positions: Dict[int, Optional[int]] = {}
        self._statuses: Dict[int, EvaderStatus] = {}
        self._outcomes: Dict[int, EvaderOutcome] = {}
        self._reason: Optional[TerminationReason] = None
        self._recorder: Optional[Recorder] = None
        self._view: Optional[WorldView] = None

    # ------------------------------------------------------------------ #
    # 配置：角色
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_seed(seed: Optional[int]) -> Optional[int]:
        if seed is None:
            return None
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed 必须是整数或 None")
        return seed

    def _validate_spec(self, role: Role, start: Optional[int],
                       capture_radius: Optional[int]) -> Optional[int]:
        if not isinstance(role, Role):
            raise ScenarioError("role 必须是 Role.PURSUER 或 Role.EVADER")
        if start is not None:
            if isinstance(start, bool) or not isinstance(start, int) \
                    or not 0 <= start < self._graph.n_nodes:
                raise ScenarioError(f"初始节点 {start!r} 不存在")
        if role is Role.EVADER:
            if capture_radius is not None:
                raise ScenarioError("逃逸者不能设置抓捕半径")
            return None
        radius = 0 if capture_radius is None else capture_radius
        if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
            raise ScenarioError("抓捕半径必须是非负整数")
        return radius

    def add_agent(
        self,
        role: Role,
        start: Optional[int] = None,
        capture_radius: Optional[int] = None,
        name: str = "",
    ) -> int:
        """添加一个角色，返回它的标识（按添加顺序从 0 开始分配）。

        start           初始节点；None 表示每局开始时按种子随机抽取
        capture_radius  追捕者的抓捕半径（非负整数，默认 0）；逃逸者不能设置
        """
        radius = self._validate_spec(role, start, capture_radius)
        agent_id = len(self._agents)
        self._agents.append(AgentSpec(agent_id, role, start, radius, name))
        self._started = False   # 配置变了，当前这一局作废，需要重新 reset
        return agent_id

    def set_agents(self, specs: Iterable[Any]) -> Tuple[int, ...]:
        """一次性设置全部角色，替换已有配置并清空算法绑定。

        specs 的每一项可以是 AgentSpec，也可以是含 role / start / capture_radius / name 的字典。
        返回新分配的标识。
        """
        new_agents: List[AgentSpec] = []
        for item in specs:
            if isinstance(item, AgentSpec):
                role, start, radius, name = item.role, item.start, item.capture_radius, item.name
            elif isinstance(item, Mapping):
                role = item["role"]
                if isinstance(role, str):
                    role = Role(role)
                start = item.get("start")
                radius = item.get("capture_radius")
                name = item.get("name", "")
            else:
                raise ScenarioError(f"无法识别的角色配置：{item!r}")
            radius = self._validate_spec(role, start, radius)
            new_agents.append(AgentSpec(len(new_agents), role, start, radius, name))
        self._agents = new_agents
        self._policies = {}
        self._started = False
        return tuple(a.id for a in new_agents)

    @property
    def agents(self) -> Tuple[AgentSpec, ...]:
        return tuple(self._agents)

    def _ids(self, role: Role) -> Tuple[int, ...]:
        return tuple(a.id for a in self._agents if a.role is role)

    # ------------------------------------------------------------------ #
    # 配置：算法
    # ------------------------------------------------------------------ #
    def _check_agent_id(self, agent_id: int) -> None:
        if isinstance(agent_id, bool) or not isinstance(agent_id, int) \
                or not 0 <= agent_id < len(self._agents):
            raise ScenarioError(f"角色 {agent_id!r} 不存在")

    def bind(self, agent_id: int, policy: Policy) -> None:
        """为一个角色绑定算法：签名为 policy(view, agent_id) -> int 的可调用对象。"""
        self._check_agent_id(agent_id)
        if not callable(policy):
            raise ScenarioError("算法必须是可调用对象")
        self._policies[agent_id] = policy
        self._started = False

    def bind_role(self, role: Role, policy: Policy) -> None:
        """为某一类角色全部绑定同一个算法对象。"""
        ids = self._ids(role)
        if not ids:
            raise ScenarioError(f"还没有 {role.value} 角色")
        for agent_id in ids:
            self.bind(agent_id, policy)

    def policy_of(self, agent_id: int) -> Optional[Policy]:
        """角色当前绑定的算法；没有绑定时返回 None。"""
        self._check_agent_id(agent_id)
        return self._policies.get(agent_id)

    def unbound_agents(self) -> Tuple[int, ...]:
        """还没有绑定算法的角色标识。"""
        return tuple(a.id for a in self._agents if a.id not in self._policies)

    # ------------------------------------------------------------------ #
    # 只读属性
    # ------------------------------------------------------------------ #
    @property
    def graph(self) -> GraphMap:
        return self._graph

    @property
    def rules(self) -> RuleConfig:
        return self._rules

    @property
    def seed(self) -> Optional[int]:
        """最近一局实际使用的主种子；尚未 reset 时为构造时传入的值。"""
        return self._episode_seed if self._episode_seed is not None else self._seed

    @property
    def done(self) -> bool:
        return self._started and self._reason is not None

    @property
    def step_count(self) -> int:
        return self._step

    @property
    def recorder(self) -> Recorder:
        self._require_started()
        return self._recorder  # type: ignore[return-value]

    def _require_started(self) -> None:
        if not self._started:
            raise ScenarioError("请先调用 reset()（或直接调用 run()）")

    # ------------------------------------------------------------------ #
    # 一局的开始
    # ------------------------------------------------------------------ #
    def reset(self, seed: Optional[int] = None) -> WorldView:
        """开始新的一局，返回初始快照。

        seed 不为 None 时替换环境的主种子；环境从未指定过种子时随机生成一个并写入记录。
        """
        seed = self._check_seed(seed)
        if seed is not None:
            self._seed = seed
        if self._seed is None:
            self._seed = random.SystemRandom().randrange(2 ** 32)
        self._episode_seed = self._seed

        pursuers, evaders = self._ids(Role.PURSUER), self._ids(Role.EVADER)
        if not pursuers or not evaders:
            raise ScenarioError("至少需要 1 名追捕者和 1 名逃逸者")

        # 初始位置：显式指定的直接使用；未指定的按主种子抽取。
        # 抽取顺序固定（先追捕者、后逃逸者，各自按标识升序），保证可复现。
        rng = random.Random(self._seed)
        radii = self._radii()
        all_nodes = list(self._graph.nodes)
        positions: Dict[int, Optional[int]] = {
            a.id: a.start for a in self._agents if a.start is not None
        }
        # 随机抽取的追捕者尽量不把已指定位置的逃逸者罩进自己的抓捕范围
        fixed_evaders = [positions[eid] for eid in evaders if eid in positions]
        for pid in pursuers:
            if pid not in positions:
                clear = [
                    v for v in all_nodes
                    if all(self._graph.distance(v, node) > radii[pid] for node in fixed_evaders)  # type: ignore[arg-type]
                ]
                positions[pid] = rng.choice(clear or all_nodes)
        # 随机抽取的逃逸者尽量避开出口和所有追捕者的抓捕范围，免得一开局就结束
        normal_nodes = [v for v in all_nodes if not self._graph.is_exit(v)]
        safe_nodes = [
            v for v in normal_nodes
            if all(self._graph.distance(positions[pid], v) > radii[pid] for pid in pursuers)  # type: ignore[arg-type]
        ]
        candidates = safe_nodes or normal_nodes or all_nodes
        for eid in evaders:
            if eid not in positions:
                positions[eid] = rng.choice(candidates)

        conflicts = _rules.initial_conflicts(self._graph, radii, positions, evaders)  # type: ignore[arg-type]
        if conflicts and not self._rules.settle_on_reset:
            raise ScenarioError("初始配置不合法（settle_on_reset=False）：" + "；".join(conflicts))
        for message in conflicts:   # 会在初始结算里立即被捕或逃脱：可以运行，但值得提醒
            warnings.warn(message, ScenarioWarning, stacklevel=2)

        self._step = 0
        self._positions = positions
        self._statuses = {eid: EvaderStatus.ACTIVE for eid in evaders}
        self._outcomes = {}
        self._reason = None
        self._recorder = Recorder({
            "map": self._graph.to_dict(),
            "agents": [
                {"id": a.id, "role": a.role.value, "start": positions[a.id],
                 "capture_radius": a.capture_radius, "name": a.name}
                for a in self._agents
            ],
            "rules": self._rules.to_dict(),
            "seed": self._seed,
        })
        self._started = True

        # 初始结算：没有发生移动，只做范围检查（prev=None）和逃脱检查
        events: Tuple = ()
        if self._rules.settle_on_reset:
            events = self._apply_settlement(prev=None)
        self._recorder._add(StepRecord(0, self._positions, {}, events))
        self._reason = _rules.check_termination(self._statuses, 0, self._rules.max_steps)
        self._view = None
        view = self.view()
        self._finish_if_done()

        # 每局开始时调用算法的 reset 钩子（如果有）。每个角色一个独立的随机数发生器。
        for agent_id in sorted(self._policies):
            hook = getattr(self._policies[agent_id], "reset", None)
            if callable(hook):
                hook(view, agent_id, random.Random(self._seed * 1_000_003 + agent_id + 1))
        return view

    def _radii(self) -> Dict[int, int]:
        return {a.id: a.capture_radius for a in self._agents if a.role is Role.PURSUER}  # type: ignore[misc]

    # ------------------------------------------------------------------ #
    # 结算
    # ------------------------------------------------------------------ #
    def _apply_settlement(self, prev: Optional[Mapping[int, Optional[int]]]) -> Tuple:
        new_status, events = _rules.settle(
            self._graph, self._radii(), prev, self._positions, self._statuses, self._step
        )
        for event in events:
            if isinstance(event, CaptureEvent):
                self._outcomes[event.evader] = EvaderOutcome(
                    EvaderStatus.CAPTURED, event.step, event.node, event.method, event.pursuers
                )
            elif isinstance(event, EscapeEvent):
                self._outcomes[event.evader] = EvaderOutcome(
                    EvaderStatus.ESCAPED, event.step, event.node
                )
            self._positions[event.evader] = None   # 退出游戏，不再占据任何节点
        self._statuses = new_status
        return events

    def _finish_if_done(self) -> None:
        if self._reason is not None and self._recorder is not None \
                and self._recorder.result is None:
            self._recorder._finish(self.result())

    # ------------------------------------------------------------------ #
    # 快照
    # ------------------------------------------------------------------ #
    def view(self) -> WorldView:
        """当前时刻的只读快照。同一步内多次调用返回同一个对象。"""
        self._require_started()
        if self._view is None or self._view.step != self._step:
            infos = tuple(
                AgentInfo(
                    id=a.id,
                    role=a.role,
                    position=self._positions[a.id],
                    status=self._statuses.get(a.id),
                    capture_radius=a.capture_radius,
                    name=a.name,
                )
                for a in self._agents
            )
            self._view = WorldView(
                step=self._step,
                max_steps=self._rules.max_steps,
                graph=self._graph,
                rules=self._rules,
                agents=infos,
                history=self._recorder._history_view(),  # type: ignore[union-attr]
            )
        return self._view

    # ------------------------------------------------------------------ #
    # 单步
    # ------------------------------------------------------------------ #
    def _resolve_action(self, agent_id: int, raw: Any, notes: List[str],
                        error: Optional[BaseException] = None) -> int:
        """校验动作编号。非法时按 on_illegal 处理。"""
        node = self._positions[agent_id]
        degree = self._graph.degree(node)  # type: ignore[arg-type]
        problem: Optional[str] = None
        if error is not None:
            problem = f"算法抛出异常 {type(error).__name__}: {error}"
        elif raw is _MISSING:
            problem = "没有提供动作"
        elif isinstance(raw, bool):
            problem = f"动作必须是整数，得到 {raw!r}"
        else:
            try:
                action = operator.index(raw)
            except TypeError:
                problem = f"动作必须是整数，得到 {raw!r}"
            else:
                if 0 <= action <= degree:
                    return action
                problem = f"动作 {action} 超出合法范围 0..{degree}"

        message = f"第 {self._step + 1} 步，角色 {agent_id}（节点 {node}）：{problem}"
        if self._rules.on_illegal == "raise":
            if error is not None:
                raise PolicyError(message) from error
            raise IllegalActionError(message)
        warnings.warn(message + "；已改为原地停留", IllegalActionWarning, stacklevel=4)
        notes.append(message + "；已改为原地停留")
        return 0

    def step(self, actions: Optional[Mapping[int, int]] = None) -> WorldView:
        """推进一个时间步，返回新的快照。

        actions 为 None：由引擎调用已绑定的算法取得动作；
        actions 为字典：使用外部传入的动作（角色标识 -> 动作编号），
        必须覆盖全部追捕者和仍然自由的逃逸者。两种方式走同一套结算代码。
        """
        self._require_started()
        if self._reason is not None:
            raise ScenarioError("本局已经结束，请重新 reset()")

        view = self.view()
        acting = view.acting_agents()
        notes: List[str] = []
        chosen: Dict[int, int] = {}

        if actions is None:
            for agent_id in acting:
                policy = self._policies.get(agent_id)
                if policy is None:
                    raise ScenarioError(f"角色 {agent_id} 没有绑定算法")
                try:
                    raw = policy(view, agent_id)
                except Exception as exc:   # 算法自身的异常，按 on_illegal 处理
                    chosen[agent_id] = self._resolve_action(agent_id, None, notes, error=exc)
                else:
                    chosen[agent_id] = self._resolve_action(agent_id, raw, notes)
        else:
            for key in actions:
                self._check_agent_id(key)
            for agent_id in acting:
                raw = actions.get(agent_id, _MISSING)
                chosen[agent_id] = self._resolve_action(agent_id, raw, notes)

        # 所有角色同时移动
        prev = dict(self._positions)
        for agent_id, action in chosen.items():
            if action:
                node = prev[agent_id]
                self._positions[agent_id] = self._graph.neighbors(node)[action - 1]  # type: ignore[arg-type]

        # 抓捕 -> 逃脱 -> 终止检查
        self._step += 1
        events = self._apply_settlement(prev=prev)
        self._recorder._add(StepRecord(self._step, self._positions, chosen, events, notes))  # type: ignore[union-attr]
        self._reason = _rules.check_termination(self._statuses, self._step, self._rules.max_steps)
        self._finish_if_done()
        return self.view()

    # ------------------------------------------------------------------ #
    # 整局
    # ------------------------------------------------------------------ #
    def run(self, seed: Optional[int] = None) -> Result:
        """从初始配置开始完整运行一局，返回结果。可以重复调用。"""
        unbound = list(self.unbound_agents())
        if unbound:
            raise ScenarioError(f"以下角色没有绑定算法：{unbound}")
        self.reset(seed)
        while self._reason is None:
            self.step()
        return self.result()

    def result(self) -> Result:
        """本局的结果；尚未结束时报错。"""
        self._require_started()
        if self._reason is None:
            raise ScenarioError("本局尚未结束")
        outcomes: Dict[int, EvaderOutcome] = {}
        for eid, status in self._statuses.items():
            if eid in self._outcomes:
                outcomes[eid] = self._outcomes[eid]
            else:   # 超时未决
                outcomes[eid] = EvaderOutcome(status, None, self._positions[eid])
        return Result(self._reason, self._step, outcomes, self._episode_seed)  # type: ignore[arg-type]
