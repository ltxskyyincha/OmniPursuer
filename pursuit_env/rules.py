"""规则结算：抓捕、逃脱、终止。

全部是不依赖引擎的纯函数，不含随机性，也不依赖节点或角色的处理顺序。
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple, Union

from .graph_map import GraphMap
from .types import (
    CaptureEvent,
    CaptureMethod,
    EscapeEvent,
    EvaderStatus,
    TerminationReason,
)

Event = Union[CaptureEvent, EscapeEvent]


def capturing_pursuers(
    graph: GraphMap,
    radii: Mapping[int, int],
    prev: Optional[Mapping[int, Optional[int]]],
    curr: Mapping[int, Optional[int]],
    evader: int,
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """返回 (范围检查命中的追捕者, 对穿检查命中的追捕者)，均按标识升序。"""
    e_now = curr[evader]
    in_range: List[int] = []
    swapped: List[int] = []
    for pid in sorted(radii):
        p_now = curr[pid]
        radius = radii[pid]
        # 范围检查：适用于所有追捕者。半径为 0 时就是同节点。
        if graph.distance(p_now, e_now) <= radius:
            in_range.append(pid)
            continue
        # 对穿检查：只对半径为 0 的追捕者做。半径 >= 1 时，对穿之后双方相邻，
        # 距离为 1，上面的范围检查已经覆盖。
        if radius == 0 and prev is not None:
            p_before, e_before = prev[pid], prev[evader]
            if p_before != p_now and p_before == e_now and p_now == e_before:
                swapped.append(pid)
    return tuple(in_range), tuple(swapped)


def settle(
    graph: GraphMap,
    radii: Mapping[int, int],
    prev: Optional[Mapping[int, Optional[int]]],
    curr: Mapping[int, Optional[int]],
    statuses: Mapping[int, EvaderStatus],
    step: int,
) -> Tuple[Dict[int, EvaderStatus], Tuple[Event, ...]]:
    """一次结算：先抓捕，后逃脱。

    graph     地图
    radii     追捕者标识 -> 抓捕半径
    prev      移动前各角色的位置；为 None 表示没有发生移动（初始结算），此时不做对穿检查
    curr      移动后各角色的位置
    statuses  逃逸者标识 -> 状态
    step      本次结算对应的步数，写入事件

    返回 (新的逃逸者状态, 事件元组)。事件按“先抓捕后逃脱、同类按逃逸者标识升序”排列。
    """
    new_status = dict(statuses)
    captures: List[Event] = []
    escapes: List[Event] = []

    # 抓捕结算
    for eid in sorted(statuses):
        if statuses[eid] is not EvaderStatus.ACTIVE:
            continue
        in_range, swapped = capturing_pursuers(graph, radii, prev, curr, eid)
        if in_range or swapped:
            new_status[eid] = EvaderStatus.CAPTURED
            method = CaptureMethod.RANGE if in_range else CaptureMethod.SWAP
            captures.append(CaptureEvent(
                step=step,
                evader=eid,
                node=curr[eid],
                method=method,
                pursuers=tuple(sorted(in_range + swapped)),
            ))

    # 逃脱结算：抓捕之后仍自由且位于出口
    for eid in sorted(statuses):
        if new_status[eid] is EvaderStatus.ACTIVE and graph.is_exit(curr[eid]):
            new_status[eid] = EvaderStatus.ESCAPED
            escapes.append(EscapeEvent(step=step, evader=eid, node=curr[eid]))

    return new_status, tuple(captures + escapes)


def check_termination(
    statuses: Mapping[int, EvaderStatus], step: int, max_steps: int
) -> Optional[TerminationReason]:
    """返回终止原因；尚未结束时返回 None。"""
    values = list(statuses.values())
    if all(s is EvaderStatus.CAPTURED for s in values):
        return TerminationReason.ALL_CAPTURED
    if not any(s is EvaderStatus.ACTIVE for s in values):
        return TerminationReason.ALL_RESOLVED
    if step >= max_steps:
        return TerminationReason.TIMEOUT
    return None


def initial_conflicts(
    graph: GraphMap,
    radii: Mapping[int, int],
    positions: Mapping[int, int],
    evaders: Tuple[int, ...],
) -> List[str]:
    """列出初始配置中会在开局结算里立即触发事件的情况（供校验和告警使用）。"""
    problems: List[str] = []
    for eid in evaders:
        node = positions[eid]
        hit = [pid for pid in sorted(radii)
               if graph.distance(positions[pid], node) <= radii[pid]]
        if hit:
            problems.append(f"逃逸者 {eid}（节点 {node}）开局即处于追捕者 {hit} 的抓捕范围内")
        elif graph.is_exit(node):
            problems.append(f"逃逸者 {eid} 开局即位于出口节点 {node}")
    return problems
