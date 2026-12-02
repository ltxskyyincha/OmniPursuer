"""博弈的上限：每组初始局面在“双方都走得最好”时是哪一类，给“任何追捕策略最多能守住多少”定上下界。

规则与 epg.exploit 相同（1 名逃逸者、抓捕半径 0、同时行动、先判抓捕后判逃脱、时限 T，撑到时限算追捕方成功）。
记 V 为这组初始局面的博弈值，即双方都走得最好（都可以随机出招）时逃逸者的逃脱概率。每组正好是下面三类之一：

* 必逃（V = 1）：让逃逸者每一步先走、追捕方看到再走，逃逸者仍然一定逃得掉。那么在同时行动里照同一套走法也一定逃掉，
  任何追捕策略（含随机策略）都守不住这一组。
* 必守（V = 0）：让追捕方每一步先走、逃逸者看到再走，追捕方仍然一定守得住。那么有一个确定性的追捕策略，
  面对任何逃逸者都守得住。反过来，确定性策略面对最佳响应逃逸者时，逃逸者等于每一步都看得到它怎么走，
  所以确定性策略能守住的组正好就是这一类。
* 要靠随机（0 < V < 1）：其余的组。确定性策略在最佳响应面前一定守不住，随机策略最多守住 1 − V。

为什么只有这三类：V = 0 时，追捕方的最优策略在每个会走到的局面上，支撑里的每个动作都必须守住，任取其一就是确定性策略；
V = 1 时逃逸者一方同理。

两种判定都是与或搜索加记忆，局面记为 (逃逸者, 排好序的追捕者, 已走步数)（追捕者半径相同，可以互换）。剪枝都是有证明的：

* 追捕方赢：Voronoi 的必胜证书（必封或封堵方案，pursuit_env.algorithms.voronoi_core），先后手对它都不影响；
  到不了出口、被抓、撑到时限。
* 逃逸者赢：到达出口；“必逃”局面，即有个时限内到得了的出口，逃逸者比每名追捕者都严格先到
  （由三角不等式，沿最短路走途中不会被抓，也不会被对穿，先后手都一样）。

搜索顺序只影响快慢，不影响结果（在小图上与不剪枝的穷举对照过）。

人多时（7 人以上）全队的联合动作太多，可以用 focus 只放开离逃逸者最近的几人（见 Solver）：判出的必守对完整的队伍也成立，
判出的“不必守”只说明缩小后的队伍守不住。
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .exploit import Game, SearchLimit

__all__ = ["Solver", "LOST", "HELD", "MIXED", "classify"]

LOST, HELD, MIXED = "lost", "held", "mixed"          # 必逃、必守、要靠随机

Key = Tuple[int, Tuple[int, ...], int]
SEAL_CHECK_LIMIT = 5_000    # 结局表里判“走完一步后必封”：分法数 × 出口数不超过它时枚举一对一分配（6 人以内总是这样），超过时用 Hall 定理
HALL_MAX_EXITS = 12         # Hall 定理要看够得着的出口的全部子集：出口超过这么多时不判必封（人数不少于出口数才可能必封，所以只在 13 人以上）
MARGIN_FLOOR = -4           # 用 Hall 定理判时，余量只分 0、-1、-2、-3 和更差（记 -4）

_POP16 = sum(((np.arange(1 << 16) >> b) & 1) for b in range(16)).astype(np.int16)   # 16 位整数里 1 的个数


def _popcount(x: np.ndarray, bits: int) -> np.ndarray:
    """非负整数数组 x（x < 2 ** bits）的二进制里 1 的个数。"""
    out = _POP16[x & 0xFFFF]
    for shift in range(16, bits, 16):
        out = out + _POP16[(x >> shift) & 0xFFFF]
    return out


def _hall(ok: np.ndarray) -> np.ndarray:
    """ok[b, i, j]：第 b 行里追捕者 i 来得及守出口 j，形状 (行数, k, r)。返回每行能不能给每个出口各分一名不同的追捕者。

    Hall 定理：能这样分，当且仅当任取几个出口，守得了其中至少一个的追捕者不少于取的出口数。全部 2^r 个子集按出口逐个加倍列出，
    计算量与分法数 k! / (k − r)! 无关。"""
    n, k, r = ok.shape
    good = np.zeros(n, bool)
    cand = np.flatnonzero(ok.any(axis=1).all(axis=1))           # 每个出口至少有一个人守得了，才可能分得开
    if not len(cand):
        return good
    cover = (ok[cand].astype(np.int64) << np.arange(k, dtype=np.int64)[None, :, None]).sum(axis=1)   # (候选行, r)，按位
    union = np.zeros((len(cand), 1 << r), dtype=np.int64)
    for j in range(r):
        h = 1 << j
        union[:, h:2 * h] = union[:, :h] | cover[:, j:j + 1]
    good[cand] = (_popcount(union, k) >= _POP16[:1 << r][None, :]).all(axis=1)
    return good


def _hall_levels(slack: np.ndarray, floor: int = MARGIN_FLOOR) -> np.ndarray:
    """最好的一对一分配里最紧的出口余量，截到 [floor, 0]。slack[b, i, j] 是追捕者 i 对出口 j 的余量（逃逸者步数减追捕者步数）。

    余量都不小于 θ 的分配存在，当且仅当只用余量不小于 θ 的边时 Hall 定理成立；θ 从 0 往下逐个试，0 就是必封。"""
    level = np.full(len(slack), float(floor))
    todo = np.arange(len(slack))
    for th in range(0, floor, -1):
        if not len(todo):
            break
        good = _hall(slack[todo] >= th)
        level[todo[good]] = th
        todo = todo[~good]
    return level


class Solver:
    """一张地图、一组追捕者人数、一个时限上的两种判定。追捕者的抓捕半径都是 0。

    evader_escapes(e, P)   逃逸者先走、追捕方看到再走时，逃逸者能不能一定逃掉（真 = 必逃）
    pursuers_hold(e, P)    追捕方先走、逃逸者看到再走时，追捕方能不能一定守住（真 = 必守）

    max_states 与 deadline 限制一次判定展开的局面数和时间，超过时抛出 SearchLimit；记忆在同一个对象里跨判定保留。

    focus  只让离逃逸者最近的这么多名追捕者自由选走法，其余的人每步按规则走：守分到的出口或追逃逸者，与
           VoronoiGamePursuers 的 game_pursuers 相同（voronoi_core.focused_moves）。规则走法是全队走法的一种，所以这样判出的
           必守对完整的队伍也成立，选出的走法照样一定守得住；判出的“不必守”只说明缩小后的队伍守不住。
           None（默认）或不少于人数时全体自由，与原来相同

    seal_enum_limit、margin_floor  结局表里判“走完一步后必封”的做法（见 outcomes）：分法数 × 出口数不超过 seal_enum_limit 时枚举一对一分配，
           否则用 Hall 定理，余量截到 [margin_floor, 0]。None（默认）时取模块里的 SEAL_CHECK_LIMIT（5,000）、MARGIN_FLOOR（-4），
           与第一到三版相同。两种判法的结论相同，只影响快慢和搜索顺序（必守局面上选中的走法可能不同）。
           实测余量排搜索顺序很要紧：6 人时也改用 Hall 定理（seal_enum_limit 64），
           结局表便宜了，余量截断后展开的局面却多五成，总用时多三成
    """

    def __init__(self, graph, n_pursuers: int, horizon: int = 10, plan_budget: int = 3000,
                 focus: Optional[int] = None, seal_enum_limit: Optional[int] = None,
                 margin_floor: Optional[int] = None) -> None:
        from pursuit_env.algorithms.voronoi_core import VoronoiGameCore

        self.graph = graph
        self.game = Game(graph, horizon)
        self.T = int(horizon)
        self.k = int(n_pursuers)
        self.core = VoronoiGameCore(graph, [0] * self.k, self.T, plan_budget=plan_budget, seal_first=True)
        self.focus = None if focus is None or int(focus) >= self.k else int(focus)
        if self.focus is not None:
            self.core.game_pursuers = self.focus
        self.seal_enum_limit = None if seal_enum_limit is None else int(seal_enum_limit)
        self.margin_floor = None if margin_floor is None else int(margin_floor)
        self.memo: Dict[str, Dict[Key, bool]] = {"evader": {}, "pursuer": {}}
        self.expanded = 0
        self._limit: Optional[Tuple[int, Optional[float]]] = None

    # ---- 一步之后的结局表 -------------------------------------------------------------------------
    def outcomes(self, e: int, P: Tuple[int, ...], joint: np.ndarray, t: int):
        """每个联合动作（joint 的行，各追捕者走完后的位置，顺序与 P 相同）对逃逸者每个去向（列）的一步结局，不合并相同的行。
        返回 (codes, margin, cols)，含义见 table。

        “走完一步后必封”：分法数 × 出口数不超过 SEAL_CHECK_LIMIT（或 seal_enum_limit）时枚举追捕者到出口的一对一分配，同时得到
        余量（最好的分配里最紧的出口）；人多、出口多时分法太多（10 人 10 个出口有 360 万种），改用 Hall 定理判，余量截到
        [MARGIN_FLOOR（或 margin_floor）, 0]（只拿来排顺序）。两种判法的结论相同。用哪种只看人数和出口数，与 joint 有多少行无关，
        所以同一个联合动作的结局总是一样。
        """
        core = self.core
        cols = [e] + core.nbr[e]
        tau2 = self.T - (t + 1)
        Parr = np.asarray(P, dtype=np.int64)
        rows = len(joint)
        limit = SEAL_CHECK_LIMIT if self.seal_enum_limit is None else self.seal_enum_limit
        floor = MARGIN_FLOOR if self.margin_floor is None else self.margin_floor
        codes = np.empty((rows, len(cols)), dtype=np.int8)
        margin = np.zeros((rows, len(cols)))
        for j, e2 in enumerate(cols):
            caught = (joint == e2).any(axis=1)
            if e2 != e:
                caught |= ((Parr[None, :] == e2) & (joint == e)).any(axis=1)
            if e2 in core.exit_set:
                codes[:, j] = np.where(caught, 0, 1)
                continue
            reach = core._reachable_exits(e2, tau2)                   # 时限内到得了的出口（tau2 = 0 时为空）
            if len(reach) == 0:
                codes[:, j] = 0                                       # 撑到时限，或者到不了任何出口
                continue
            de = core.D[e2, reach]                                    # (r,)
            r = len(reach)
            n_assign = math.perm(self.k, r) if self.k >= r else 0
            enum = 0 < n_assign and n_assign * r <= limit
            hall = 0 < n_assign and not enum and r <= HALL_MAX_EXITS
            perms = core._assignments(r) if enum else None
            surely = np.zeros(rows, bool)
            sealed = np.zeros(rows, bool)
            m = np.zeros(rows)
            if enum:
                step = max(1, 2_000_000 // (self.k * r * len(perms)))
            elif hall:
                step = max(1, 1_000_000 // (self.k * r + (1 << r)))
            else:
                step = max(1, 2_000_000 // (self.k * r))
            for s in range(0, rows, step):
                dp = core.D[:, reach][joint[s:s + step]]               # (块, k, r)
                surely[s:s + step] = (de[None, :] < dp.min(axis=1)).any(axis=1)   # 必逃：有个出口逃逸者严格先到
                if enum:                                              # 必封：每个出口分到一名不晚于逃逸者到的追捕者
                    slack = de[None, None, :] - dp
                    best = slack[:, perms, np.arange(r)[None, :]].min(axis=2).max(axis=1)
                    sealed[s:s + step] = best >= 0
                    m[s:s + step] = best
                elif hall:                                            # 同上，用 Hall 定理判；没抓到、不必逃的行才要判
                    need = np.flatnonzero(~caught[s:s + step] & ~surely[s:s + step])
                    if len(need):
                        level = _hall_levels(de[None, None, :] - dp[need], floor)
                        sealed[s + need] = level >= 0
                        m[s + need] = level
                else:                                                 # 人比出口少，封不住。余量只拿来排顺序
                    m[s:s + step] = (de[None, :] - dp.min(axis=1)).min(axis=1) - self.T
            codes[:, j] = np.where(caught, 0, np.where(surely, 1, np.where(sealed, 0, 2)))
            margin[:, j] = m
        return codes, margin, cols

    def table(self, e: int, P: Tuple[int, ...], t: int, with_moves: bool = False):
        """局面 (e, P, t) 上双方各走一步后的结局。返回 (下一步各追捕者位置（行，已排序、去重）, 逃逸者去向（列）,
        codes, margin)。codes[i, j]：0 追捕方赢，1 逃逸者赢，2 未分胜负（要往下搜）。margin 是未分胜负格子上
        “最好的一对一分配里最紧的出口余量”，越大对追捕方越有利，只用来排搜索顺序。
        with_moves 为真时再返回每行对应的一种实际走法（第 i 名追捕者从 P[i] 走到哪里）。
        有 focus 时只有最近的 focus 人自由选，其余的人走规则给的那一步。

        追捕方的不同联合动作走到同一组位置、结局也相同时，只留一个（对穿与谁从哪走到哪有关，所以结局一起比较）。
        """
        core = self.core
        fixed = core.focused_moves(e, P, self.T - t) if self.focus is not None else None
        joint = core.joint_moves(P, fixed=fixed)                     # (rows, k)，未排序：对穿要看谁从哪来
        codes, margin, cols = self.outcomes(e, P, joint, t)
        nxt = np.sort(joint, axis=1)
        _, first = np.unique(np.hstack([nxt, codes.astype(np.int64)]), axis=0, return_index=True)
        first = np.sort(first)
        if with_moves:
            return nxt[first], cols, codes[first], margin[first], joint[first]
        return nxt[first], cols, codes[first], margin[first]

    def hold_move(self, e: int, P: Sequence[int], t: int) -> Tuple[int, ...]:
        """必守局面上一步保证守住的全队走法（各追捕者的下一个节点，顺序与 P 相同）。

        要先对开局调用过 pursuers_hold 且结果为真；之后照这个走法走，逃逸者怎么走，下一个局面都还是必守的。
        有必胜证书的局面照证书的方案走一步，其余取一行“每种去向都是追捕方赢或已证明必守”的走法。
        """
        order = sorted(range(len(P)), key=lambda i: (P[i], i))
        Ps = tuple(int(P[i]) for i in order)
        memo = self.memo["pursuer"]
        plan = self.core.certified_plan(e, Ps, self.T - t)
        if plan is not None:                  # 有证书（包括结局表里记作“必封”、没有往下搜的局面）
            moves = [int(step[0]) for step in self.core.plan_steps(plan, e, Ps)]
        elif not memo.get((e, Ps, t)):
            raise ValueError(f"局面 {(e, Ps, t)} 没有被证明必守")
        else:
            nxt, cols, codes, _, joint = self.table(e, Ps, t, with_moves=True)
            nxt_list, t1 = nxt.tolist(), t + 1
            for i in range(len(nxt)):
                child = tuple(nxt_list[i])
                if all(c == 0 or (c == 2 and memo.get((cols[j], child, t1)) is True) for j, c in enumerate(codes[i].tolist())):
                    moves = [int(v) for v in joint[i]]
                    break
            else:
                raise RuntimeError(f"局面 {(e, Ps, t)} 记作必守，却找不到保证守住的走法")
        out = [0] * len(P)
        for rank, i in enumerate(order):
            out[i] = moves[rank]
        return tuple(out)

    # ---- 计数与上限 -------------------------------------------------------------------------------
    def _tick(self) -> None:
        self.expanded += 1
        if self._limit is not None:
            max_states, deadline = self._limit
            if self.expanded > max_states or (deadline is not None and self.expanded % 64 == 0 and time.time() > deadline):
                raise SearchLimit(f"超过上限：展开 {self.expanded} 个局面")

    def _certified(self, e: int, P: Tuple[int, ...], t: int) -> bool:
        return self.core.certified_plan(e, P, self.T - t) is not None

    # ---- 逃逸者先走 --------------------------------------------------------------------------------
    def _evader(self, e: int, P: Tuple[int, ...], t: int) -> bool:
        key = (e, P, t)
        memo = self.memo["evader"]
        if key in memo:
            return memo[key]
        self._tick()
        if self._certified(e, P, t):
            memo[key] = False
            return False
        nxt, cols, codes, margin = self.table(e, P, t)
        result = False
        open_cols = np.flatnonzero(~(codes == 0).any(axis=0))       # 有一行是 0 的去向，追捕方照那一行应对就赢了
        if len(open_cols):
            unknown = codes[:, open_cols] == 2
            nxt_list, t1 = nxt.tolist(), t + 1
            for idx in np.argsort(unknown.sum(axis=0), kind="stable").tolist():   # 要往下搜的格子少的先试
                j = int(open_cols[idx])
                todo = np.flatnonzero(unknown[:, idx])
                todo = todo[np.argsort(-margin[todo, j], kind="stable")]           # 对追捕方最有利的应对先试，容易驳倒
                e2 = cols[j]
                children = [tuple(nxt_list[i]) for i in todo.tolist()]
                if any(memo.get((e2, c, t1)) is False for c in children):       # 先看记忆里有没有已知的反例
                    continue
                if all(self._evader(e2, c, t1) for c in children):
                    result = True
                    break
        memo[key] = result
        return result

    # ---- 追捕方先走 --------------------------------------------------------------------------------
    def _pursuer(self, e: int, P: Tuple[int, ...], t: int) -> bool:
        key = (e, P, t)
        memo = self.memo["pursuer"]
        if key in memo:
            return memo[key]
        self._tick()
        if self._certified(e, P, t):
            memo[key] = True
            return True
        nxt, cols, codes, margin = self.table(e, P, t)
        result = False
        open_rows = np.flatnonzero(~(codes == 1).any(axis=1))       # 有一格是 1 的走法，逃逸者照那一格应对就逃了
        if len(open_rows):
            mask = codes[open_rows] == 2
            unknown = mask.sum(axis=1)
            keyed = np.where(mask, margin[open_rows], np.inf)
            order = np.lexsort((-keyed.min(axis=1), unknown))        # 要往下搜的格子少的先试，同样少时余量大的先试
            cells = np.argsort(keyed, axis=1, kind="stable")[order].tolist()   # 每行里对追捕方最危险的去向排在前面
            nxt_list, t1 = nxt.tolist(), t + 1
            for i, n_unknown, row in zip(open_rows[order].tolist(), unknown[order].tolist(), cells):
                child = tuple(nxt_list[i])
                todo = [cols[j] for j in row[:n_unknown]]
                if any(memo.get((e2, child, t1)) is False for e2 in todo):     # 先看记忆里有没有已知的反例
                    continue
                if all(self._pursuer(e2, child, t1) for e2 in todo):
                    result = True
                    break
        memo[key] = result
        return result

    # ---- 对外 ---------------------------------------------------------------------------------------
    def _run(self, fn, e0: int, P0: Sequence[int], max_states: int, deadline: Optional[float], t: int) -> bool:
        self.expanded, self._limit = 0, (max_states, deadline)
        try:
            return fn(int(e0), tuple(sorted(int(p) for p in P0)), int(t))
        finally:
            self._limit = None

    def evader_escapes(self, e0: int, P0: Sequence[int], *, t: int = 0, max_states: int = 2_000_000,
                       deadline: Optional[float] = None) -> bool:
        """t 是已走步数（默认从开局算）。"""
        return self._run(self._evader, e0, P0, max_states, deadline, t)

    def pursuers_hold(self, e0: int, P0: Sequence[int], *, t: int = 0, max_states: int = 2_000_000,
                      deadline: Optional[float] = None) -> bool:
        """t 是已走步数（默认从开局算）。"""
        return self._run(self._pursuer, e0, P0, max_states, deadline, t)


def classify(solver: Solver, e0: int, P0: Sequence[int], *, check_lost: bool = True, check_held: bool = True,
             max_states: int = 2_000_000, seconds: Optional[float] = None) -> Dict[str, Any]:
    """一组初始局面属于哪一类：{"class": LOST / HELD / MIXED / None, "lost": 真假或 None, "held": 真假或 None, ...}。

    check_lost / check_held 为假时不判这一项（已知答案时省时间），对应的值是 None；没算完的也是 None。
    """
    out: Dict[str, Any] = {"lost": None, "held": None, "states": {}}
    t0 = time.time()
    deadline = None if seconds is None else t0 + seconds
    for name, flag, fn in (("lost", check_lost, solver.evader_escapes), ("held", check_held, solver.pursuers_hold)):
        if not flag or (name == "held" and out["lost"] is True):     # 必逃的组不可能必守
            continue
        try:
            out[name] = fn(e0, P0, max_states=max_states, deadline=deadline)
        except SearchLimit:
            out[name] = None
        out["states"][name] = solver.expanded
    if out["lost"] is True:
        out["class"] = LOST
    elif out["held"] is True:
        out["class"] = HELD
    elif out["held"] is False and out["lost"] is False:
        out["class"] = MIXED
    else:
        out["class"] = None
    out["seconds"] = round(time.time() - t0, 3)
    return out
