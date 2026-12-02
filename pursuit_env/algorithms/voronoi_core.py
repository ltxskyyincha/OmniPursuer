"""Voronoi 博弈追捕的计算核心：封堵方案的搜索、一步矩阵博弈的打分与求解。需要 numpy；混合策略要 scipy。

算法见 voronoi_game.py 开头的说明。本模块只认节点编号和“追捕者 0..k-1”，不碰 WorldView，
方便单独测试，也方便和项目组为 GraphChase 写的原实现逐项对照：方法名、参数和计算顺序都与原实现一致，
只多了抓捕半径和对穿两处推广。半径全为 0、不发生对穿时，算出的方案、打分和策略与原实现相同（逐项对照过）。

追捕者 i 的“有效距离” eff_i(v) = d(p_i, v) − r_i：让节点 v 进入它的抓捕范围最少要走几步（可以是负数，表示已在范围内）。
原实现里凡是“追捕者到某点的步数”，这里都换成有效距离；半径为 0 时两者相同。
"""

from __future__ import annotations

import itertools
from math import prod
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..graph_map import GraphMap
from ..types import ScenarioError

__all__ = ["VoronoiGameCore", "solve_matrix_game"]

Plan = Dict[int, int]          # 追捕者编号 -> 守点


def solve_matrix_game(M: np.ndarray) -> np.ndarray:
    """零和矩阵博弈里行方（追捕方，要让值尽量小）的最优混合策略。

    解线性规划：min v，使 x^T M[:, j] <= v 对每一列 j 成立，x 在单纯形上（scipy 的 HiGHS）。
    求解失败时退回到“最坏情况最小的那些行”上的均匀分布，与原实现相同。
    """
    M = np.asarray(M, dtype=float)
    r, c = M.shape
    res = _fast_lp(M) if _FAST_LP.get("ok", True) else None
    if res is None:
        res = _linprog_lp(M)
    success, xs = res
    if not success:
        worst = M.max(axis=1)
        x = (worst <= worst.min() + 1e-12).astype(float)
        return x / x.sum()
    x = np.clip(xs[:r], 0, None)
    return x / x.sum()


def _linprog_lp(M: np.ndarray):
    """solve_matrix_game 的线性规划，用 scipy.optimize.linprog（原来的写法）。返回 (是否成功, 解)。"""
    from scipy.optimize import linprog

    r, c = M.shape
    out = linprog(np.r_[np.zeros(r), 1.0], A_ub=np.c_[M.T, -np.ones(c)], b_ub=np.zeros(c),
                  A_eq=np.r_[np.ones(r), 0.0][None, :], b_eq=[1.0],
                  bounds=[(0, None)] * r + [(None, None)], method="highs")
    return bool(out.success), out.x


_FAST_LP: dict = {}


def _fast_lp(M: np.ndarray):
    """与 _linprog_lp 相同的线性规划，直接调 scipy 自带的 HiGHS（scipy.optimize._highspy._core）：模型、选项与
    linprog(method="highs") 传给 HiGHS 的完全一样，只是不再逐项检查选项（linprog 一次约 1 ms，大半花在这上面）；
    “是否成功”也按 linprog 的规则判（HiGHS 报最优，且解在 linprog 的容差内满足约束）。第一次调用时在一组固定的博弈上
    与 linprog 逐位比较，不一致或这版 scipy 没有这个接口时返回 None，之后一直用 linprog。"""
    if "ok" not in _FAST_LP:
        _FAST_LP["ok"] = False
        try:
            rng = np.random.default_rng(12345)
            games = [np.round(rng.random((r, c)), 3) for r, c in ((3, 3), (8, 5), (12, 9), (40, 6))]
            games += [(rng.random((8, 5)) < 0.3).astype(float) for _ in range(4)] + [np.array([[0.0, 1.0], [1.0, 0.0]])]
            same = True
            for G in games:
                a, b = _linprog_lp(G), _highs_lp(G)
                same &= a[0] == b[0] and (not a[0] or np.array_equal(a[1], b[1]))
            _FAST_LP["ok"] = bool(same)
        except Exception:
            _FAST_LP["ok"] = False
    if not _FAST_LP["ok"]:
        return None
    try:
        return _highs_lp(M)
    except Exception:
        _FAST_LP["ok"] = False
        return None


def _highs_lp(M: np.ndarray):
    import scipy.optimize._highspy._core as _h
    from scipy.sparse import csc_array

    r, c = M.shape
    inf = _h.kHighsInf
    A = csc_array(np.vstack([np.c_[M.T, -np.ones(c)], np.r_[np.ones(r), 0.0][None, :]]))     # 与 linprog 相同：去掉 0
    lp = _h.HighsLp()
    lp.num_col_ = r + 1
    lp.num_row_ = c + 1
    lp.a_matrix_.num_col_ = r + 1
    lp.a_matrix_.num_row_ = c + 1
    lp.a_matrix_.format_ = _h.MatrixFormat.kColwise
    lp.col_cost_ = np.r_[np.zeros(r), 1.0]
    lp.col_lower_ = np.r_[np.zeros(r), -inf]
    lp.col_upper_ = np.full(r + 1, inf)
    lp.row_lower_ = np.r_[np.full(c, -inf), 1.0]
    lp.row_upper_ = np.r_[np.zeros(c), 1.0]
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    highs = _h._Highs()
    opts = _h.HighsOptions()                      # linprog(method="highs") 实际设的选项（其余为 None，不设）
    opts.presolve = "on"
    opts.highs_debug_level = _h.HighsDebugLevel.kHighsDebugLevelNone
    opts.log_to_console = False
    opts.output_flag = False
    opts.simplex_strategy = _h.simplex_constants.SimplexStrategy.kSimplexStrategyDual
    if highs.passOptions(opts) == _h.HighsStatus.kError or highs.passModel(lp) == _h.HighsStatus.kError:
        return False, None
    if highs.run() == _h.HighsStatus.kError or highs.getModelStatus() != _h.HighsModelStatus.kOptimal:
        return False, None
    sol = highs.getSolution()
    x = np.array(sol.col_value)
    row = np.array(sol.row_value)
    fun = highs.getInfo().objective_function_value
    # linprog 的 _check_result：容差 sqrt(1e-9) × 10，解要在界内、不等式不被违反、等式成立
    tol = np.sqrt(1e-9) * 10
    slack = np.zeros(c) - row[:c]
    con = 1.0 - row[c:]
    if np.isnan(x).any() or np.isnan(fun) or np.isnan(slack).any() or np.isnan(con).any():
        return False, x
    if (x[:r] < -tol).any() or (slack < -tol).any() or (np.abs(con) > tol).any():
        return False, x
    return True, x


class VoronoiGameCore:
    """一张地图、一组抓捕半径、一个时限上的计算核心。按状态 (e, P, tau) 缓存封堵方案和博弈策略。

    graph            地图（无权、连通）
    radii            各追捕者的抓捕半径，顺序就是追捕者编号 0..k-1
    horizon          时限 T（打分时用来缩放出口余量）
    mixed            "auto"：只在每种联合动作都可能让逃逸者必然逃脱时才解混合策略；True：总是解
    cell_weight      细分打分（出口余量、Voronoi 区域）的权重，远小于 1
    plan_budget      搜索一次封堵方案最多展开的分支数
    cache_limit      博弈策略缓存的条数上限，超过就清空
    max_joint_moves  联合动作数（各追捕者“停留 + 邻居数”的乘积）的上限，超过就报错，免得内存耗尽
    seal_first       找封堵方案前先查匹配启发式的“必封”（一次二部图匹配，不用搜索）。必封是封堵方案的特例，
                     人多时搜索可能在预算内找不到它；默认 False，与原实现相同
    game_pursuers    矩阵博弈里只让离逃逸者最近的这么多名追捕者选动作，其余的人走固定的一步（见 focused_moves）。
                     联合动作少得多、算得快，但不再是全体的最优应对；默认 None，全体都参与，与原实现相同
    stats            计数用的字典，可以和外层共用
    """

    def __init__(self, graph: GraphMap, radii: Sequence[int], horizon: int, *, mixed="auto",
                 cell_weight: float = 0.01, plan_budget: int = 3000, cache_limit: int = 20000,
                 max_joint_moves: int = 200_000, seal_first: bool = False, game_pursuers: Optional[int] = None,
                 stats: Optional[dict] = None) -> None:
        if mixed not in (True, "auto"):
            raise ValueError('mixed 只能是 True（总是解混合策略）或 "auto"（需要时才解）')
        if game_pursuers is not None and int(game_pursuers) < 1:
            raise ValueError("game_pursuers 至少是 1")
        n = graph.n_nodes
        self.graph = graph
        self.n = n
        self.nbr: List[List[int]] = [list(graph.neighbors(v)) for v in range(n)]
        width = max(1, max(len(x) for x in self.nbr))
        self.nb = np.full((n, width), n, dtype=np.int64)          # 邻居表，不足的位置填哨兵 n
        for v, row in enumerate(self.nbr):
            self.nb[v, :len(row)] = row
        self.D = np.array([graph.distances_from(v) for v in range(n)], dtype=float)
        self.eu = np.array([u for u, _ in graph.edges], dtype=np.int64)
        self.ev = np.array([v for _, v in graph.edges], dtype=np.int64)
        self.ew = np.ones(len(graph.edges))
        self.total_len = float(self.ew.sum())
        self.exit_arr = np.array(graph.exits, dtype=np.int64)
        self.exit_set = set(graph.exits)
        self.radii = np.asarray(list(radii), dtype=float)
        self.k = len(self.radii)
        self.T = int(horizon)
        self.mixed, self.cell_weight = mixed, cell_weight
        self.plan_budget, self.cache_limit = plan_budget, cache_limit
        self.max_joint_moves = max_joint_moves
        self.seal_first = bool(seal_first)
        self.game_pursuers = None if game_pursuers is None else int(game_pursuers)
        self._plans: Dict[tuple, Optional[Plan]] = {}
        self._strategies: Dict[tuple, Tuple[np.ndarray, np.ndarray]] = {}
        self._perm_cache: Dict[int, np.ndarray] = {}
        self.stats = stats if stats is not None else {}
        for key in ("plan_steps", "game_steps", "mixed_states", "game_states", "plan_budget_hit", "seal_plans"):
            self.stats.setdefault(key, 0)

    # ---- 距离 -----------------------------------------------------------------------------------
    def effective(self, P: Sequence[int]) -> np.ndarray:
        """(k, n)：追捕者 i 在 P[i] 时，让各节点进入抓捕范围最少要几步。"""
        return self.D[list(P)] - self.radii[:, None]

    def _reachable_exits(self, e: int, tau: int) -> np.ndarray:
        return self.exit_arr[self.D[e, self.exit_arr] <= tau]

    def pursuer_field(self, joint: np.ndarray) -> Optional[np.ndarray]:
        """(rows, n)：每种追捕者位置下，各节点离追捕方最近的有效距离（cell_length 里的 P）。

        只和追捕者的位置有关，矩阵博弈里逃逸者的各个走法可以共用。行数乘节点数超过 2,500 万（约 200 MB）时返回 None，
        由 cell_length 分块现算。
        """
        joint = np.atleast_2d(joint)
        if len(joint) * self.n > 25_000_000:
            return None
        out = np.empty((len(joint), self.n))
        chunk = max(1, 4_000_000 // max(1, joint.shape[1] * self.n))
        for s in range(0, len(joint), chunk):
            out[s:s + chunk] = (self.D[joint[s:s + chunk]] - self.radii[None, :, None]).min(axis=1)
        return out

    def cell_length(self, e: int, joint: np.ndarray, field: Optional[np.ndarray] = None) -> np.ndarray:
        """逃逸者 Voronoi 区域的长度：图上（含边的内部）离逃逸者严格比离每名追捕者的抓捕范围都近的点。

        joint 的每一行是一种追捕者位置（节点编号）。沿边 (u, v)（长 w）离 u 为 s 的点：逃逸者的距离是
        min(a_u + s, a_v + w − s)，追捕方的有效距离是 min(P_u + s, P_v + w − s)，P 取各追捕者有效距离的最小值。
        逃逸者占的是开区间 (lo, hi)：lo = 0（若 a_u < P_u），否则 (a_v + w − P_u) / 2；hi = w（若 a_v < P_v），
        否则 (P_v + w − a_u) / 2。与原实现相同，只是 P 减去了半径。按行分块计算，省内存。
        field 是 pursuer_field(joint) 的结果（可选），给了就不再重算 P，结果相同。
        """
        joint = np.atleast_2d(joint)
        a = self.D[e]
        au, av, w = a[self.eu], a[self.ev], self.ew
        out = np.empty(len(joint))
        chunk = max(1, 4_000_000 // max(1, joint.shape[1] * self.n))
        for s in range(0, len(joint), chunk):
            if field is None:
                pm = (self.D[joint[s:s + chunk]] - self.radii[None, :, None]).min(axis=1)     # (rows, n)
            else:
                pm = field[s:s + chunk]
            pu, pv = pm[:, self.eu], pm[:, self.ev]
            lo = np.where(au < pu, 0.0, (av + w - pu) / 2)
            hi = np.where(av < pv, w, (pv + w - au) / 2)
            out[s:s + chunk] = np.clip(np.minimum(hi, w) - np.maximum(lo, 0.0), 0.0, None).sum(axis=1)
        return out

    # ---- 封堵方案 -------------------------------------------------------------------------------
    def _min_guard_walk(self, e: int, tau: int, blocked: np.ndarray, cost: np.ndarray):
        """从 e 出发、步数不超过 tau、避开 blocked、走到某个出口的路线里，经过“代价 1 的节点”最少的一条。

        返回 (路线, 经过的代价 1 节点数)；一个出口都走不到时返回 None。逐层动态规划，与原实现相同（见 _guard_walk）。
        """
        return self._guard_walk(self._walk_area(e, tau), tau, blocked, cost)

    def _walk_area(self, e: int, tau: int):
        """_guard_walk 只用得着从 e 出发 tau 步内到得了的节点（更远的节点每一层都到不了）：这些节点（按编号）、它们之间的
        邻居表（邻居的顺序不变，范围外的邻居和补位都记作哨兵）、范围内的出口（按 exit_arr 的顺序）和 e 的位置。"""
        area = np.flatnonzero(self.D[e] <= tau)
        m = len(area)
        pos = np.full(self.n + 1, m, dtype=np.int64)
        pos[area] = np.arange(m)
        ex = pos[self.exit_arr]
        return area, pos[self.nb[area]], ex[ex < m], int(pos[e])

    def _guard_walk(self, area_info, tau: int, blocked: np.ndarray, cost: np.ndarray):
        """_min_guard_walk 的计算，area_info 是 _walk_area(e, tau)。与原实现的逐层动态规划逐项相同：第 layer 层每个节点取
        上一层邻居里代价最小的（并列取邻居表里靠前的），被挡住的节点到不了；出口按层从小到大、同层按 exit_arr 的顺序取第一个
        严格更好的；路线从选中的出口沿“上一层代价最小的邻居”倒推。只是只算范围内的节点，父节点只在倒推时对路线上的节点求。"""
        area, nb, ex, pe = area_info
        big = 1 << 30
        m = len(area)
        step_cost = np.where(blocked[area], big, cost[area])        # 被挡住：加上 big，等于到不了
        cur = np.full(m + 1, big, dtype=np.int64)                    # 最后一位是哨兵
        cur[pe] = 0
        layers = []
        best, best_layer, best_j = big, 0, -1
        for layer in range(1, tau + 1):
            layers.append(cur)
            cur = cur.copy()
            cur[:m] = np.minimum(layers[-1][nb].min(axis=1) + step_cost, big)
            if len(ex):
                at = cur[ex]
                j = int(at.argmin())
                if at[j] < best:
                    best, best_layer, best_j = int(at[j]), layer, j
                if best == 0:
                    break
        if best_j < 0:
            return None
        v = int(ex[best_j])
        walk = [int(area[v])]
        for layer in range(best_layer, 0, -1):
            row = nb[v]
            v = int(row[int(layers[layer - 1][row].argmin())])
            walk.append(int(area[v]))
        return walk[::-1], best

    def find_plan(self, e: int, P: Tuple[int, ...], tau: int) -> Optional[Plan]:
        """封堵方案 {追捕者编号: 守点}。

        守点集合 S 要满足：逃逸者在 tau 步内去任何出口的每条路线都经过 S；每个守点都能被分到它的追捕者
        不晚于逃逸者地纳入抓捕范围（eff_i(v) <= d(e, v)）；每名追捕者至多守一个点。

        返回 {}：对局对追捕方已经有了结果（逃逸者已在抓捕范围内，或 tau 步内到不了任何出口）；
        返回 None：没找到方案。搜索：找一条经过“可守节点”最少的逃逸路线，分别尝试由某名追捕者守住它上面的
        某个可守节点，再重复。方案存在时一定能找到，除非展开的分支数超过 plan_budget（计入 stats）。
        """
        key = (e, P, tau)
        if key in self._plans:
            return self._plans[key]
        eff = self.effective(P)
        if (eff[:, e] <= 0).any() or len(self._reachable_exits(e, tau)) == 0:
            self._plans[key] = {}
            return {}
        k = len(P)
        guard = [eff[i] <= self.D[e] for i in range(k)]
        horizon = min(tau, self.n - 1)          # 更长的路线去掉回路后不会更差，结果与按 tau 搜索相同
        seen: set = set()
        budget = [self.plan_budget]
        area = self._walk_area(e, horizon)
        walks: dict = {}                        # (守点集合, 已用的追捕者) -> (路线, 可守节点)：不同的分支常常要同一条路线

        def rec(S: dict, used: frozenset):
            fs = frozenset(S.items())
            if fs in seen or budget[0] <= 0:
                return None
            seen.add(fs)
            budget[0] -= 1
            wkey = (frozenset(S), used)
            if wkey not in walks:
                blocked = np.zeros(self.n, bool)
                if S:
                    blocked[list(S)] = True
                g_any = np.zeros(self.n, bool)
                for i in range(k):
                    if i not in used:
                        g_any |= guard[i]
                g_any[e] = False
                walks[wkey] = (self._guard_walk(area, horizon, blocked, g_any.astype(np.int64)), g_any)
            res, g_any = walks[wkey]
            unused = [i for i in range(k) if i not in used]
            if res is None:
                return {i: v for v, i in S.items()}
            walk, count = res
            if count == 0:
                return None
            for v in dict.fromkeys(walk):
                if g_any[v]:
                    for i in unused:
                        if guard[i][v]:
                            r = rec({**S, v: i}, used | {i})
                            if r is not None:
                                return r
            return None

        plan = rec({}, frozenset())
        if plan is None and budget[0] <= 0:
            self.stats["plan_budget_hit"] += 1
        if len(self._plans) >= 200000:
            self._plans.clear()
        self._plans[key] = plan
        return plan

    def seal_plan(self, e: int, P: Tuple[int, ...], tau: int) -> Optional[Plan]:
        """匹配启发式的“必封”写成封堵方案：tau 步内够得着的每个出口各分一名不同的、不晚于逃逸者到的追捕者。

        守点集合就是这些出口，所以是 find_plan 意义下的封堵方案，只是不用搜索（二部图匹配）。
        返回值与 find_plan 相同：{} 表示对局对追捕方已有结果，None 表示不是必封。
        """
        eff = self.effective(P)
        reach = self._reachable_exits(e, tau)
        if (eff[:, e] <= 0).any() or len(reach) == 0:
            return {}
        if len(reach) > self.k:
            return None
        ok = eff[:, reach] <= self.D[e, reach][None, :]            # (k, r)：追捕者 i 来得及守出口 j
        match = [-1] * self.k                                         # 追捕者 i 守的出口下标

        def augment(j: int, seen: List[bool]) -> bool:                # 增广路
            for i in range(self.k):
                if ok[i, j] and not seen[i]:
                    seen[i] = True
                    if match[i] < 0 or augment(match[i], seen):
                        match[i] = j
                        return True
            return False

        for j in range(len(reach)):
            if not augment(j, [False] * self.k):
                return None
        self.stats["seal_plans"] += 1
        return {i: int(reach[j]) for i, j in enumerate(match) if j >= 0}

    def certified_plan(self, e: int, P: Tuple[int, ...], tau: int) -> Optional[Plan]:
        """必胜证书：seal_first 时先查必封，不是必封再搜封堵方案；否则只搜封堵方案（与原实现相同）。

        找到的方案照着走（plan_steps），不论逃逸者怎么走都会被抓到或撑到时限。
        """
        if self.seal_first:
            plan = self.seal_plan(e, P, tau)
            if plan is not None:
                return plan
        return self.find_plan(e, P, tau)

    def plan_steps(self, plan: Plan, e: int, P: Tuple[int, ...]) -> List[List[int]]:
        """按方案走时，每名追捕者下一步可去的节点：守点的人沿最短路走向守点、到了就等着；其余的人沿最短路追逃逸者。"""
        out = []
        for i, p in enumerate(P):
            target = plan.get(i, e)
            if p == target:
                out.append([p])
            else:
                out.append([u for u in self.nbr[p] if self.D[u, target] == self.D[p, target] - 1])
        return out

    # ---- 一步矩阵博弈 ---------------------------------------------------------------------------
    def _assignments(self, r: int) -> np.ndarray:
        """k 名追捕者分到 r 个出口（一人至多一个）的全部分法，每行是各出口分到的追捕者编号。按 r 缓存。"""
        if r not in self._perm_cache:
            self._perm_cache[r] = np.array(list(itertools.permutations(range(self.k), r)), dtype=np.int64).reshape(-1, r)
        return self._perm_cache[r]

    def focused_moves(self, e: int, P: Tuple[int, ...], tau: int) -> Dict[int, int]:
        """game_pursuers 名离逃逸者最近的追捕者（按有效距离，并列取编号小的）参与博弈；返回其余每人固定走的下一个节点。

        其余的人：tau 步内够得着的出口按逃逸者的步数从近到远，每个出口分给还没分到、来得及守它的人里最快的一个，
        沿最短路走过去，到了就等着；分不到出口的人沿最短路追逃逸者。最短路不止一条时取编号最小的下一个节点。
        """
        eff = self.effective(P)
        order = sorted(range(self.k), key=lambda i: (eff[i, e], i))
        rest = order[self.game_pursuers:]
        target: Dict[int, int] = {}
        free = set(rest)
        for x in sorted(self._reachable_exits(e, tau).tolist(), key=lambda x: (self.D[e, x], x)):
            cand = [i for i in free if eff[i, x] <= self.D[e, x]]
            if cand:
                i = min(cand, key=lambda i: (eff[i, x], i))
                target[i] = int(x)
                free.discard(i)
        fixed: Dict[int, int] = {}
        for i in rest:
            goal, p = target.get(i, e), P[i]
            fixed[i] = p if p == goal else min(u for u in self.nbr[p] if self.D[u, goal] == self.D[p, goal] - 1)
        return fixed

    def joint_moves(self, P: Tuple[int, ...], fixed: Optional[Dict[int, int]] = None) -> np.ndarray:
        """追捕方全部联合动作（各自停留或走到一个邻居），每行是走完后各追捕者所在节点。

        fixed：{追捕者编号: 下一个节点}，这些人只有这一种走法（focused_moves 的结果）。
        """
        options = [[fixed[i]] if fixed and i in fixed else [p] + self.nbr[p] for i, p in enumerate(P)]
        count = prod(len(o) for o in options)
        if count > self.max_joint_moves:
            raise ScenarioError(f"联合动作有 {count} 种，超过上限 {self.max_joint_moves}：追捕者太多或节点度数太高，"
                                "这个算法逐一枚举联合动作，不适合这样的规模")
        return np.array(list(itertools.product(*options)), dtype=np.int64).reshape(count, len(P))

    def leaf_values(self, e: int, P: Tuple[int, ...], e2: int, joint: np.ndarray, tau2: int,
                    field: Optional[np.ndarray] = None) -> np.ndarray:
        """双方走完一步后的局面打分（逃逸者的角度，0 到 1，越大对追捕方越不利）。

        逃逸者从 e 走到 e2，追捕者从 P 走到 joint 的各行，之后还剩 tau2 步：
          0  逃逸者被抓（进入抓捕范围，或与半径为 0 的追捕者对穿）、tau2 步内到不了任何出口，
             或者追捕者能一对一地分到每个够得着的出口且都不晚于逃逸者
          1  逃逸者在出口上（没被抓），或者有个够得着的出口，逃逸者比每名追捕者都先到
          其余为细分打分 cell_weight × (level + 0.5 × cell) / (2T + 1)：level 是 T 减出口余量（只在追捕者
          不少于够得着的出口时计算：最好的一对一分配里最紧的出口，逃逸者步数减追捕者步数，截到 [−T, 0]），
          cell 是逃逸者 Voronoi 区域占全图边长的比例

        Voronoi 区域最费时，只给需要细分打分的行算；field 是 pursuer_field(joint)（可选，逃逸者各走法共用）。
        结果与逐行全算相同。
        """
        rows, k = joint.shape
        caught = ((self.D[joint, e2] - self.radii[None, :]) <= 0).any(axis=1)
        if e2 != e:                    # 对穿：半径为 0 的追捕者从 e2 走到 e，同时逃逸者从 e 走到 e2
            P_arr = np.asarray(P, dtype=np.int64)
            swap = (self.radii[None, :] == 0) & (P_arr[None, :] == e2) & (joint == e)
            caught |= swap.any(axis=1)
        if e2 in self.exit_set:
            return np.where(caught, 0.0, 1.0)
        reach = self._reachable_exits(e2, tau2)
        if len(reach) == 0:
            return np.zeros(rows)
        de = self.D[e2, reach]                                          # (r,)
        dp = self.D[:, reach][joint] - self.radii[None, :, None]        # (rows, k, r)
        surely_escape = (de[None, :] < dp.min(axis=1)).any(axis=1)
        r = len(reach)
        slack = de[None, None, :] - dp                                   # 追捕者 i 来得及守出口 j 当且仅当 >= 0
        if k >= r:
            # 最好的一对一分配里最紧的出口：对每种分配取各出口余量的最小值，再在各种分配里取最大。
            # 所有分配一次算完（与逐个分配循环的结果相同），行多时分块，省内存
            perms = self._assignments(r)                                 # (分配数, r)
            cols = np.arange(r)[None, :]
            margin = np.empty(rows)
            step = max(1, 4_000_000 // (len(perms) * r))
            for s in range(0, rows, step):
                margin[s:s + step] = slack[s:s + step][:, perms, cols].min(axis=2).max(axis=1)
            guarded = margin >= 0
            margin = np.minimum(np.clip(margin, -self.T, self.T), 0)
        else:
            guarded = np.zeros(rows, bool)
            margin = np.zeros(rows)                                      # 没法一对一分配：只比 Voronoi 区域
        level = self.T - margin                                          # T .. 2T
        v = np.where(caught, 0.0, np.where(surely_escape, 1.0, np.where(guarded, 0.0, -1.0)))
        need = v < 0                                                     # 只有这些行用得上细分打分
        if need.any():
            if self.total_len > 0:
                cell = self.cell_length(e2, joint[need], None if field is None else field[need]) / self.total_len
            else:
                cell = np.zeros(int(need.sum()))
            v[need] = self.cell_weight * (level[need] + 0.5 * cell) / (2 * self.T + 1)
        return v

    def game_strategy(self, e: int, P: Tuple[int, ...], tau: int) -> Tuple[np.ndarray, np.ndarray]:
        """没有封堵方案时追捕方的出招：(联合动作, 概率)。

        行是联合动作，列是逃逸者下一步所在节点（停留或走到邻居），格子是 leaf_values。完全相同的行合并后：
        若每一行的最坏情况都是 1（怎么走都可能让逃逸者必然逃脱），或 mixed=True，就解最优混合策略；
        否则取最坏情况最小的那些行，均匀随机。一行的概率平分给与它相同的各个联合动作。
        """
        key = (e, P, tau)
        if key in self._strategies:
            return self._strategies[key]
        fixed = self.focused_moves(e, P, tau) if self.game_pursuers is not None and self.game_pursuers < self.k else None
        joint = self.joint_moves(P, fixed)
        cols = [e] + self.nbr[e]
        field = self.pursuer_field(joint)
        M = np.stack([self.leaf_values(e, P, c, joint, tau - 1, field) for c in cols], axis=1)     # (rows, cols)
        uniq, inv = np.unique(np.round(M, 9), axis=0, return_inverse=True)
        inv = inv.ravel()
        need_mix = self.mixed is True or uniq.max(axis=1).min() >= 1.0 - 1e-9
        if need_mix and len(uniq) > 1:
            x = solve_matrix_game(uniq)
        else:
            worst = uniq.max(axis=1)
            x = (worst <= worst.min() + 1e-12).astype(float)
            x /= x.sum()
        counts = np.bincount(inv, minlength=len(uniq))
        p = np.clip(x[inv] / counts[inv], 0, None)
        p /= p.sum()
        support = np.flatnonzero(p > 1e-9)
        res = (joint[support], p[support] / p[support].sum())
        self.stats["game_states"] += 1
        if need_mix and (x > 1e-6).sum() > 1:
            self.stats["mixed_states"] += 1
        if len(self._strategies) >= self.cache_limit:
            self._strategies.clear()
        self._strategies[key] = res
        return res
