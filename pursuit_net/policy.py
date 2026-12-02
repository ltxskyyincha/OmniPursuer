"""用训练好的网络出招：成批决策、部署时的证书规则、环境里的团队算法，以及求最强逃逸者（分层展开，带逃脱路线）。

部署规则（评测时最强逃逸者面对的就是它）：
  1. 有必封就锁定照必封走（二部图匹配，与人数无关，约 0.03 ms）
  2. 否则搜封堵方案，预算按人数：4 人以内 3000 个分支，5 人 1000，6 人以上不搜。找到就锁定照方案走
  3. 都没有就用网络：追捕者逐个贪心解码（mode="greedy"）；或束搜索出几个候选、用价值头检查后取最稳的（mode="check"）；
     或在 check 的基础上，候选都不稳时解一个小矩阵博弈随机出招（mode="lp"）。候选都不稳时也可以改用 Voronoi 的一步矩阵博弈
     （mode="lpv"），或把 Voronoi 的候选并进网络的风险表再解（mode="lpa"），见 NetPolicy
锁定之后不论逃逸者怎么走都守得住，所以求最强逃逸者时，有证书的局面直接记 0。
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .features import GraphInfo, StateSpec, build_batch

__all__ = ["plan_budget", "load_model", "NetPolicy", "Certifier", "NetPursuers", "policy_tree", "escape_path"]

State = Tuple[int, Tuple[int, ...]]


def plan_budget(k: int) -> int:
    """搜封堵方案的预算（分支数）：人多时搜索慢、常常用完预算，只查必封。"""
    if k <= 4:
        return 3000
    if k == 5:
        return 1000
    return 0


def load_model(path, device="cpu"):
    import torch

    from .model import PursuitNet

    ck = torch.load(Path(path), map_location=device, weights_only=True)
    net = PursuitNet(**ck["config"]).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net


class NetPolicy:
    """一个网络在一张图、一组出口上的成批决策。

    decide([(e, P)], t)       -> 各追捕者的下一个节点（与 P 同序），确定性的出招方式用
    decide_dist([(e, P)], t)  -> [(各追捕者的下一个节点, 概率)]，三种出招方式都能用

    mode="greedy"：追捕者逐个取分数最高的候选。
    mode="check"：束搜索留 width 个联合动作，组成“候选 × 逃逸者去向”的风险表：被抓、撑到时限、到不了出口记 0，到出口、必逃记 1，
                  其余用价值头估计“走完以后不再必守”的概率；取最坏情况最小的那个（一样时取对数概率高的）。
    mode="lp"：风险表同上。最好的候选最坏情况不超过 lp_threshold 时与 check 相同；否则把风险表当矩阵博弈解（追捕方让
               逃逸者选得最好的那一列最小），按解出的混合策略出招。网络有必逃头时（第二版），规则判不了的格子记
               P(不必守) × (mixed_value + (1 − mixed_value) × P(必逃 | 不必守))：走进要靠随机的局面比走进必逃的局面好
    mode="lpv"：与 lp 相同，只是候选都不稳（最好的候选最坏情况超过 switch，默认同 lp_threshold）时不解网络候选上的小矩阵博弈，
               改按 Voronoi 只放开最近 game_pursuers 人的一步矩阵博弈出招（其余的人守分到的出口或追逃逸者，与
               VoronoiGamePursuers(game_pursuers=3) 的出招相同，只是不再搜封堵方案：部署规则已经查过证书）。
               Voronoi 在要靠随机的局面上比网络好（它在全部联合动作里随机），在必守的局面上不如网络（一步打分看不远）
    mode="lpa"：候选都不稳时把 Voronoi 那一步的出招（它的支撑里的联合动作）并进网络的候选，风险表照网络的算法填，再解矩阵博弈
    lpv、lpa 要在 prepare 时给图（graph）。
    """

    def __init__(self, net, device="cpu", chunk: int = 256, mode: str = "greedy", width: int = 4,
                 lp_threshold: float = 0.3, mixed_value: float = 0.5, switch: Optional[float] = None,
                 game_pursuers: int = 3) -> None:
        import torch

        if mode not in ("greedy", "check", "lp", "lpv", "lpa"):
            raise ValueError(f"不认识的出招方式 {mode!r}")
        if mode in ("lp", "lpv", "lpa"):
            import scipy.optimize  # noqa: F401  先导入（约 0.5 秒），不让第一次解矩阵博弈的那一步变慢
        self.torch = torch
        self.net = net
        self.device = torch.device(device)
        self.chunk = chunk
        self.mode, self.width, self.lp_threshold, self.mixed_value = mode, width, lp_threshold, mixed_value
        self.switch = lp_threshold if switch is None else float(switch)
        self.game_pursuers = int(game_pursuers)
        self.g: Optional[GraphInfo] = None
        self.graph = None
        self.exits: Tuple[int, ...] = ()
        self.cache: Dict[Tuple[int, Tuple[int, ...], int], List[Tuple[Tuple[int, ...], float]]] = {}
        self._vcores: Dict[int, Any] = {}
        self.stats = {"risky": 0, "states": 0}
        self.timings: Optional[Dict[str, float]] = None      # 给一个 defaultdict(float) 就按阶段累计用时（毫秒），剖析用

    def _tick(self, name: str, t0: float) -> float:
        now = time.perf_counter()
        if self.timings is not None:
            self.timings[name] += 1000 * (now - t0)
        return now

    def prepare(self, graph=None, *, info: Optional[GraphInfo] = None, exits: Optional[Sequence[int]] = None) -> None:
        if self.mode in ("lpv", "lpa") and graph is None:
            raise ValueError(f"mode={self.mode!r} 要在 prepare 时给图（Voronoi 的一步矩阵博弈要用）")
        self.g = info if info is not None else GraphInfo.from_graph(graph)
        self.exits = tuple(sorted(exits if exits is not None else graph.exits))
        self.graph = graph
        self._vcores = {}
        self.cache = {}

    def _vcore(self, k: int):
        """这张图、k 名追捕者上 Voronoi 的计算核心（只放开最近 game_pursuers 人；不搜封堵方案）。"""
        if k not in self._vcores:
            from .features import T
            from .hybrid import FastVoronoiCore

            self._vcores[k] = FastVoronoiCore(self.graph, [0] * k, T, plan_budget=0, seal_first=True,
                                              game_pursuers=min(self.game_pursuers, k))
        return self._vcores[k]

    def decide_dist(self, states: Sequence[State], t: int) -> List[List[Tuple[Tuple[int, ...], float]]]:
        from .model import to_torch

        todo = [s for s in dict.fromkeys((int(e), tuple(int(p) for p in P)) for e, P in states)
                if (s[0], s[1], t) not in self.cache]
        with self.torch.inference_mode():
            for i in range(0, len(todo), self.chunk):
                part = todo[i:i + self.chunk]
                t0 = time.perf_counter()
                specs = [StateSpec(self.g, self.exits, e, P, t) for e, P in part]
                nb = build_batch(specs, teacher=False)
                self._tick("特征", t0)
                if self.mode == "greedy":
                    picks, _ = self.net.greedy(to_torch(nb, self.device), fast=True)
                    picks = picks.cpu().numpy()
                    for b, (e, P) in enumerate(part):
                        self.cache[(e, P, t)] = [(self._nodes(P, nb["order"][b], picks[b]), 1.0)]
                else:
                    for (e, P), dist in zip(part, self._checked(part, t, nb)):
                        self.cache[(e, P, t)] = dist
        return [self.cache[(int(e), tuple(int(p) for p in P), t)] for e, P in states]

    def decide(self, states: Sequence[State], t: int) -> List[Tuple[int, ...]]:
        if self.mode in ("lp", "lpv", "lpa"):
            raise ValueError(f"{self.mode} 模式是随机策略，用 decide_dist")
        return [d[0][0] for d in self.decide_dist(states, t)]

    def _nodes(self, P, order, picks) -> Tuple[int, ...]:
        nxt = list(P)
        for j, i_p in enumerate(order[:len(P)]):
            nxt[i_p] = int(self.g.cand[P[i_p], picks[j]])
        return tuple(nxt)

    def _checked(self, part, t: int, nb) -> List[List[Tuple[Tuple[int, ...], float]]]:
        from .features import T, after_batch
        from .model import to_torch

        torch = self.torch
        t0 = time.perf_counter()
        b = to_torch(nb, self.device)
        h, g, tok = self.net.encode(b, fast=True)
        picks, score = self.net.beam(b, h, tok, g, self.width)
        picks, score = picks.cpu().numpy(), score.cpu().numpy()
        t0 = self._tick("编码与束搜索", t0)
        node_off = np.cumsum([0] + [self.g.n] * len(part))[:-1]

        def cell_values(cells: list) -> np.ndarray:
            if not cells:
                return np.zeros(0)
            q = to_torch(after_batch(self.g, self.exits, cells, node_off), self.device)
            v, lost = self.net.after_value(h, g, q, with_lost=True, fast=True)
            vals = torch.sigmoid(v).cpu().numpy()
            if self.mode in ("lp", "lpv", "lpa") and lost is not None:
                vals = vals * (self.mixed_value + (1 - self.mixed_value) * torch.sigmoid(lost).cpu().numpy())
            return vals

        def matrix(R: np.ndarray, values: np.ndarray) -> np.ndarray:
            M = R.copy()
            todo = R < 0
            if todo.any():
                M[todo] = values[(-R[todo] - 1).astype(np.int64)]
            return M

        cands: List[List[Tuple[int, ...]]] = []
        risk: List[np.ndarray] = []                       # 每个局面：候选 × 逃逸者去向的风险（数）或待估计的格子（负数）
        cells: list = []
        for bi, (e, P) in enumerate(part):
            cands.append([])
            for w in range(picks.shape[1]):
                if score[bi, w] < -1e8:
                    continue
                nxt = self._nodes(P, nb["order"][bi], picks[bi, w])
                if nxt not in cands[-1]:
                    cands[-1].append(nxt)
            risk.append(self._risk_rows(bi, e, P, cands[-1], t, cells))
        t0 = self._tick("风险表规则", t0)
        values = cell_values(cells)
        t0 = self._tick("记号与价值头", t0)
        from pursuit_env.algorithms.voronoi_core import solve_matrix_game

        out: List[Any] = []
        extra: List[Tuple[int, np.ndarray, List[Tuple[int, ...]]]] = []      # lpa：要并进 Voronoi 候选的局面
        cells2: list = []
        for bi, (e, P) in enumerate(part):
            M = matrix(risk[bi], values)
            worst = M.max(axis=1)
            best = int(np.argmin(worst))                        # 一样时取靠前的（对数概率高的）
            self.stats["states"] += 1
            threshold = self.switch if self.mode in ("lpv", "lpa") else self.lp_threshold
            if self.mode == "check" or worst[best] <= threshold or (self.mode == "lp" and len(cands[bi]) == 1):
                out.append([(cands[bi][best], 1.0)])
                continue
            if self.mode == "lp":
                t0 = time.perf_counter()
                x = solve_matrix_game(M)
                self._tick("矩阵博弈", t0)
                keep = [(cands[bi][i], float(x[i])) for i in range(len(x)) if x[i] > 1e-3]
                z = sum(p for _, p in keep)
                out.append([(c, p / z) for c, p in keep])
                continue
            self.stats["risky"] += 1
            t0 = time.perf_counter()
            joint, prob = self._vcore(len(P)).game_strategy(int(e), tuple(int(p) for p in P), T - t)
            t0 = self._tick("Voronoi 一步", t0)
            vrows = [tuple(int(v) for v in r) for r in joint]
            if self.mode == "lpv":
                acc: Dict[Tuple[int, ...], float] = {}
                for r_, pr in zip(vrows, prob.tolist()):
                    acc[r_] = acc.get(r_, 0.0) + float(pr)
                out.append(list(acc.items()))
                continue
            new = [r_ for r_ in dict.fromkeys(vrows) if r_ not in cands[bi]]        # lpa：Voronoi 的候选并进来
            extra.append((len(out), M, new))
            out.append((bi, self._risk_rows(bi, int(e), P, new, t, cells2) if new else None))
            self._tick("风险表规则", t0)
        if extra:
            t0 = time.perf_counter()
            values2 = cell_values(cells2)
            self._tick("记号与价值头", t0)
            for pos, M, new in extra:
                bi, rows2 = out[pos]
                allc = cands[bi] + new
                M2 = np.vstack([M, matrix(rows2, values2)]) if new else M
                t0 = time.perf_counter()
                x = solve_matrix_game(M2) if len(allc) > 1 else np.ones(1)
                self._tick("矩阵博弈", t0)
                keep = [(allc[i], float(x[i])) for i in range(len(x)) if x[i] > 1e-3]
                z = sum(p for _, p in keep)
                out[pos] = [(c, p / z) for c, p in keep]
        return out

    def _risk_rows(self, bi: int, e: int, P, nxts: List[Tuple[int, ...]], t: int, cells: list) -> np.ndarray:
        """各候选 nxts 对逃逸者各去向（停留、各邻居）的风险表 (候选数, 去向数)。规则判得了的直接给：被抓、到不了出口记 0，
        到了出口、必逃（某个够得着的出口逃逸者比每名追捕者都先到）记 1；其余是格子，记成 −(在 cells 里的编号 + 1)，
        格子 (bi, 去向, 候选, t + 1) 按“候选、去向”的顺序追加到 cells，之后用价值头估计。"""
        from .features import T

        D = self.g.D
        ex = np.asarray(self.exits, dtype=np.int64)
        tau2 = T - (t + 1)
        moves = self.g.cand[e][:1 + int(self.g.deg[e])]                                 # (m,)
        N = np.asarray(nxts, dtype=np.int64).reshape(len(nxts), -1)                     # (候选, k)
        Pa = np.asarray(P, dtype=np.int64)
        mv = moves[None, :, None]
        caught = ((N[:, None, :] == mv) | ((Pa[None, None, :] == mv) & (N[:, None, :] == e) & (mv != e))).any(axis=2)
        dE = D[moves[:, None], ex[None, :]]                                              # (m, 出口)
        is_exit = np.isin(moves, ex)
        alive = ~is_exit & (tau2 > 0) & (dE.min(axis=1) <= tau2)                         # 不在出口、还够得着出口
        dmin = D[N[:, :, None], ex[None, None, :]].min(axis=1)                           # (候选, 出口)
        escape = ((dE <= tau2)[None] & (dE[None] < dmin[:, None, :])).any(axis=2)        # 必逃
        R = np.zeros(caught.shape)
        R[:, is_exit] = 1.0
        R[escape & alive[None]] = 1.0
        cell = alive[None] & ~escape & ~caught
        R[caught] = 0.0
        w_i, m_i = np.nonzero(cell)
        R[w_i, m_i] = -(len(cells) + np.arange(len(w_i)) + 1)
        cells.extend((bi, int(moves[m]), nxts[w], t + 1) for w, m in zip(w_i.tolist(), m_i.tolist()))
        return R


class Certifier:
    """部署规则里的证书：必封，或预算内搜得到的封堵方案。certify([(e, P)], t) -> [bool]。
    budget 是封堵方案的搜索预算，默认按人数（plan_budget）；评测时可以另给，比较证书的作用。"""

    def __init__(self, graph, k: int, horizon: int = 10, budget: Optional[int] = None) -> None:
        from pursuit_env.algorithms.voronoi_core import VoronoiGameCore

        self.core = VoronoiGameCore(graph, [0] * k, horizon, plan_budget=plan_budget(k) if budget is None else int(budget),
                                    seal_first=True)
        self.T = horizon

    def plan(self, e: int, P: Sequence[int], t: int):
        return self.core.certified_plan(int(e), tuple(int(p) for p in P), self.T - t)

    def __call__(self, states: Sequence[State], t: int, deadline: Optional[float] = None) -> List[bool]:
        from epg.exploit import SearchLimit

        out = []
        for i, (e, P) in enumerate(states):
            if deadline is not None and i % 200 == 199 and time.time() > deadline:
                raise SearchLimit("超过时间上限")
            out.append(self.plan(e, P, t) is not None)
        return out


class NetPursuers:
    """环境里的团队算法：绑定给全部追捕者。按部署规则出招（必封 → 封堵方案 → 网络）。

        team = NetPursuers("weights/omnipursuer.pt", mode="lpa", width=8)        # OmniPursuer
        env.bind_role(Role.PURSUER, team)
    """

    def __init__(self, weights, device: str = "cpu", mode: str = "greedy", width: int = 4,
                 budget: Optional[int] = None, switch: Optional[float] = None) -> None:
        """budget：封堵方案的搜索预算，默认按人数（plan_budget）。switch：lpv、lpa 模式改用 Voronoi 的门槛（见 NetPolicy）。"""
        self.net = load_model(weights, device)
        self.device = device
        self.mode, self.width = mode, width
        self.budget = budget
        self.switch = switch
        self._policy: Optional[NetPolicy] = None
        self._team: Any = None
        self._key: Any = None
        self.stats: Dict[str, int] = {"net_steps": 0, "plan_steps": 0}

    def _setup(self, view) -> None:
        from pursuit_env.algorithms import CertifiedPursuers

        key = (view.graph, len(view.pursuers()), view.max_steps)
        if key != self._key:
            self._policy = NetPolicy(self.net, self.device, mode=self.mode, width=self.width, switch=self.switch)
            self._policy.prepare(view.graph)
            self._team = CertifiedPursuers(_Base(self), plan_budget=plan_budget(len(view.pursuers()))
                                           if self.budget is None else int(self.budget))
            self._team.core(view)                 # 先建好证书用的计算核心（全图距离），不算在第一步里
            self._key = key

    def reset(self, view, agent_id: int, rng) -> None:
        self._setup(view)
        if agent_id == min(view.pursuers()):
            self.rng = random.Random(rng.getrandbits(64))     # lp 模式按混合策略抽动作
        self._team.reset(view, agent_id, rng)

    def __call__(self, view, agent_id: int) -> int:
        self._setup(view)
        return self._team(view, agent_id)


class _Base:
    """CertifiedPursuers 没有证书时调用的“网络出招”。"""

    def __init__(self, owner: NetPursuers) -> None:
        self.owner = owner
        self._view = None
        self._acts: Dict[int, int] = {}

    def __call__(self, view, agent_id: int) -> int:
        if self._view is not view:
            pursuers = view.pursuers()
            e = view.position(view.active_evaders()[0])
            P = tuple(view.position(p) for p in pursuers)
            dist = self.owner._policy.decide_dist([(e, P)], view.step)[0]
            nxt = dist[0][0]
            if len(dist) > 1:
                r, acc = self.owner.rng.random(), 0.0
                for cand, pr in dist:
                    acc += pr
                    nxt = cand
                    if r <= acc:
                        break
            self._acts = {p: view.node_to_action(p, v) for p, v in zip(pursuers, nxt)}
            self._view = view
            self.owner.stats["net_steps"] += 1
        return self._acts[agent_id]


def policy_tree(game, decide: Callable[[List[State], int], List[Tuple[int, ...]]], e0: int, P0: Sequence[int], *,
                certify: Optional[Callable[[List[State], int], List[bool]]] = None, max_states: int = 3_000_000,
                deadline: Optional[float] = None, dist: bool = False) -> Dict[str, Any]:
    """最佳响应：与 epg.exploit.best_response_levels 相同的分层展开（decide 多传一个步数 t），另外留下每层的局面和决策。

    dist 为假时 decide 返回确定的走法，value 是 1（逃得掉）或 0，还可以用 escape_path 取逃脱路线；
    dist 为真时 decide 返回 [(走法, 概率)]，逃逸者知道这个分布、看不到实际抽到哪个，value 是它的最大逃脱概率。
    返回 value、states、levels、certified，以及 frontiers、moves、rows、values（每层）。"""
    if dist:
        return _policy_tree_dist(game, decide, e0, P0, certify=certify, max_states=max_states, deadline=deadline)
    from epg.exploit import CONTINUE, ESCAPE, SearchLimit

    frontier: List[State] = [(int(e0), tuple(int(p) for p in P0))]
    frontiers, moves_l, rows_l = [], [], []
    sizes, total, certified = [], 0, 0
    for t in range(game.T):
        sizes.append(len(frontier))
        total += len(frontier)
        if total > max_states or (deadline is not None and time.time() > deadline):
            raise SearchLimit(f"超过上限：{total} 个局面")
        sure = certify(frontier, t) if certify is not None else [False] * len(frontier)
        certified += sum(sure)
        live = [s for s, f in zip(frontier, sure) if not f]
        decided = iter(decide(live, t) if live else [])
        index: Dict[State, int] = {}
        moves, rows = [], []
        for (e, P), f in zip(frontier, sure):
            if f:
                moves.append(None)
                rows.append([])
                continue
            P2 = next(decided)
            moves.append(P2)
            row = []
            for e2 in game.moves[e]:
                code = game.step(e, P, e2, P2, t)
                if code == ESCAPE:
                    row.append(-1)
                elif code == CONTINUE:
                    row.append(index.setdefault((e2, P2), len(index)))
                else:
                    row.append(-2)
            rows.append(row)
        frontiers.append(frontier)
        moves_l.append(moves)
        rows_l.append(rows)
        frontier = list(index)
        if not frontier:
            break
    values_l: List[List[int]] = []
    values = [0] * len(frontier)
    for rows in reversed(rows_l):
        values = [1 if any(c == -1 or (c >= 0 and values[c]) for c in row) else 0 for row in rows]
        values_l.append(values)
    values_l.reverse()
    return {"value": float(values_l[0][0]), "states": total, "levels": sizes, "certified": certified,
            "frontiers": frontiers, "moves": moves_l, "rows": rows_l, "values": values_l}


def escape_path(game, tree: Dict[str, Any]) -> List[Tuple[int, Tuple[int, ...], int, Tuple[int, ...], int]]:
    """逃得掉时的一条逃脱路线：[(e, P, t, 追捕方的走法 P2, 逃逸者的走法 e2)]，最后一项的 e2 是出口。"""
    if not tree["value"]:
        return []
    path = []
    i = 0
    for t in range(len(tree["rows"])):
        e, P = tree["frontiers"][t][i]
        row = tree["rows"][t][i]
        nxt_vals = tree["values"][t + 1] if t + 1 < len(tree["values"]) else []
        pick = None
        for c, e2 in zip(row, game.moves[e]):
            if c == -1:
                pick = (c, e2)
                break
        if pick is None:
            for c, e2 in zip(row, game.moves[e]):
                if c >= 0 and nxt_vals[c]:
                    pick = (c, e2)
                    break
        path.append((e, P, t, tree["moves"][t][i], pick[1]))
        if pick[0] == -1:
            return path
        i = pick[0]
    raise RuntimeError("逃得掉，却没找到到出口的路线")


def _policy_tree_dist(game, decide, e0, P0, *, certify, max_states, deadline) -> Dict[str, Any]:
    from epg.exploit import CONTINUE, ESCAPE, SearchLimit

    frontier: List[State] = [(int(e0), tuple(int(p) for p in P0))]
    frontiers, moves_l, rows_l = [], [], []
    sizes, total, certified = [], 0, 0
    for t in range(game.T):
        sizes.append(len(frontier))
        total += len(frontier)
        if total > max_states or (deadline is not None and time.time() > deadline):
            raise SearchLimit(f"超过上限：{total} 个局面")
        sure = certify(frontier, t) if certify is not None else [False] * len(frontier)
        certified += sum(sure)
        live = [s for s, f in zip(frontier, sure) if not f]
        decided = iter(decide(live, t) if live else [])
        index: Dict[State, int] = {}
        moves, rows = [], []
        for (e, P), f in zip(frontier, sure):
            if f:
                moves.append(None)
                rows.append([])
                continue
            dist = next(decided)
            moves.append(dist)
            row = []                                  # 逃逸者每个去向：[(结局或下一层的编号, 概率)]
            for e2 in game.moves[e]:
                cell = []
                for P2, pr in dist:
                    code = game.step(e, P, e2, P2, t)
                    if code == ESCAPE:
                        cell.append((-1, pr))
                    elif code == CONTINUE:
                        cell.append((index.setdefault((e2, P2), len(index)), pr))
                    else:
                        cell.append((-2, pr))
                row.append(cell)
            rows.append(row)
        frontiers.append(frontier)
        moves_l.append(moves)
        rows_l.append(rows)
        frontier = list(index)
        if not frontier:
            break
    values_l: List[List[float]] = []
    values: List[float] = [0.0] * len(frontier)
    for rows in reversed(rows_l):
        nxt = values
        values = [max((sum(pr * (1.0 if c == -1 else (nxt[c] if c >= 0 else 0.0)) for c, pr in cell) for cell in row),
                      default=0.0) for row in rows]
        values_l.append(values)
    values_l.reverse()
    return {"value": float(min(1.0, values_l[0][0])), "states": total, "levels": sizes, "certified": certified,
            "frontiers": frontiers, "moves": moves_l, "rows": rows_l, "values": values_l}
