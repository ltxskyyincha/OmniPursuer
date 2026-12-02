"""网络的输入。全部与人数、出口数无关：节点特征对追捕者取最小值和计数；追捕者、逃逸者、出口各是一个“记号”，
记号两两之间有距离和“出口余量”特征；逐人解码时每一步的候选是这名追捕者的停留和各邻居。

  节点特征（每个节点 16 维）：到逃逸者、到最近和次近追捕者的步数；不晚于 / 早于逃逸者到达的追捕者人数；这里有几名追捕者；
    是不是逃逸者、出口、剩余步数内够得着的出口；逃逸者剩余步数内到不到得了；在不在逃逸者的 Voronoi 区域；度数；
    到最近出口的步数；剩余步数；出口上的余量（最近追捕者的步数减逃逸者的步数）；逃逸者与最近追捕者的步数差
  记号：逃逸者 1 个，追捕者 k 个（按离逃逸者从近到远，这也是解码的顺序），出口 r 个（只取剩余步数内够得着的，从近到远，最多 24 个）
  解码：第 j 步给第 j 名追捕者选“停留或某个邻居”；每个候选对每个出口有“走过去之后还来不来得及守”的余量，
    以及这个出口是不是已经被前面的人守上了（claimed，规则见 claim_update）

步数都除以时限 T = 10，截到 [−3, 3]。
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

T = 10
MAXC = 9                 # 候选数上限：停留 + 最多 8 个邻居
R_MAX = 24               # 进入计算的出口数上限
F_NODE = 16
F_TOK = 6
F_PAIR = 12
F_CAND = 9               # 候选的固定特征；解码时再加 1 维“前面几个人选了这个节点”
F_CEXIT = 2              # 候选对出口的固定特征：余量、来得及；解码时再加 1 维 claimed

__all__ = ["T", "MAXC", "R_MAX", "F_NODE", "F_TOK", "F_PAIR", "F_CAND", "F_CEXIT", "GraphInfo", "StateSpec",
           "build_batch", "decode_order"]


class GraphInfo:
    """一张图上与局面无关的数据：距离矩阵、度数、候选表、边。"""

    def __init__(self, D: np.ndarray, nbrs: Sequence[Tuple[int, ...]]) -> None:
        self.D = D
        self.n = len(nbrs)
        self.nbrs = nbrs
        self.deg = np.array([len(a) for a in nbrs], dtype=np.int64)
        if self.deg.max() > MAXC - 1:
            raise ValueError(f"度数 {self.deg.max()} 超过 {MAXC - 1}")
        self.cand = np.full((self.n, MAXC), -1, dtype=np.int64)
        for v, a in enumerate(nbrs):
            self.cand[v, 0] = v
            self.cand[v, 1:1 + len(a)] = a
        src = [u for v, a in enumerate(nbrs) for u in a]
        dst = [v for v, a in enumerate(nbrs) for _ in a]
        self.src = np.array(src, dtype=np.int64)
        self.dst = np.array(dst, dtype=np.int64)

    @classmethod
    def from_graph(cls, graph) -> "GraphInfo":
        D = np.array([graph.distances_from(v) for v in graph.nodes], dtype=np.int16)
        return cls(D, [tuple(graph.neighbors(v)) for v in graph.nodes])


class StateSpec:
    """一个局面（以及训练时的标签）。P 的顺序就是输出动作的顺序；moves 里的下标按 P 的顺序。"""

    __slots__ = ("g", "exits", "e", "P", "t", "cls", "moves", "cells")

    def __init__(self, g: GraphInfo, exits: Sequence[int], e: int, P: Sequence[int], t: int, cls: int = -1,
                 moves: Optional[List[Tuple[int, ...]]] = None, cells: Optional[List[Tuple[Tuple[int, ...], int, int]]] = None):
        self.g, self.exits, self.e, self.P, self.t = g, np.asarray(exits, dtype=np.int64), int(e), tuple(int(p) for p in P), int(t)
        self.cls, self.moves, self.cells = cls, moves or [], cells or []


def _c(x, lo=-3.0, hi=3.0):
    return np.clip(x, lo, hi)


def decode_order(D: np.ndarray, e: int, P: Sequence[int]) -> List[int]:
    """解码顺序：离逃逸者从近到远，同样近时节点编号小的先，再按原来的位置。"""
    return sorted(range(len(P)), key=lambda i: (int(D[P[i], e]), int(P[i]), i))


def _node_features(g: GraphInfo, exits: np.ndarray, e: int, P: Sequence[int], tau: int) -> np.ndarray:
    D = g.D
    n = g.n
    de = D[e].astype(np.float32)
    dP = D[list(P)].astype(np.float32)                      # (k, n)
    dmin = dP.min(axis=0)
    dsec = np.partition(dP, 1, axis=0)[1] if len(P) > 1 else np.full(n, 3 * T, np.float32)
    is_exit = np.zeros(n, np.float32)
    is_exit[exits] = 1
    near_exit = D[exits].min(axis=0).astype(np.float32)
    margin = np.zeros(n, np.float32)
    margin[exits] = _c((dmin[exits] - de[exits]) / T)
    at = np.bincount(np.asarray(P), minlength=n).astype(np.float32)
    X = np.empty((n, F_NODE), np.float32)
    X[:, 0] = _c(de / T)
    X[:, 1] = _c(dmin / T)
    X[:, 2] = _c(dsec / T)
    X[:, 3] = np.minimum((dP <= de).sum(axis=0), 4) / 4
    X[:, 4] = np.minimum((dP < de).sum(axis=0), 4) / 4
    X[:, 5] = np.minimum(at, 3) / 3
    X[:, 6] = 0
    X[e, 6] = 1
    X[:, 7] = is_exit
    X[:, 8] = is_exit * (de <= tau)
    X[:, 9] = de <= tau
    X[:, 10] = de < dmin
    X[:, 11] = g.deg / 8
    X[:, 12] = _c(near_exit / T)
    X[:, 13] = tau / T
    X[:, 14] = margin
    X[:, 15] = _c((de - dmin) / T)
    return X


def _tokens(g: GraphInfo, exits: np.ndarray, e: int, P: Sequence[int], tau: int, after: bool):
    """记号：[逃逸者] + 追捕者（解码顺序）+ 够得着的出口（从近到远）。返回 (节点, 类别, 特征, 两两特征, 顺序, 出口)。"""
    D = g.D
    order = decode_order(D, e, P)
    Po = [P[i] for i in order]
    de = D[e]
    rel = sorted((int(x) for x in exits if de[x] <= tau), key=lambda x: (int(de[x]), x))[:R_MAX]
    nodes = [e] + Po + rel
    types = [0] + [1] * len(Po) + [2] * len(rel)
    k, r = len(Po), len(rel)
    feat = np.zeros((len(nodes), F_TOK), np.float32)
    feat[:, 5] = float(after)
    feat[0, 0] = tau / T
    if r:
        rel_a = np.asarray(rel)
        dPx = D[np.asarray(Po)][:, rel_a].astype(np.float32)       # (k, r)
        dex = de[rel_a].astype(np.float32)
        guard = dPx <= dex[None, :]
    for j, p in enumerate(Po):
        feat[1 + j, 0] = _c(D[p, e] / T)
        feat[1 + j, 1] = j / max(1, k - 1)
        feat[1 + j, 2] = min(int(guard[j].sum()), 4) / 4 if r else 0
        feat[1 + j, 3] = g.deg[p] / 8
    for i, x in enumerate(rel):
        feat[1 + k + i, 0] = _c(de[x] / T)
        feat[1 + k + i, 1] = _c((dPx[:, i].min() - dex[i]) / T)
        feat[1 + k + i, 2] = min(int(guard[:, i].sum()), 4) / 4
        feat[1 + k + i, 3] = g.deg[x] / 8
        feat[1 + k + i, 4] = 1.0
    na = np.asarray(nodes)
    pair = np.zeros((len(nodes), len(nodes), F_PAIR), np.float32)
    pair[:, :, 0] = _c(D[na][:, na] / T)
    if r:
        slack = _c((dex[None, :] - dPx) / T)                          # (k, r)
        pair[1:1 + k, 1 + k:, 1] = slack
        pair[1 + k:, 1:1 + k, 1] = slack.T
        pair[1:1 + k, 1 + k:, 2] = guard
        pair[1 + k:, 1:1 + k, 2] = guard.T
    ta = np.asarray(types)
    np.put_along_axis(pair, (3 + ta[:, None] * 3 + ta[None, :])[:, :, None], 1.0, axis=2)     # 两个记号的类别
    return nodes, types, feat, pair, order, rel


def _decoder_static(g: GraphInfo, exits: np.ndarray, e: int, P: Sequence[int], order: List[int], rel: List[int]):
    """每一步的候选（节点、固定特征、对各出口的余量和来得及）。全部追捕者一起算，与逐人计算的 _decoder_static_reference
    逐位相同（测试核对）。"""
    D = g.D
    k, r = len(P), len(rel)
    Po = np.asarray([P[i] for i in order], dtype=np.int64).reshape(k)
    rows = g.cand[Po]                                                  # (k, MAXC)
    valid = np.arange(MAXC)[None, :] < (1 + g.deg[Po])[:, None]
    cand = np.where(valid, rows, -1)
    c = np.where(valid, rows, 0)
    dce = D[c, e].astype(np.float32)                                   # (k, MAXC)
    delta = dce - D[Po, e].astype(np.float32)[:, None]
    near_exit = D[exits].min(axis=0)
    is_exit = np.zeros(g.n, bool)
    is_exit[exits] = True
    cf = np.zeros((k, MAXC, F_CAND), np.float32)
    cf[:, :, 0] = np.where(valid, _c(dce / T), 0)
    cf[:, :, 1] = valid & (delta < 0)
    cf[:, :, 2] = valid & (delta == 0)
    cf[:, :, 3] = valid & (delta > 0)
    cf[:, 0, 4] = 1.0                                                  # 停留
    cf[:, :, 5] = valid & is_exit[c]
    cf[:, :, 6] = np.where(valid, g.deg[c] / 8, 0)
    cf[:, :, 7] = np.where(valid, _c(near_exit[c] / T), 0)
    cf[:, :, 8] = valid & (dce <= 1)
    ce = np.zeros((k, MAXC, max(r, 1), F_CEXIT), np.float32)
    guard = np.zeros((k, MAXC, max(r, 1)), bool)
    slackp = np.full((k, MAXC, max(r, 1)), 9.0, np.float32)
    if r:
        rel_a = np.asarray(rel, dtype=np.int64)
        sp = (D[e, rel_a][None, None, :] - 1 - D[c[:, :, None], rel_a[None, None, :]]).astype(np.float32)   # 走过去以后的余量
        vr = valid[:, :, None]
        ce[:, :, :r, 0] = np.where(vr, _c(sp / T), 0)
        ce[:, :, :r, 1] = vr & (sp >= 0)
        guard[:, :, :r] = vr & (sp >= 0)
        slackp[:, :, :r] = np.where(vr, sp, 9.0)
    return cand, cf, ce, guard, slackp


def _decoder_static_reference(g: GraphInfo, exits: np.ndarray, e: int, P: Sequence[int], order: List[int], rel: List[int]):
    """_decoder_static 的逐人版本（原来的写法），测试用来核对。"""
    D = g.D
    k, r = len(P), len(rel)
    near_exit = D[exits].min(axis=0)
    is_exit = np.zeros(g.n, bool)
    is_exit[exits] = True
    cand = np.full((k, MAXC), -1, np.int64)
    cf = np.zeros((k, MAXC, F_CAND), np.float32)
    ce = np.zeros((k, MAXC, max(r, 1), F_CEXIT), np.float32)
    guard = np.zeros((k, MAXC, max(r, 1)), bool)
    slackp = np.full((k, MAXC, max(r, 1)), 9.0, np.float32)
    rel_a = np.asarray(rel, dtype=np.int64)
    for j, i in enumerate(order):
        p = P[i]
        row = g.cand[p]
        nc = 1 + int(g.deg[p])
        cand[j, :nc] = row[:nc]
        c = row[:nc]
        dce = D[c, e].astype(np.float32)
        delta = dce - float(D[p, e])
        cf[j, :nc, 0] = _c(dce / T)
        cf[j, :nc, 1] = delta < 0
        cf[j, :nc, 2] = delta == 0
        cf[j, :nc, 3] = delta > 0
        cf[j, 0, 4] = 1.0                                            # 停留
        cf[j, :nc, 5] = is_exit[c]
        cf[j, :nc, 6] = g.deg[c] / 8
        cf[j, :nc, 7] = _c(near_exit[c] / T)
        cf[j, :nc, 8] = dce <= 1
        if r:
            sp = (D[e, rel_a][None, :] - 1 - D[np.ix_(c, rel_a)]).astype(np.float32)   # (nc, r)：走过去以后的余量
            ce[j, :nc, :r, 0] = _c(sp / T)
            ce[j, :nc, :r, 1] = sp >= 0
            guard[j, :nc, :r] = sp >= 0
            slackp[j, :nc, :r] = sp
    return cand, cf, ce, guard, slackp


def build_batch(specs: Sequence[StateSpec], *, teacher: bool, rng: Optional[random.Random] = None,
                cells_per_state: int = 2) -> Dict[str, Any]:
    """把一批局面拼成网络的输入（numpy）。teacher 为真时附上解码的示范路径和每一步的正确候选集合，以及价值标签和
    走完一步后的局面（每个局面最多 cells_per_state 个）。"""
    rng = rng or random.Random(0)
    B = len(specs)
    xs, srcs, dsts, gids, offs = [], [], [], [], [0]
    toks = []
    for b, s in enumerate(specs):
        tau = T - s.t
        X = _node_features(s.g, s.exits, s.e, s.P, tau)
        xs.append(X)
        srcs.append(s.g.src + offs[-1])
        dsts.append(s.g.dst + offs[-1])
        gids.append(np.full(s.g.n, b, np.int64))
        # 两种写法逐位相同：人和出口少时逐个算的 _tokens 更快，多时成批的 _tokens_one 更快
        toks.append((_tokens_one if len(s.P) + len(s.exits) > 10 else _tokens)(s.g, s.exits, s.e, s.P, tau, after=False))
        offs.append(offs[-1] + s.g.n)
    off = np.asarray(offs[:-1], dtype=np.int64)
    deg_i = np.concatenate([s.g.deg for s in specs])
    deg = deg_i.astype(np.float32)
    Tm = max(len(t[0]) for t in toks)
    K = max(len(s.P) for s in specs)
    R = max(1, max(len(t[5]) for t in toks))
    batch: Dict[str, Any] = {
        "x": np.concatenate(xs), "src": np.concatenate(srcs), "dst": np.concatenate(dsts), "gid": np.concatenate(gids),
        "deg": deg_i, "deg_inv": 1.0 / np.maximum(deg, 1.0), "B": B,
        "tok_node": np.zeros((B, Tm), np.int64), "tok_type": np.zeros((B, Tm), np.int64),
        "tok_feat": np.zeros((B, Tm, F_TOK), np.float32), "tok_mask": np.zeros((B, Tm), bool),
        "pair": np.zeros((B, Tm, Tm, F_PAIR), np.float32), "k": np.array([len(s.P) for s in specs], np.int64),
        "exit_pos": np.zeros((B, R), np.int64), "exit_mask": np.zeros((B, R), bool),
        "cand": np.full((B, K, MAXC), -1, np.int64), "cand_feat": np.zeros((B, K, MAXC, F_CAND), np.float32),
        "cexit": np.zeros((B, K, MAXC, R, F_CEXIT), np.float32), "guard": np.zeros((B, K, MAXC, R), bool),
        "slackp": np.full((B, K, MAXC, R), 9.0, np.float32), "step_mask": np.zeros((B, K), bool),
        "order": np.zeros((B, K), np.int64)}
    for b, (s, (nodes, types, feat, pair, order, rel)) in enumerate(zip(specs, toks)):
        n_t = len(nodes)
        batch["tok_node"][b, :n_t] = np.asarray(nodes) + off[b]
        batch["tok_type"][b, :n_t] = types
        batch["tok_feat"][b, :n_t] = feat
        batch["tok_mask"][b, :n_t] = True
        batch["pair"][b, :n_t, :n_t] = pair
        k, r = len(s.P), len(rel)
        batch["exit_pos"][b, :r] = np.arange(1 + k, 1 + k + r)
        batch["exit_mask"][b, :r] = True
        cand, cf, ce, guard, slackp = _decoder_static(s.g, s.exits, s.e, s.P, order, rel)
        batch["cand"][b, :k] = np.where(cand >= 0, cand + off[b], -1)
        batch["cand_feat"][b, :k] = cf
        batch["cexit"][b, :k, :, :r] = ce[:, :, :r]
        batch["guard"][b, :k, :, :r] = guard[:, :, :r]
        batch["slackp"][b, :k, :, :r] = slackp[:, :, :r]
        batch["step_mask"][b, :k] = True
        batch["order"][b, :k] = order
    if teacher:
        _teacher(batch, specs, toks, off, rng, cells_per_state)
    return batch


def _teacher(batch, specs, toks, off, rng, cells_per_state):
    B, K = batch["step_mask"].shape
    choice = np.zeros((B, K), np.int64)
    valid = np.zeros((B, K, MAXC), bool)
    has_policy = np.zeros(B, bool)
    y_value = np.zeros(B, np.float32)
    y_lost = np.zeros(B, np.float32)
    lost_known = np.zeros(B, bool)
    cells = []
    for b, (s, tk) in enumerate(zip(specs, toks)):
        order = tk[4]
        y_value[b] = 1.0 if s.cls in (1, 3, 4, 5) else 0.0          # 1：不必守（NOT_HELD、MIXED、LOST、FOCUS_NOT_HELD）
        if s.cls in (3, 4):                                          # 分过的：必逃记 1，要靠随机记 0
            y_lost[b], lost_known[b] = float(s.cls == 4), True
        if s.moves:
            has_policy[b] = True
            moves = [tuple(m[i] for i in order) for m in s.moves]     # 换成解码顺序
            path = moves[rng.randrange(len(moves))]
            for j in range(len(order)):
                ok = {m[j] for m in moves if m[:j] == path[:j]}
                valid[b, j, list(ok)] = True
                choice[b, j] = path[j]
        picked = s.cells if len(s.cells) <= cells_per_state else rng.sample(s.cells, cells_per_state)
        for child, e2, y in picked:
            cells.append((b, child, e2, y))
    batch.update(choice=choice, valid=valid, has_policy=has_policy, y_value=y_value, y_lost=y_lost, lost_known=lost_known)
    # 走完一步后的局面：记号用父局面的节点编码
    C = len(cells)
    qt = [_tokens(specs[b].g, specs[b].exits, e2, child, T - specs[b].t - 1, after=True) for b, child, e2, _ in cells]
    Tq = max([len(t[0]) for t in qt], default=1)
    batch.update(q_parent=np.array([c[0] for c in cells], np.int64), q_y=np.array([c[3] for c in cells], np.float32),
                 q_tok_node=np.zeros((C, Tq), np.int64), q_tok_type=np.zeros((C, Tq), np.int64),
                 q_tok_feat=np.zeros((C, Tq, F_TOK), np.float32), q_tok_mask=np.zeros((C, Tq), bool),
                 q_pair=np.zeros((C, Tq, Tq, F_PAIR), np.float32))
    for c, ((b, _, _, _), (nodes, types, feat, pair, _, _)) in enumerate(zip(cells, qt)):
        n_t = len(nodes)
        batch["q_tok_node"][c, :n_t] = np.asarray(nodes) + off[b]
        batch["q_tok_type"][c, :n_t] = types
        batch["q_tok_feat"][c, :n_t] = feat
        batch["q_tok_mask"][c, :n_t] = True
        batch["q_pair"][c, :n_t, :n_t] = pair


def _tokens_one(g: GraphInfo, exits: np.ndarray, e: int, P: Sequence[int], tau: int, after: bool):
    """与 _tokens 的返回值相同（节点、类别、特征、两两特征、顺序、出口），用成批版本 _tokens_many 算（快几倍）。"""
    k = len(P)
    nodes, types, feat, pair, valid = _tokens_many(g, exits, np.array([e], np.int64), np.array([P], np.int64).reshape(1, k),
                                                   np.array([tau], np.int64), after)
    r = nodes.shape[1] - 1 - k                    # 只有一个局面：没有补齐的位置
    return nodes[0], types[0], feat[0], pair[0], decode_order(g.D, e, P), nodes[0, 1 + k:1 + k + r].tolist()


def _tokens_many(g: GraphInfo, exits: np.ndarray, E: np.ndarray, PP: np.ndarray, tau: np.ndarray, after: bool):
    """_tokens 的成批版本：C 个局面（追捕者人数相同），逐个局面的结果与 _tokens 逐位相同（测试核对）。
    E：(C,) 逃逸者位置，PP：(C, k) 追捕者位置，tau：(C,) 剩余步数。
    返回 (节点, 类别, 特征, 两两特征, 有效记号)，按这批里最多的记号数补齐，补齐的位置全是 0。"""
    D = g.D
    C, k = PP.shape
    ex = np.asarray(exits, dtype=np.int64)
    ar = np.arange(C)[:, None]
    # 解码顺序：(到逃逸者的步数, 节点编号, 原位置)，与 decode_order 相同
    order = np.lexsort((np.broadcast_to(np.arange(k), (C, k)), PP, D[PP, E[:, None]]), axis=-1)
    Po = PP[ar, order]                                                 # (C, k)
    # 够得着的出口，按 (逃逸者的步数, 编号) 从近到远，最多 R_MAX 个
    dee = D[E[:, None], ex[None, :]]                                   # (C, m)
    ok = dee <= tau[:, None]
    srt = np.lexsort((np.broadcast_to(ex, dee.shape), np.where(ok, dee.astype(np.int64), 1 << 40)), axis=-1)
    r_c = np.minimum(ok.sum(axis=1), R_MAX)                            # (C,)
    R = int(r_c.max()) if C else 0
    rel = ex[srt[:, :R]]                                               # (C, R)，超出 r_c 的位置无效
    xv = np.arange(R)[None, :] < r_c[:, None]                          # (C, R) 有效的出口
    Tq = 1 + k + R
    nodes = np.concatenate([E[:, None], Po, rel], axis=1)              # (C, Tq)
    valid = np.concatenate([np.ones((C, 1 + k), bool), xv], axis=1)
    nodes = np.where(valid, nodes, 0)
    types = np.where(valid, np.concatenate([np.zeros((C, 1), np.int64), np.ones((C, k), np.int64),
                                            np.full((C, R), 2, np.int64)], axis=1), 0)
    dPx = D[Po[:, :, None], rel[:, None, :]].astype(np.float32)        # (C, k, R)
    dex = D[E[:, None], rel].astype(np.float32)                        # (C, R)
    guard = (dPx <= dex[:, None, :]) & xv[:, None, :]
    feat = np.zeros((C, Tq, F_TOK), np.float32)
    feat[:, :, 5] = np.where(valid, float(after), 0.0)
    feat[:, 0, 0] = tau / T
    feat[:, 1:1 + k, 0] = _c(D[Po, E[:, None]] / T)
    feat[:, 1:1 + k, 1] = np.arange(k) / max(1, k - 1)
    feat[:, 1:1 + k, 2] = np.minimum(guard.sum(axis=2), 4) / 4
    feat[:, 1:1 + k, 3] = g.deg[Po] / 8
    if R:
        dmin = dPx.min(axis=1) if k else np.zeros_like(dex)
        feat[:, 1 + k:, 0] = np.where(xv, _c(D[E[:, None], rel] / T), 0)
        feat[:, 1 + k:, 1] = np.where(xv, _c((dmin - dex) / T), 0)
        feat[:, 1 + k:, 2] = np.where(xv, np.minimum(guard.sum(axis=1), 4) / 4, 0)
        feat[:, 1 + k:, 3] = np.where(xv, g.deg[rel] / 8, 0)
        feat[:, 1 + k:, 4] = xv
    vv = valid[:, :, None] & valid[:, None, :]
    pair = np.zeros((C, Tq, Tq, F_PAIR), np.float32)
    pair[:, :, :, 0] = np.where(vv, _c(D[nodes[:, :, None], nodes[:, None, :]] / T), 0)
    if R:
        slack = np.where(xv[:, None, :], _c((dex[:, None, :] - dPx) / T), 0)        # (C, k, R)
        pair[:, 1:1 + k, 1 + k:, 1] = slack
        pair[:, 1 + k:, 1:1 + k, 1] = slack.transpose(0, 2, 1)
        pair[:, 1:1 + k, 1 + k:, 2] = guard
        pair[:, 1 + k:, 1:1 + k, 2] = guard.transpose(0, 2, 1)
    # 两个记号的类别（第 3 + 3a + b 维）：记号按类别分成三段，逐段填
    blocks = [(slice(0, 1), None), (slice(1, 1 + k), None), (slice(1 + k, Tq), xv)]
    for a, (sa, ma) in enumerate(blocks):
        for b_, (sb, mb) in enumerate(blocks):
            m = np.ones((C, 1, 1), bool)
            if ma is not None:
                m = m & ma[:, :, None]
            if mb is not None:
                m = m & mb[:, None, :]
            pair[:, sa, sb, 3 + 3 * a + b_] = m
    return nodes, types, feat, pair, valid


def after_batch(g: GraphInfo, exits, cells: Sequence[Tuple[int, int, Sequence[int], int]], node_off: Sequence[int]):
    """推理时给一批“走完一步后的局面”做记号（与训练时相同）。cells：[(父局面在批里的位置, 逃逸者位置, 各追捕者位置, 步数)]，
    node_off：各父局面在批里的节点编号起点。按追捕者人数分组成批计算（_tokens_many），结果与逐个调用 _tokens 相同。"""
    ex = np.asarray(exits)
    C = len(cells)
    groups: Dict[int, List[int]] = {}
    for i, c in enumerate(cells):
        groups.setdefault(len(c[2]), []).append(i)
    parts = []
    for k, idx in groups.items():
        E = np.array([cells[i][1] for i in idx], np.int64)
        PP = np.array([cells[i][2] for i in idx], np.int64).reshape(len(idx), k)
        tau = np.array([T - cells[i][3] for i in idx], np.int64)
        parts.append((np.asarray(idx), _tokens_many(g, ex, E, PP, tau, after=True)))
    Tq = max([p[1][0].shape[1] for p in parts], default=1)
    parent = np.array([c[0] for c in cells], np.int64)
    off = np.asarray(node_off, dtype=np.int64)
    if len(parts) == 1:                                   # 常见情形：人数都一样，直接用成批的结果，不再拷贝
        nodes, types, feat, pair, valid = parts[0][1]
        return {"q_parent": parent, "q_tok_node": np.where(valid, nodes + off[parent][:, None], 0), "q_tok_type": types,
                "q_tok_feat": feat, "q_tok_mask": valid, "q_pair": pair}
    out = {"q_parent": parent, "q_tok_node": np.zeros((C, Tq), np.int64),
           "q_tok_type": np.zeros((C, Tq), np.int64), "q_tok_feat": np.zeros((C, Tq, F_TOK), np.float32),
           "q_tok_mask": np.zeros((C, Tq), bool), "q_pair": np.zeros((C, Tq, Tq, F_PAIR), np.float32)}
    for idx, (nodes, types, feat, pair, valid) in parts:
        n_t = nodes.shape[1]
        out["q_tok_node"][idx, :n_t] = np.where(valid, nodes + off[parent[idx]][:, None], 0)
        out["q_tok_type"][idx, :n_t] = types
        out["q_tok_feat"][idx, :n_t] = feat
        out["q_tok_mask"][idx, :n_t] = valid
        out["q_pair"][idx, :n_t, :n_t] = pair
    return out


def after_batch_reference(g: GraphInfo, exits, cells, node_off):
    """after_batch 的逐个版本（逐个调用 _tokens），测试用来核对成批版本。"""
    ex = np.asarray(exits)
    qt = [_tokens(g, ex, int(e2), tuple(int(v) for v in child), T - t_child, after=True) for _, e2, child, t_child in cells]
    C = len(cells)
    Tq = max([len(t[0]) for t in qt], default=1)
    out = {"q_parent": np.array([c[0] for c in cells], np.int64), "q_tok_node": np.zeros((C, Tq), np.int64),
           "q_tok_type": np.zeros((C, Tq), np.int64), "q_tok_feat": np.zeros((C, Tq, F_TOK), np.float32),
           "q_tok_mask": np.zeros((C, Tq), bool), "q_pair": np.zeros((C, Tq, Tq, F_PAIR), np.float32)}
    for c, (cell, (nodes, types, feat, pair, _, _)) in enumerate(zip(cells, qt)):
        n_t = len(nodes)
        out["q_tok_node"][c, :n_t] = np.asarray(nodes) + node_off[cell[0]]
        out["q_tok_type"][c, :n_t] = types
        out["q_tok_feat"][c, :n_t] = feat
        out["q_tok_mask"][c, :n_t] = True
        out["q_pair"][c, :n_t, :n_t] = pair
    return out
