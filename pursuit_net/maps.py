"""训练新网络用的地图：八类程序生成的图，加上游的 152 张地牢训练图。出口在用到时按几种摆法现选。

测试用的图一张都不用：EPG 设定的测试图（地牢测试图 20 张、10×10 网格、苏格兰场）和测试用的 OpenStreetMap 城市图。
程序生成的图与它们不可能相同；上游的地牢训练图与地牢测试图是原仓库分好的两批。

八类图（都连通、无权、最大度数不超过 8，节点数大致 30 到 400）：

  grid        网格，随机挖洞（单点或小块），部分网格带对角边
  dungeon     房间加走廊：房间里 8 邻接，走廊 4 邻接，像上游的地牢图
  rgg         随机几何图：平面上撒点，距离小于半径的连边（点可以成团）
  planar      平面路网：撒点做 Delaunay 三角剖分，取 Gabriel 图或相对邻域图，再随机删边，像城市道路
  city        扰动的网格街区：随机删边、加少量斜街、合并相邻路口
  sparse      稀疏图：欧氏最小生成树加少量短边，走廊多、回路少
  smallworld  小世界图：环形格子随机重连，用来覆盖不像平面图的结构
  osmlike     像 OpenStreetMap 转出来的街区（第二版加的）：在比窗口大的范围里铺街道（扰动网格或 Gabriel 图），加死胡同，
              裁到窗口里，被窗口截断的路在边界上留一个度数为 1 的端点，再去掉大部分度数为 2 的点。
              真实的 OSM 图有两成到三成的点度数为 1（死胡同和边界端点），度数为 2 的点很少，出口都是边界端点；
              前七类图都不是这样（只用前七类图训练时，网络在 OSM 图上最弱）

出口的摆法（choose_exits）：均匀随机、偏向边缘和死胡同、尽量分散、成团，以及从度数为 1 的点里尽量分散地选（stubs）。
osmlike 图上多数用 stubs。第一版的图库（4,152 张）不含 osmlike，第二版在它后面接着加（extend_bank），旧标签的图编号不变。
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["FAMILIES", "generate", "build_bank", "extend_bank", "MapBank", "choose_exits", "EXIT_STRATEGIES",
           "EXIT_STRATEGIES_V2", "MAX_DEGREE"]

MAX_DEGREE = 8
FAMILIES = ("grid", "dungeon", "rgg", "planar", "city", "sparse", "smallworld", "osmlike")
FAMILY_WEIGHTS = {"grid": 0.14, "dungeon": 0.16, "rgg": 0.16, "planar": 0.2, "city": 0.14, "sparse": 0.12,
                  "smallworld": 0.08}                    # 第一版图库的比例（不含 osmlike，改了会改变第一版的图库）
EXIT_STRATEGIES = {"uniform": 0.35, "boundary": 0.3, "spread": 0.2, "cluster": 0.15}         # 第一版
EXIT_STRATEGIES_V2 = {"uniform": 0.25, "boundary": 0.2, "spread": 0.15, "cluster": 0.1, "stubs": 0.3}

Edges = List[Tuple[int, int]]


# --------------------------------------------------------------------------- 公用的收尾
def _finish(n: int, edges, pos=None, rng: Optional[random.Random] = None, min_n: int = 30):
    """去重、限制度数、取最大连通分量并重新编号。节点太少返回 None。"""
    rng = rng or random.Random(0)
    es = {(min(u, v), max(u, v)) for u, v in edges if u != v}
    adj: List[set] = [set() for _ in range(n)]
    for u, v in es:
        adj[u].add(v)
        adj[v].add(u)

    def length(u, v):
        if pos is None:
            return rng.random()
        return math.dist(pos[u], pos[v])

    for v in range(n):                                  # 度数超了：先删最长的边（没有坐标就随机删）
        while len(adj[v]) > MAX_DEGREE:
            u = max(adj[v], key=lambda w: (len(adj[w]) > MAX_DEGREE, length(v, w)))
            adj[v].discard(u)
            adj[u].discard(v)
    seen = [-1] * n
    best: List[int] = []
    for s in range(n):
        if seen[s] >= 0 or not adj[s]:
            continue
        comp, stack = [], [s]
        seen[s] = s
        while stack:
            v = stack.pop()
            comp.append(v)
            for u in adj[v]:
                if seen[u] < 0:
                    seen[u] = s
                    stack.append(u)
        if len(comp) > len(best):
            best = comp
    if len(best) < min_n:
        return None
    best.sort()
    index = {v: i for i, v in enumerate(best)}
    out = sorted({(index[v], index[u]) if index[v] < index[u] else (index[u], index[v])
                  for v in best for u in adj[v]})
    new_pos = None if pos is None else [tuple(float(c) for c in pos[v]) for v in best]
    return len(best), out, new_pos


def _points(rng: random.Random, n: int) -> np.ndarray:
    """平面上的点：均匀、成团或扰动的格点。"""
    kind = rng.random()
    nr = np.random.default_rng(rng.getrandbits(32))
    if kind < 0.5:
        return nr.random((n, 2))
    if kind < 0.8:
        c = rng.randint(2, 6)
        centers = nr.random((c, 2))
        sigma = rng.uniform(0.05, 0.15)
        pts = centers[nr.integers(0, c, n)] + nr.normal(0, sigma, (n, 2))
        return np.clip(pts, 0, 1)
    side = int(math.ceil(math.sqrt(n)))
    g = np.array([(i / side, j / side) for i in range(side) for j in range(side)])[:n]
    return g + nr.normal(0, rng.uniform(0.05, 0.3) / side, g.shape)


def _delaunay_edges(pts: np.ndarray) -> Edges:
    from scipy.spatial import Delaunay

    tri = Delaunay(pts)
    es = set()
    for a, b, c in tri.simplices:
        for u, v in ((a, b), (b, c), (a, c)):
            es.add((int(min(u, v)), int(max(u, v))))
    return sorted(es)


# --------------------------------------------------------------------------- 七类图
def _grid(rng):
    W, H = rng.randint(5, 18), rng.randint(5, 18)
    cells = [(x, y) for x in range(W) for y in range(H)]
    index = {c: i for i, c in enumerate(cells)}
    holes = set()
    frac = 0.0 if rng.random() < 0.3 else rng.uniform(0.03, 0.3)
    while len(holes) < frac * len(cells):
        if rng.random() < 0.5:
            holes.add(rng.choice(cells))
        else:
            x0, y0, w, h = rng.randrange(W), rng.randrange(H), rng.randint(1, 3), rng.randint(1, 3)
            holes |= {(x, y) for x in range(x0, min(W, x0 + w)) for y in range(y0, min(H, y0 + h))}
    diag = rng.uniform(0.2, 1.0) if rng.random() < 0.3 else 0.0
    edges = []
    for (x, y) in cells:
        if (x, y) in holes:
            continue
        for dx, dy, d in ((1, 0, False), (0, 1, False), (1, 1, True), (1, -1, True)):
            nb = (x + dx, y + dy)
            if nb in index and nb not in holes and (not d or rng.random() < diag):
                edges.append((index[(x, y)], index[nb]))
    return _finish(len(cells), edges, cells, rng)


def _dungeon(rng):
    S = rng.randint(18, 36)
    target = rng.randint(3, 9)
    rooms: List[Tuple[int, int, int, int]] = []
    for _ in range(300):
        if len(rooms) >= target:
            break
        w, h = rng.randint(3, 7), rng.randint(3, 7)
        x, y = rng.randint(1, S - w - 1), rng.randint(1, S - h - 1)
        if all(x + w + 1 <= a or a + c + 1 <= x or y + h + 1 <= b or b + d + 1 <= y for a, b, c, d in rooms):
            rooms.append((x, y, w, h))
    if len(rooms) < 2:
        return None
    room_of: Dict[Tuple[int, int], int] = {}
    for r, (x, y, w, h) in enumerate(rooms):
        for i in range(x, x + w):
            for j in range(y, y + h):
                room_of[(i, j)] = r
    cells = set(room_of)
    centers = [(x + w // 2, y + h // 2) for x, y, w, h in rooms]
    pairs = sorted(((abs(a[0] - b[0]) + abs(a[1] - b[1]), i, j) for i, a in enumerate(centers)
                    for j, b in enumerate(centers) if i < j))
    parent = list(range(len(rooms)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links = []
    for _, i, j in pairs:                       # 最小生成树，再加几条形成回路
        if find(i) != find(j):
            parent[find(i)] = find(j)
            links.append((i, j))
        elif rng.random() < 0.15:
            links.append((i, j))
    for i, j in links:
        (x0, y0), (x1, y1) = centers[i], centers[j]
        if rng.random() < 0.5:
            path = [(x, y0) for x in range(min(x0, x1), max(x0, x1) + 1)] + [(x1, y) for y in range(min(y0, y1), max(y0, y1) + 1)]
        else:
            path = [(x0, y) for y in range(min(y0, y1), max(y0, y1) + 1)] + [(x, y1) for x in range(min(x0, x1), max(x0, x1) + 1)]
        cells |= set(path)
    cells_l = sorted(cells)
    index = {c: i for i, c in enumerate(cells_l)}
    edges = []
    for (x, y) in cells_l:
        for dx, dy in ((1, 0), (0, 1)):
            if (x + dx, y + dy) in index:
                edges.append((index[(x, y)], index[(x + dx, y + dy)]))
        r = room_of.get((x, y))
        for dx, dy in ((1, 1), (1, -1)):          # 对角边只在同一个房间里
            nb = (x + dx, y + dy)
            if r is not None and room_of.get(nb) == r:
                edges.append((index[(x, y)], index[nb]))
    return _finish(len(cells_l), edges, cells_l, rng)


def _rgg(rng):
    from scipy.spatial import cKDTree

    n = rng.randint(60, 350)
    pts = _points(rng, n)
    r = math.sqrt(rng.uniform(3.0, 6.0) / (math.pi * n))
    pairs = cKDTree(pts).query_pairs(r)
    return _finish(n, [(int(a), int(b)) for a, b in pairs], [tuple(p) for p in pts], rng)


def _planar(rng):
    from scipy.spatial import cKDTree

    n = rng.randint(60, 350)
    pts = _points(rng, n)
    edges = _delaunay_edges(pts)
    tree = cKDTree(pts)
    kind = rng.random()
    if kind < 0.8:
        keep = []
        for u, v in edges:
            d = float(np.linalg.norm(pts[u] - pts[v]))
            if kind < 0.5:                      # Gabriel 图：以这条边为直径的圆里没有别的点
                mid = (pts[u] + pts[v]) / 2
                near = tree.query_ball_point(mid, d / 2 - 1e-12)
                ok = all(w in (u, v) for w in near)
            else:                               # 相对邻域图：没有点同时比两端点都近
                near = tree.query_ball_point(pts[u], d - 1e-12)
                ok = all(w in (u, v) or np.linalg.norm(pts[w] - pts[v]) >= d - 1e-12 for w in near)
            if ok:
                keep.append((u, v))
        edges = keep
    drop = rng.uniform(0.0, 0.2)
    edges = [e for e in edges if rng.random() >= drop]
    return _finish(n, edges, [tuple(p) for p in pts], rng)


def _city(rng):
    W, H = rng.randint(6, 18), rng.randint(6, 18)
    jitter = rng.uniform(0.0, 0.3)
    pos = [(x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter)) for x in range(W) for y in range(H)]
    index = lambda x, y: x * H + y
    p_del, p_diag = rng.uniform(0.05, 0.3), rng.uniform(0.0, 0.08)
    edges = []
    for x in range(W):
        for y in range(H):
            for dx, dy, diag in ((1, 0, False), (0, 1, False), (1, 1, True), (1, -1, True)):
                if 0 <= x + dx < W and 0 <= y + dy < H:
                    if (diag and rng.random() < p_diag) or (not diag and rng.random() >= p_del):
                        edges.append((index(x, y), index(x + dx, y + dy)))
    n = W * H
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for u, v in edges:                          # 合并少量相邻路口，街区就不全是方的
        if rng.random() < 0.05:
            parent[find(u)] = find(v)
    roots = sorted({find(v) for v in range(n)})
    rid = {r: i for i, r in enumerate(roots)}
    merged = [(rid[find(u)], rid[find(v)]) for u, v in edges]
    mpos = [pos[r] for r in roots]
    return _finish(len(roots), merged, mpos, rng)


def _sparse(rng):
    n = rng.randint(50, 300)
    pts = _points(rng, n)
    cand = sorted(_delaunay_edges(pts), key=lambda e: float(np.linalg.norm(pts[e[0]] - pts[e[1]])))
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree, rest = [], []
    for u, v in cand:
        if find(u) != find(v):
            parent[find(u)] = find(v)
            tree.append((u, v))
        else:
            rest.append((u, v))
    extra = int(rng.uniform(0.05, 0.35) * len(tree))
    rest = rest[: max(extra * 3, 1)]           # 只从较短的边里挑
    rng.shuffle(rest)
    return _finish(n, tree + rest[:extra], [tuple(p) for p in pts], rng)


def _smallworld(rng):
    n = rng.randint(50, 250)
    K = rng.choice((4, 4, 6))
    p = rng.uniform(0.02, 0.2)
    es = set()
    for i in range(n):
        for s in range(1, K // 2 + 1):
            j = (i + s) % n
            if rng.random() < p:
                j = rng.randrange(n)
            if j != i:
                es.add((min(i, j), max(i, j)))
    pos = [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)) for i in range(n)]
    return _finish(n, sorted(es), pos, rng)


def _osmlike(rng):
    from scipy.spatial import cKDTree

    lo, hi = -0.3, 1.3                                   # 先铺在比窗口 [0, 1]² 大的范围里
    if rng.random() < 0.5:                               # 扰动的网格街道
        W = rng.randint(12, 26)
        jit = rng.uniform(0.0, 0.35) * (hi - lo) / W
        pts = np.array([(lo + (hi - lo) * i / (W - 1) + rng.uniform(-jit, jit), lo + (hi - lo) * j / (W - 1) + rng.uniform(-jit, jit))
                        for i in range(W) for j in range(W)])
        idx = lambda i, j: i * W + j
        p_del = rng.uniform(0.1, 0.35)
        edges = [(idx(i, j), idx(i + di, j + dj)) for i in range(W) for j in range(W) for di, dj in ((1, 0), (0, 1))
                 if i + di < W and j + dj < W and rng.random() >= p_del]
        edges += [(idx(i, j), idx(i + 1, j + 1)) for i in range(W - 1) for j in range(W - 1) if rng.random() < 0.03]
    else:                                                # 有机的路网
        n0 = rng.randint(250, 700)
        pts = lo + (hi - lo) * _points(rng, n0)
        tree = cKDTree(pts)
        edges = []
        for u, v in _delaunay_edges(pts):
            d = float(np.linalg.norm(pts[u] - pts[v]))
            near = tree.query_ball_point((pts[u] + pts[v]) / 2, d / 2 - 1e-12)
            if all(w in (u, v) for w in near) and rng.random() >= rng.uniform(0.0, 0.15):
                edges.append((u, v))
    pts = [tuple(float(c) for c in p) for p in pts]
    n = len(pts)
    adj: List[set] = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    spur = rng.uniform(0.04, 0.15)                       # 死胡同：随机加一小段支路
    step = 0.5 / math.sqrt(n)
    for v in range(len(pts)):
        if v < n and rng.random() < spur:
            ang = rng.uniform(0, 2 * math.pi)
            pts.append((pts[v][0] + step * math.cos(ang), pts[v][1] + step * math.sin(ang)))
            adj.append({v})
            adj[v].add(len(pts) - 1)
    inside = [0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in pts]
    out_edges = set()
    stubs = []
    for u in range(len(pts)):                            # 被窗口截断的路：在边界上留一个端点
        if not inside[u]:
            continue
        for v in list(adj[u]):
            if not inside[v]:
                (x0, y0), (x1, y1) = pts[u], pts[v]
                tt = min([t for t in ((0 - x0) / (x1 - x0) if x1 != x0 else 2, (1 - x0) / (x1 - x0) if x1 != x0 else 2,
                                      (0 - y0) / (y1 - y0) if y1 != y0 else 2, (1 - y0) / (y1 - y0) if y1 != y0 else 2)
                          if 0 <= t <= 1] or [1.0])
                pts.append((x0 + tt * (x1 - x0), y0 + tt * (y1 - y0)))
                adj.append({u})
                inside.append(True)
                stubs.append(len(pts) - 1)
                out_edges.add((u, len(pts) - 1))
    keep = [v for v in range(len(pts)) if inside[v]]
    alive = set(keep)
    nb = {v: {u for u in adj[v] if u in alive} for v in keep}
    for v, _ in out_edges:
        nb[v] |= {w for (a, w) in out_edges if a == v}
    stub_set = set(stubs)
    order = list(keep)
    rng.shuffle(order)
    for v in order:                                      # 去掉大部分度数为 2 的点（OSM 转换时去掉描述形状的中间点）
        if v in stub_set or v not in nb or len(nb[v]) != 2 or rng.random() < 0.35:
            continue
        a, b = sorted(nb[v])
        if b in nb[a]:
            continue
        nb[a].discard(v)
        nb[b].discard(v)
        nb[a].add(b)
        nb[b].add(a)
        del nb[v]
    ids = sorted(nb)
    if len(ids) > 420:
        return None
    index = {v: i for i, v in enumerate(ids)}
    es = {(min(index[v], index[u]), max(index[v], index[u])) for v in ids for u in nb[v]}
    return _finish(len(ids), sorted(es), [pts[v] for v in ids], rng)


_GEN = {"grid": _grid, "dungeon": _dungeon, "rgg": _rgg, "planar": _planar, "city": _city, "sparse": _sparse,
        "smallworld": _smallworld, "osmlike": _osmlike}


def generate(family: str, seed: int):
    """一张某类的图：(节点数, 边列表, 坐标或 None)。同一个种子结果相同；节点太少时换个子种子重试。"""
    for attempt in range(50):
        rng = random.Random(f"{family}/{seed}/{attempt}")
        out = _GEN[family](rng)
        if out is not None:
            return out
    raise RuntimeError(f"{family} 种子 {seed}：50 次都没生成出够大的图")


# --------------------------------------------------------------------------- 图库
def build_bank(path, n_maps: int, seed: int = 0, upstream: bool = True) -> Dict[str, int]:
    """生成 n_maps 张程序图（按 FAMILY_WEIGHTS 分配），upstream 为真时再加上游的 152 张地牢训练图，存成一个 npz。"""
    rng = random.Random(f"bank/{seed}")
    names, sizes, edge_list, pos_list = [], [], [], []
    families = list(FAMILY_WEIGHTS)
    weights = [FAMILY_WEIGHTS[f] for f in families]
    for i in range(n_maps):
        fam = rng.choices(families, weights)[0]
        n, edges, pos = generate(fam, seed * 1_000_003 + i)
        names.append(f"{fam}/{seed}/{i}")
        sizes.append(n)
        edge_list.append(edges)
        pos_list.append(pos)
    if upstream:
        from epg.data import load_graph

        for i in range(152):
            g = load_graph("Dungeon_train", exits=[0], index=i)
            names.append(f"dungeon_train/{i}")
            sizes.append(g.n_nodes)
            edge_list.append([tuple(e) for e in g.edges])
            pos_list.append(None)
    offsets = np.cumsum([0] + [len(e) for e in edge_list])
    edges_flat = np.array([e for es in edge_list for e in es], dtype=np.int32).reshape(-1, 2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, names=np.array(names), n=np.array(sizes, dtype=np.int32), edge_off=offsets.astype(np.int64),
                        edges=edges_flat)
    counts: Dict[str, int] = {}
    for name in names:
        counts[name.split("/")[0]] = counts.get(name.split("/")[0], 0) + 1
    return counts


def extend_bank(src, dst, extra: Dict[str, int], seed: int = 1) -> Dict[str, int]:
    """在已有的图库后面接着加图（extra：类别 -> 张数），已有的图和编号不变（旧标签照样能用）。"""
    data = np.load(Path(src), allow_pickle=False)
    names = [str(x) for x in data["names"]]
    sizes = data["n"].tolist()
    off = data["edge_off"]
    edge_list = [[tuple(e) for e in data["edges"][off[i]:off[i + 1]].tolist()] for i in range(len(names))]
    for fam, count in extra.items():
        for i in range(count):
            n, edges, _ = generate(fam, seed * 1_000_003 + i)
            names.append(f"{fam}/{seed}/{i}")
            sizes.append(n)
            edge_list.append(edges)
    offsets = np.cumsum([0] + [len(e) for e in edge_list])
    edges_flat = np.array([e for es in edge_list for e in es], dtype=np.int32).reshape(-1, 2)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(dst), names=np.array(names), n=np.array(sizes, dtype=np.int32),
                        edge_off=offsets.astype(np.int64), edges=edges_flat)
    counts: Dict[str, int] = {}
    for name in names:
        counts[name.split("/")[0]] = counts.get(name.split("/")[0], 0) + 1
    return counts


class MapBank:
    """读图库：图的边、距离矩阵（int16，按需计算并缓存）、邻居表。"""

    def __init__(self, path) -> None:
        data = np.load(Path(path), allow_pickle=False)
        self.names: List[str] = [str(s) for s in data["names"]]
        self.n = data["n"].astype(np.int64)
        self.edge_off = data["edge_off"]
        self.edges_flat = data["edges"]
        self._dist: Dict[int, np.ndarray] = {}
        self._nbr: Dict[int, List[Tuple[int, ...]]] = {}

    def __len__(self) -> int:
        return len(self.names)

    def edges(self, i: int) -> np.ndarray:
        return self.edges_flat[self.edge_off[i]:self.edge_off[i + 1]]

    def neighbors(self, i: int) -> List[Tuple[int, ...]]:
        if i not in self._nbr:
            adj: List[List[int]] = [[] for _ in range(int(self.n[i]))]
            for u, v in self.edges(i).tolist():
                adj[u].append(v)
                adj[v].append(u)
            self._nbr[i] = [tuple(sorted(a)) for a in adj]
        return self._nbr[i]

    def dist(self, i: int) -> np.ndarray:
        if i not in self._dist:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import shortest_path

            n = int(self.n[i])
            e = self.edges(i)
            m = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
            d = shortest_path(m, directed=False, unweighted=True)
            self._dist[i] = d.astype(np.int16)
        return self._dist[i]

    def precompute(self, ids: Optional[Sequence[int]] = None) -> None:
        for i in (range(len(self)) if ids is None else ids):
            self.dist(int(i))
            self.neighbors(int(i))

    def graph(self, i: int, exits: Sequence[int]):
        from pursuit_env import GraphMap

        return GraphMap(int(self.n[i]), [tuple(e) for e in self.edges(i).tolist()], sorted(int(x) for x in exits),
                        name=self.names[i])


def choose_exits(D: np.ndarray, nbrs: Sequence[Tuple[int, ...]], m: int, rng: random.Random,
                 strategy: Optional[str] = None, weights: Optional[Dict[str, float]] = None) -> List[int]:
    """在一张图上选 m 个出口。strategy 为 None 时按 weights（默认 EXIT_STRATEGIES，即第一版的比例）随机选一种。"""
    n = len(nbrs)
    m = max(1, min(m, n // 3))
    if strategy is None:
        w = weights or EXIT_STRATEGIES
        strategy = rng.choices(list(w), list(w.values()))[0]
    nodes = list(range(n))
    if strategy == "stubs":                     # 度数为 1 的点里尽量分散地选（像 OSM 图的边界端点）；不够时用度数最低的补
        pool = sorted(nodes, key=lambda v: (len(nbrs[v]), rng.random()))
        ones = [v for v in pool if len(nbrs[v]) == 1]
        cand = ones if len(ones) >= m else pool[:max(m, len(ones))]
        out = [rng.choice(cand)]
        best = D[out[0]].astype(float)
        while len(out) < m:
            rest = [u for u in cand if u not in out]
            top = max(best[u] for u in rest)
            v = rng.choice([u for u in rest if best[u] >= top - 1])
            out.append(v)
            best = np.minimum(best, D[v])
        return sorted(out)
    if strategy == "uniform":
        return sorted(rng.sample(nodes, m))
    if strategy == "boundary":                  # 离图的中心远、度数低的点更可能是出口（像被范围截断的路口）
        center = int(np.argmin(D.max(axis=1)))
        far = D[center].astype(float)
        w = [(far[v] + 1) ** 2 / len(nbrs[v]) for v in nodes]
        out: List[int] = []
        while len(out) < m:
            v = rng.choices(nodes, w)[0]
            if v not in out:
                out.append(v)
        return sorted(out)
    if strategy == "spread":                    # 依次取离已选出口最远的点（并列时随机）
        out = [rng.randrange(n)]
        best = D[out[0]].astype(float)
        while len(out) < m:
            top = float(best.max())
            v = rng.choice([u for u in nodes if best[u] >= top - 1 and u not in out])
            out.append(v)
            best = np.minimum(best, D[v])
        return sorted(out)
    # cluster：几个中心附近
    c = rng.randint(1, min(3, m))
    centers = rng.sample(nodes, c)
    radius = rng.randint(1, 4)
    pool = sorted({u for s in centers for u in nodes if D[s, u] <= radius})
    if len(pool) < m:
        pool = nodes
    return sorted(rng.sample(pool, m))


def summary(path) -> Dict[str, object]:
    bank = MapBank(path)
    fams: Dict[str, List[int]] = {}
    for name, n in zip(bank.names, bank.n.tolist()):
        fams.setdefault(name.split("/")[0], []).append(n)
    return {f: {"maps": len(v), "nodes_min": min(v), "nodes_median": int(np.median(v)), "nodes_max": max(v)}
            for f, v in sorted(fams.items())}


if __name__ == "__main__":
    import sys

    print(json.dumps(summary(sys.argv[1]), ensure_ascii=False, indent=1))
