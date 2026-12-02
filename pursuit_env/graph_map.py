"""地图：不可变的无权无向连通图，带节点类型（普通 / 出口）。

内部节点编号恒为 0..N-1 的连续整数；地图文件里的原始标签保存在映射表中。
邻居按节点编号升序排列——动作编号直接依赖这个顺序。
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Dict, Hashable, Iterable, List, Optional, Sequence, Tuple, Union

from .types import MapError

FORMAT_VERSION = 1
NORMAL = "normal"
EXIT = "exit"

PathLike = Union[str, Path]


class GraphMap:
    """不可变地图对象。

    直接构造时使用内部编号；通常用 :meth:`load`、:meth:`from_dict`、
    :meth:`from_edges` 或 :meth:`grid` 创建。
    """

    __slots__ = ("_adj", "_is_exit", "_exits", "_edges", "_labels", "_index", "_pos",
                 "_name", "_dist", "_max_degree")

    def __init__(
        self,
        n_nodes: int,
        edges: Iterable[Tuple[int, int]],
        exits: Iterable[int],
        *,
        labels: Optional[Sequence[Hashable]] = None,
        pos: Optional[Sequence[Optional[Tuple[float, float]]]] = None,
        name: str = "",
    ) -> None:
        if isinstance(n_nodes, bool) or not isinstance(n_nodes, int) or n_nodes < 1:
            raise MapError("节点数必须是不小于 1 的整数")

        neigh: List[set] = [set() for _ in range(n_nodes)]
        for edge in edges:
            try:
                u, v = edge
            except (TypeError, ValueError):
                raise MapError(f"边必须是两个节点组成的对：{edge!r}") from None
            for x in (u, v):
                if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < n_nodes:
                    raise MapError(f"边 {edge!r} 引用了不存在的节点 {x!r}")
            if u == v:
                raise MapError(f"不允许自环：节点 {u}")
            neigh[u].add(v)   # 用集合存储，重边自动去除
            neigh[v].add(u)

        exit_set = set()
        for x in exits:
            if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < n_nodes:
                raise MapError(f"出口引用了不存在的节点 {x!r}")
            exit_set.add(x)
        if not exit_set:
            raise MapError("地图至少需要 1 个出口节点")

        if labels is None:
            label_t: Tuple[Hashable, ...] = tuple(range(n_nodes))
        else:
            label_t = tuple(labels)
            if len(label_t) != n_nodes:
                raise MapError("labels 的长度必须等于节点数")
            if len(set(label_t)) != n_nodes:
                raise MapError("节点标签不能重复")

        if pos is None:
            pos_t: Tuple[Optional[Tuple[float, float]], ...] = (None,) * n_nodes
        else:
            if len(pos) != n_nodes:
                raise MapError("pos 的长度必须等于节点数")
            pos_t = tuple(None if p is None else (float(p[0]), float(p[1])) for p in pos)

        adj = tuple(tuple(sorted(s)) for s in neigh)

        # 连通性：地图必须连通
        n_components = _count_components(adj)
        if n_components != 1:
            raise MapError(
                f"地图不连通（共 {n_components} 个连通分量）。"
                "不连通的图应拆成多张地图分别使用，"
                "可用 pursuit_env.split_components() 或命令 "
                "`python -m pursuit_env split` 拆分。"
            )

        set_ = object.__setattr__
        set_(self, "_adj", adj)
        set_(self, "_is_exit", tuple(i in exit_set for i in range(n_nodes)))
        set_(self, "_exits", tuple(sorted(exit_set)))
        set_(self, "_edges", tuple((u, v) for u in range(n_nodes) for v in adj[u] if u < v))
        set_(self, "_labels", label_t)
        set_(self, "_index", {lab: i for i, lab in enumerate(label_t)})
        set_(self, "_pos", pos_t)
        set_(self, "_name", str(name))
        set_(self, "_dist", [None] * n_nodes)   # 惰性缓存：每个源点一次 BFS
        set_(self, "_max_degree", max(len(a) for a in adj))

    # -- 不可变 ------------------------------------------------------------- #
    def __setattr__(self, key: str, value: Any) -> None:
        raise AttributeError("GraphMap 是不可变对象")

    def __delattr__(self, key: str) -> None:
        raise AttributeError("GraphMap 是不可变对象")

    def __repr__(self) -> str:
        return (f"GraphMap(name={self._name!r}, nodes={self.n_nodes}, "
                f"edges={len(self._edges)}, exits={list(self._exits)})")

    # -- 基本查询 ----------------------------------------------------------- #
    @property
    def name(self) -> str:
        return self._name

    @property
    def n_nodes(self) -> int:
        return len(self._adj)

    @property
    def nodes(self) -> range:
        return range(len(self._adj))

    @property
    def edges(self) -> Tuple[Tuple[int, int], ...]:
        """所有边，每条写成 (u, v) 且 u < v，按字典序排列。"""
        return self._edges

    @property
    def exits(self) -> Tuple[int, ...]:
        """所有出口节点，升序。"""
        return self._exits

    @property
    def max_degree(self) -> int:
        """全图最大度数；动作空间大小上限为 max_degree + 1。"""
        return self._max_degree

    def _check(self, v: int) -> None:
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < len(self._adj):
            raise MapError(f"节点 {v!r} 不存在")

    def neighbors(self, v: int) -> Tuple[int, ...]:
        """节点 v 的邻居，按编号升序。"""
        self._check(v)
        return self._adj[v]

    def degree(self, v: int) -> int:
        self._check(v)
        return len(self._adj[v])

    def has_edge(self, u: int, v: int) -> bool:
        self._check(u)
        self._check(v)
        return v in self._adj[u]

    def is_exit(self, v: int) -> bool:
        self._check(v)
        return self._is_exit[v]

    def node_type(self, v: int) -> str:
        return EXIT if self.is_exit(v) else NORMAL

    def label(self, v: int) -> Hashable:
        """内部编号 -> 地图文件中的原始标签。"""
        self._check(v)
        return self._labels[v]

    def index_of(self, label: Hashable) -> int:
        """原始标签 -> 内部编号。"""
        try:
            return self._index[label]
        except KeyError:
            raise MapError(f"没有标签为 {label!r} 的节点") from None

    def pos(self, v: int) -> Optional[Tuple[float, float]]:
        """节点坐标（仅供绘图，不参与规则）；没有则为 None。"""
        self._check(v)
        return self._pos[v]

    # -- 最短路 ------------------------------------------------------------- #
    def distances_from(self, u: int) -> Tuple[int, ...]:
        """从 u 到所有节点的距离（最短路径的边数）。首次查询时做一次 BFS 并缓存。"""
        self._check(u)
        cached = self._dist[u]
        if cached is None:
            dist = [-1] * len(self._adj)
            dist[u] = 0
            queue = deque([u])
            while queue:
                x = queue.popleft()
                for y in self._adj[x]:
                    if dist[y] < 0:
                        dist[y] = dist[x] + 1
                        queue.append(y)
            cached = tuple(dist)
            self._dist[u] = cached
        return cached

    def distance(self, u: int, v: int) -> int:
        """u 与 v 之间最短路径的边数。地图连通，结果总是有限值。"""
        self._check(v)
        return self.distances_from(u)[v]

    def next_hop(self, u: int, v: int) -> int:
        """从 u 沿最短路走向 v 的下一个节点；u == v 时返回 u。

        有多条最短路时取编号最小的邻居，保证结果确定。
        """
        if u == v:
            self._check(u)
            return u
        to_v = self.distances_from(v)
        target = to_v[u] - 1
        for w in self.neighbors(u):
            if to_v[w] == target:
                return w
        raise MapError(f"节点 {u} 与 {v} 之间没有路径")  # 连通图上不会发生

    def shortest_path(self, u: int, v: int) -> Tuple[int, ...]:
        """从 u 到 v 的一条最短路径（含两端）。"""
        path = [u]
        while path[-1] != v:
            path.append(self.next_hop(path[-1], v))
        return tuple(path)

    def nodes_within(self, v: int, radius: int) -> Tuple[int, ...]:
        """与 v 的距离不超过 radius 的所有节点，升序。"""
        dist = self.distances_from(v)
        return tuple(i for i, d in enumerate(dist) if d <= radius)

    # -- 构造 --------------------------------------------------------------- #
    @classmethod
    def from_edges(
        cls,
        edges: Iterable[Tuple[Hashable, Hashable]],
        exits: Iterable[Hashable],
        *,
        nodes: Optional[Iterable[Hashable]] = None,
        pos: Optional[Dict[Hashable, Tuple[float, float]]] = None,
        name: str = "",
    ) -> "GraphMap":
        """用任意标签的边列表构造地图。

        nodes 给出节点顺序（决定内部编号）；省略时按标签在边列表中首次出现的顺序编号。
        """
        edge_list = [tuple(e) for e in edges]
        exit_list = list(exits)
        if nodes is None:
            order: List[Hashable] = []
            seen = set()
            for lab in [x for e in edge_list for x in e] + exit_list:
                if lab not in seen:
                    seen.add(lab)
                    order.append(lab)
        else:
            order = list(nodes)
        exit_set = set(exit_list)
        known = set(order)
        for lab in exit_list:
            if lab not in known:
                raise MapError(f"出口引用了不存在的节点 {lab!r}")
        data = {
            "version": FORMAT_VERSION,
            "name": name,
            "nodes": [
                {"id": lab, "type": EXIT if lab in exit_set else NORMAL,
                 **({"pos": list(pos[lab])} if pos and lab in pos else {})}
                for lab in order
            ],
            "edges": [list(e) for e in edge_list],
        }
        return cls.from_dict(data)

    @classmethod
    def grid(
        cls,
        rows: int,
        cols: int,
        exits: Optional[Iterable[int]] = None,
        *,
        name: str = "",
    ) -> "GraphMap":
        """生成 rows x cols 的四邻接网格地图。

        节点编号为 行号 * cols + 列号；exits 省略时取四个角。
        """
        if rows < 1 or cols < 1:
            raise MapError("rows 和 cols 必须不小于 1")
        edges = []
        for r in range(rows):
            for c in range(cols):
                v = r * cols + c
                if c + 1 < cols:
                    edges.append((v, v + 1))
                if r + 1 < rows:
                    edges.append((v, v + cols))
        if exits is None:
            exits = sorted({0, cols - 1, (rows - 1) * cols, rows * cols - 1})
        pos = [(float(c), float(-r)) for r in range(rows) for c in range(cols)]
        return cls(rows * cols, edges, exits, pos=pos, name=name or f"grid_{rows}x{cols}")

    @classmethod
    def from_networkx(cls, graph: Any, exits: Iterable[Hashable], *, name: str = "") -> "GraphMap":
        """从 networkx 无向图构造。节点属性 pos（二元组）若存在则保留。"""
        if graph.is_directed():
            raise MapError("只支持无向图")
        pos = {}
        for lab, attrs in graph.nodes(data=True):
            p = attrs.get("pos")
            if p is not None:
                pos[lab] = (float(p[0]), float(p[1]))
        return cls.from_edges(graph.edges(), exits, nodes=list(graph.nodes()), pos=pos, name=name)

    def to_networkx(self) -> Any:
        """转为 networkx.Graph（需要已安装 networkx）。节点为内部编号。"""
        import networkx as nx

        g = nx.Graph(name=self._name)
        for v in self.nodes:
            attrs: Dict[str, Any] = {"type": self.node_type(v), "label": self._labels[v]}
            if self._pos[v] is not None:
                attrs["pos"] = self._pos[v]
            g.add_node(v, **attrs)
        g.add_edges_from(self._edges)
        return g

    # -- 序列化 ------------------------------------------------------------- #
    def to_dict(self) -> dict:
        nodes = []
        for v in self.nodes:
            entry: Dict[str, Any] = {"id": self._labels[v], "type": self.node_type(v)}
            if self._pos[v] is not None:
                entry["pos"] = list(self._pos[v])
            nodes.append(entry)
        return {
            "version": FORMAT_VERSION,
            "name": self._name,
            "nodes": nodes,
            "edges": [[self._labels[u], self._labels[v]] for u, v in self._edges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GraphMap":
        labels, types, pos, edges = _parse_map_dict(data)
        index = {lab: i for i, lab in enumerate(labels)}
        int_edges = []
        for a, b in edges:
            for x in (a, b):
                if x not in index:
                    raise MapError(f"边 [{a!r}, {b!r}] 引用了不存在的节点 {x!r}")
            int_edges.append((index[a], index[b]))
        exits = [i for i, t in enumerate(types) if t == EXIT]
        has_pos = any(p is not None for p in pos)
        return cls(len(labels), int_edges, exits, labels=labels,
                   pos=pos if has_pos else None, name=str(data.get("name", "")))

    def save(self, path: PathLike) -> None:
        """保存为 JSON 地图文件。"""
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: PathLike) -> "GraphMap":
        """读取并校验 JSON 地图文件。"""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise MapError(f"地图文件不是合法的 JSON：{exc}") from None
        gmap = cls.from_dict(data)
        if not gmap.name:
            object.__setattr__(gmap, "_name", Path(path).stem)
        return gmap


# --------------------------------------------------------------------------- #
# 模块级工具
# --------------------------------------------------------------------------- #
def _count_components(adj: Sequence[Sequence[int]]) -> int:
    seen = [False] * len(adj)
    count = 0
    for start in range(len(adj)):
        if seen[start]:
            continue
        count += 1
        seen[start] = True
        stack = [start]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if not seen[y]:
                    seen[y] = True
                    stack.append(y)
    return count


def _parse_map_dict(data: Any):
    """把地图文件内容解析为 (labels, types, pos, edges)，只做格式检查。"""
    if not isinstance(data, dict):
        raise MapError("地图数据必须是 JSON 对象")
    version = data.get("version", FORMAT_VERSION)
    if version != FORMAT_VERSION:
        raise MapError(f"不支持的地图格式版本 {version!r}（当前为 {FORMAT_VERSION}）")
    raw_nodes = data.get("nodes")
    raw_edges = data.get("edges")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise MapError('地图缺少非空的 "nodes" 列表')
    if not isinstance(raw_edges, list):
        raise MapError('地图缺少 "edges" 列表')

    labels: List[Hashable] = []
    types: List[str] = []
    pos: List[Optional[Tuple[float, float]]] = []
    seen = set()
    for entry in raw_nodes:
        if not isinstance(entry, dict) or "id" not in entry:
            raise MapError(f'节点必须写成含 "id" 的对象：{entry!r}')
        lab = entry["id"]
        if isinstance(lab, bool) or not isinstance(lab, (int, str)):
            raise MapError(f"节点 id 必须是整数或字符串：{lab!r}")
        if lab in seen:
            raise MapError(f"节点 id 重复：{lab!r}")
        seen.add(lab)
        ntype = entry.get("type", NORMAL)
        if ntype not in (NORMAL, EXIT):
            raise MapError(f'节点类型只能是 "{NORMAL}" 或 "{EXIT}"：{ntype!r}')
        p = entry.get("pos")
        if p is not None:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise MapError(f"节点 {lab!r} 的 pos 必须是两个数")
            p = (float(p[0]), float(p[1]))
        labels.append(lab)
        types.append(ntype)
        pos.append(p)

    edges: List[Tuple[Hashable, Hashable]] = []
    for e in raw_edges:
        if not isinstance(e, (list, tuple)) or len(e) != 2:
            raise MapError(f"边必须是两个节点组成的列表：{e!r}")
        edges.append((e[0], e[1]))
    return labels, types, pos, edges


def inspect_map_data(data: Any) -> dict:
    """对一份地图数据做“体检”，不要求它已经合法。

    返回 ``{"loadable", "problems", "notes", "stats", "component_of"}``：

    - loadable      能否被 ``GraphMap.from_dict`` 加载
    - problems      阻止加载的问题（中文说明）；为空即可加载
    - notes         不影响加载的提示（例如重边会被自动去除）
    - stats         nodes / edges / exits / components / max_degree / has_positions
    - component_of  每个节点（按文件中的顺序）所属的连通分量编号

    数据连基本结构都不对（不是对象、节点 id 重复、边引用了不存在的节点等）时抛出 MapError。
    地图构建器用它来实时显示校验结果，并允许保存尚未完成的草稿。
    """
    labels, types, pos, edges = _parse_map_dict(data)
    index = {lab: i for i, lab in enumerate(labels)}
    n = len(labels)
    adj: List[set] = [set() for _ in range(n)]
    self_loops = 0
    duplicates = 0
    for a, b in edges:
        for x in (a, b):
            if x not in index:
                raise MapError(f"边 [{a!r}, {b!r}] 引用了不存在的节点 {x!r}")
        u, v = index[a], index[b]
        if u == v:
            self_loops += 1
            continue
        if v in adj[u]:
            duplicates += 1
            continue
        adj[u].add(v)
        adj[v].add(u)

    component_of = [-1] * n
    n_comp = 0
    for start in range(n):
        if component_of[start] >= 0:
            continue
        component_of[start] = n_comp
        stack = [start]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if component_of[y] < 0:
                    component_of[y] = n_comp
                    stack.append(y)
        n_comp += 1

    n_exits = sum(1 for t in types if t == EXIT)
    problems: List[str] = []
    notes: List[str] = []
    if n_exits == 0:
        problems.append("没有出口节点：至少需要 1 个")
    if n_comp > 1:
        problems.append(f"地图不连通：共 {n_comp} 个连通分量，需要连成一片或拆成多张地图")
    if self_loops:
        problems.append(f"有 {self_loops} 条自环边（两端是同一个节点）")
    if duplicates:
        notes.append(f"有 {duplicates} 条重复的边，加载时会自动去除")
    if not all(p is not None for p in pos):
        notes.append("部分节点没有坐标，绘图时会自动排布")
    return {
        "loadable": not problems,
        "problems": problems,
        "notes": notes,
        "stats": {
            "nodes": n,
            "edges": sum(len(a) for a in adj) // 2,
            "exits": n_exits,
            "components": n_comp,
            "max_degree": max((len(a) for a in adj), default=0),
            "has_positions": all(p is not None for p in pos),
        },
        "component_of": component_of,
    }


def split_components(data: dict) -> List[dict]:
    """把一份（可能不连通的）地图数据按连通分量拆成多份地图数据。

    输入和输出都是地图文件格式的字典；节点保持原有顺序和标签，
    各分量按其中最靠前的节点排序。已经连通的地图返回只含一份的列表。

    本函数不检查出口：没有出口的分量在 ``GraphMap.from_dict`` 时会被拒绝，
    需要先为它指定出口，或者丢弃这个分量。
    """
    labels, types, pos, edges = _parse_map_dict(data)
    index = {lab: i for i, lab in enumerate(labels)}
    adj: List[set] = [set() for _ in labels]
    for a, b in edges:
        for x in (a, b):
            if x not in index:
                raise MapError(f"边 [{a!r}, {b!r}] 引用了不存在的节点 {x!r}")
        if a == b:
            raise MapError(f"不允许自环：节点 {a!r}")
        adj[index[a]].add(index[b])
        adj[index[b]].add(index[a])

    comp = [-1] * len(labels)
    n_comp = 0
    for start in range(len(labels)):
        if comp[start] >= 0:
            continue
        comp[start] = n_comp
        stack = [start]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if comp[y] < 0:
                    comp[y] = n_comp
                    stack.append(y)
        n_comp += 1

    base = str(data.get("name", "")) or "map"
    parts: List[dict] = []
    for c in range(n_comp):
        members = [i for i in range(len(labels)) if comp[i] == c]
        nodes = []
        for i in members:
            entry: Dict[str, Any] = {"id": labels[i], "type": types[i]}
            if pos[i] is not None:
                entry["pos"] = list(pos[i])
            nodes.append(entry)
        seen_edges = set()
        part_edges = []
        for i in members:
            for j in sorted(adj[i]):
                key = (min(i, j), max(i, j))
                if key not in seen_edges:
                    seen_edges.add(key)
                    part_edges.append([labels[key[0]], labels[key[1]]])
        parts.append({
            "version": FORMAT_VERSION,
            "name": base if n_comp == 1 else f"{base}_part{c + 1}",
            "nodes": nodes,
            "edges": part_edges,
        })
    return parts
