"""读取 EPG 原仓库自带的地图和初始条件，转成 pursuit-env 的地图与环境。

原仓库的地图是邻接矩阵文本（第一行节点数，之后是 0/1 矩阵，对角线为 1 表示可以原地停留）。
我核对过全部 182 张图：都是对称、无权、连通的，最大度数不超过 8，可以直接用于本环境。

读取初始条件（.npz）需要 numpy；只读地图不需要。
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from pursuit_env import GraphMap, MapError, PursuitEnv, Role, RuleConfig, ScenarioError

# EPG 原仓库（https://github.com/Cahemgco/EPG_code）的位置：默认 epg/upstream/EPG_code，也可以用环境变量 EPG_CODE_DIR 指定
UPSTREAM_DIR = Path(os.environ.get("EPG_CODE_DIR") or Path(__file__).resolve().parent / "upstream" / "EPG_code")
MULTI_EXIT_SUBDIR = Path("multi-exit") / "5vs1-pursuer"
N_PURSUERS = 5                 # 原仓库有出口场景的设置：5 名追捕者、8 个出口
N_EXITS = 8
TRAIN_HORIZON = 10             # 原测试的时限
TRAIN_MIN_EXIT_DISTANCE = 6    # 原测试的初始条件里逃逸者离最近出口至少 6 步

__all__ = ["EPGCase", "available_maps", "read_adjacency", "load_graph", "case_sets", "load_cases",
           "sample_case", "sample_cases", "make_env"]

PathLike = Union[str, Path]

# 初始条件集合 -> (地图目录名, 初始条件文件)。Grid 与 ScotlandYard 各是一张图配 1000 组初始条件；
# Dungeon 的两个集合是每张图配一组。
_CASE_SETS: Dict[str, Tuple[str, str]] = {
    "Grid": ("Grid", "grid.npz"),
    "ScotlandYard": ("ScotlandYard", "SY.npz"),
    "Dungeon_test": ("Dungeon_test", "test.npz"),
    "Dungeon_train": ("Dungeon_train", "train.npz"),
}


@dataclass(frozen=True)
class EPGCase:
    """一组初始条件：一张地图（含 8 个出口）、5 名追捕者和 1 名逃逸者的起点。"""

    set_name: str
    index: int
    graph: GraphMap
    pursuers: Tuple[int, ...]
    evader: int
    exit_order: Optional[Tuple[int, ...]] = None    # 原数据里出口的排列顺序；None 表示按编号升序

    @property
    def exits(self) -> Tuple[int, ...]:
        """出口节点，按编号升序。"""
        return self.graph.exits

    @property
    def evader_starts_captured(self) -> bool:
        """逃逸者是否和某名追捕者同一节点开局。

        原实现开局不判抓捕；本环境会在第 0 步的初始结算里直接判被捕，这样的初始条件在本环境里没有意义。
        原仓库 ScotlandYard 的 1000 组初始条件全部属于这种情况（逃逸者总是和 0 号追捕者同起点）。
        """
        return self.evader in self.pursuers


def _adj_root(upstream_dir: Optional[PathLike]) -> Path:
    root = Path(upstream_dir or UPSTREAM_DIR) / "data" / "adj_file"
    if not root.is_dir():
        raise FileNotFoundError(f"没有找到 EPG 原仓库的地图目录：{root}（把 https://github.com/Cahemgco/EPG_code "
                                "克隆到 epg/upstream/EPG_code，或用环境变量 EPG_CODE_DIR 指定它的位置）")
    return root


def _adj_files(name: str, upstream_dir: Optional[PathLike]) -> List[Path]:
    folder = _adj_root(upstream_dir) / name
    if not folder.is_dir():
        known = "、".join(sorted(available_maps(upstream_dir)))
        raise ScenarioError(f"没有名为 {name!r} 的 EPG 地图。可用的有：{known}")
    return sorted(folder.glob("adj_matrix_*.txt"))     # 与原实现相同的排序


def available_maps(upstream_dir: Optional[PathLike] = None) -> Dict[str, int]:
    """原仓库里的地图：名字 -> 这个名字下有几张图。"""
    return {d.name: len(list(d.glob("adj_matrix_*.txt")))
            for d in sorted(_adj_root(upstream_dir).iterdir()) if d.is_dir()}


def read_adjacency(path: PathLike) -> Tuple[int, List[Tuple[int, int]]]:
    """解析原仓库的邻接矩阵文件，返回 (节点数, 边列表)。对角线上的自环被去掉。"""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    try:
        n = int(lines[0].strip())
        rows = [[int(x) for x in line.split()] for line in lines[1:] if line.strip()]
    except (ValueError, IndexError):
        raise MapError(f"{path} 不是 EPG 的邻接矩阵文件") from None
    if len(rows) != n or any(len(r) != n for r in rows):
        raise MapError(f"{path}：矩阵大小与第一行声明的节点数 {n} 不符")
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if rows[i][j] != rows[j][i]:
                raise MapError(f"{path}：邻接矩阵不对称（{i} 与 {j}），本环境只支持无向图")
            if rows[i][j]:
                edges.append((i, j))
    return n, edges


def load_graph(name: str, exits: Iterable[int], index: int = 0,
               upstream_dir: Optional[PathLike] = None) -> GraphMap:
    """把原仓库的一张图转成 GraphMap。节点编号与原文件一致。

    name   地图名，见 available_maps()
    exits  出口节点（原仓库的地图文件不含出口，出口属于初始条件）
    index  同名地图有多张时取第几张（Dungeon_train、Dungeon_test）
    """
    files = _adj_files(name, upstream_dir)
    if not 0 <= index < len(files):
        raise ScenarioError(f"{name} 只有 {len(files)} 张图，index={index} 越界")
    n, edges = read_adjacency(files[index])
    pos = None
    if name == "Grid" and n == 100:        # 10×10 网格，按行编号；补上坐标方便绘图和在构建器里查看
        pos = [(float(v % 10), -float(v // 10)) for v in range(n)]
    label = name if len(files) == 1 else f"{name}_{index:03d}"
    return GraphMap(n, edges, [int(x) for x in exits], pos=pos, name=f"epg_{label}")


def case_sets() -> Tuple[str, ...]:
    """原仓库提供了初始条件的集合。"""
    return tuple(_CASE_SETS)


def load_cases(set_name: str, indices: Optional[Sequence[int]] = None,
               upstream_dir: Optional[PathLike] = None) -> List[EPGCase]:
    """读取原仓库有出口场景的初始条件。

    set_name  "Grid"（1000 组）、"ScotlandYard"（1000 组）、"Dungeon_test"（20 组）、"Dungeon_train"（152 组）
    indices   只取其中几组；省略时取全部
    """
    if set_name not in _CASE_SETS:
        raise ScenarioError(f"没有名为 {set_name!r} 的初始条件集合。可用的有：{'、'.join(_CASE_SETS)}")
    try:
        import numpy as np
    except ImportError:
        raise RuntimeError("读取 EPG 的初始条件需要 numpy：pip install numpy") from None
    map_name, init_file = _CASE_SETS[set_name]
    path = Path(upstream_dir or UPSTREAM_DIR) / MULTI_EXIT_SUBDIR / "init" / init_file
    if not path.is_file():
        raise FileNotFoundError(f"没有找到初始条件文件：{path}")
    data = np.load(path, allow_pickle=False)
    total = len(data["target"])
    files = _adj_files(map_name, upstream_dir)
    parsed: Dict[int, Tuple[int, List[Tuple[int, int]]]] = {}
    cases = []
    for i in (range(total) if indices is None else indices):
        if not 0 <= i < total:
            raise ScenarioError(f"{set_name} 只有 {total} 组初始条件，index={i} 越界")
        file_index = i % len(files)
        if file_index not in parsed:
            parsed[file_index] = read_adjacency(files[file_index])
        n, edges = parsed[file_index]
        pos = [(float(v % 10), -float(v // 10)) for v in range(n)] if map_name == "Grid" and n == 100 else None
        label = map_name if len(files) == 1 else f"{map_name}_{file_index:03d}"
        order = tuple(int(x) for x in data["exit"][i])
        graph = GraphMap(n, edges, order, pos=pos, name=f"epg_{label}")
        cases.append(EPGCase(set_name, i, graph, tuple(int(x) for x in data["robot"][i]), int(data["target"][i]),
                             exit_order=order))
    return cases


def sample_case(name: str, seed: int, index: int = 0, *, n_pursuers: int = N_PURSUERS, n_exits: int = N_EXITS,
                min_exit_distance: int = TRAIN_MIN_EXIT_DISTANCE,
                upstream_dir: Optional[PathLike] = None) -> EPGCase:
    """在原仓库的某张图上随机生成一组初始条件。

    这是本项目自己的采样方式，不是原论文的初始条件分布：均匀抽出口，逃逸者离每个出口至少
    min_exit_distance 步，追捕者不在出口上、也不和逃逸者同节点（追捕者之间可以重叠）。
    用于原仓库没有提供有出口初始条件的那些地图（Downtown、TimesSquare 等）。
    """
    n, edges = read_adjacency(_adj_files(name, upstream_dir)[index])
    rng = random.Random(seed)
    for _ in range(200):
        exits = rng.sample(range(n), n_exits)
        graph = GraphMap(n, edges, exits, name=f"epg_{name}")
        far = [v for v in range(n) if all(graph.distance(v, x) >= min_exit_distance for x in exits)]
        if far:
            evader = rng.choice(far)
            free = [v for v in range(n) if v != evader and v not in set(exits)]
            pursuers = tuple(rng.choice(free) for _ in range(n_pursuers))
            return EPGCase(f"{name}/sampled", seed, graph, pursuers, evader)
    raise ScenarioError(f"在 {name} 上抽了 200 次出口，都找不到离所有出口至少 {min_exit_distance} 步的节点；"
                        "请调小 min_exit_distance")


def sample_cases(graph: GraphMap, n: int, *, seed: int = 0, set_name: Optional[str] = None,
                 n_pursuers: int = N_PURSUERS, min_exit_distance: int = TRAIN_MIN_EXIT_DISTANCE,
                 max_exit_distance: int = TRAIN_HORIZON, horizon: int = TRAIN_HORIZON,
                 guarded: bool = True) -> List[EPGCase]:
    """在任意一张地图上随机抽 n 组初始条件，出口就用地图自己的出口。

    条件照论文附录 D.2 对测试集的描述（它沿用 Grasper 的生成方式）：逃逸者离最近的出口
    min_exit_distance 到 max_exit_distance 步；guarded=True 时还要求逃逸者在 horizon 步内到得了的每个出口，
    都至少有一名追捕者离它不比逃逸者远（开局没有守不住的出口）。追捕者不在出口上，也不和逃逸者同节点，
    追捕者之间可以重叠。这是本项目的抽法，不是论文的初始条件，得到的数字不能和论文直接比较。
    """
    exits = graph.exits
    to_exit = [graph.distances_from(x) for x in exits]
    nearest = [min(d[v] for d in to_exit) for v in graph.nodes]
    starts = [v for v in graph.nodes if not graph.is_exit(v) and min_exit_distance <= nearest[v] <= max_exit_distance]
    if not starts:
        raise ScenarioError(f"{graph.name} 上没有离最近出口 {min_exit_distance} 到 {max_exit_distance} 步的节点")
    rng = random.Random(seed)
    cases: List[EPGCase] = []
    for _ in range(1000 * n):
        if len(cases) == n:
            break
        evader = rng.choice(starts)
        free = [v for v in graph.nodes if v != evader and not graph.is_exit(v)]
        pursuers = tuple(rng.choice(free) for _ in range(n_pursuers))
        if guarded:
            reach = [(k, d[evader]) for k, d in enumerate(to_exit) if d[evader] <= horizon]
            if any(min(to_exit[k][p] for p in pursuers) > tau for k, tau in reach):
                continue
        cases.append(EPGCase(set_name or graph.name, len(cases), graph, pursuers, evader))
    if len(cases) < n:
        raise ScenarioError(f"在 {graph.name} 上试了 {1000 * n} 次只抽到 {len(cases)} 组满足条件的初始条件")
    return cases


def make_env(case: EPGCase, *, max_steps: int = TRAIN_HORIZON, seed: Optional[int] = None) -> PursuitEnv:
    """按一组初始条件建好环境：追捕者在前（标识 0 起），逃逸者在后，抓捕半径全为 0。算法需要自己绑定。"""
    if case.evader_starts_captured:
        raise ScenarioError(
            f"{case.set_name} 第 {case.index} 组初始条件里，逃逸者和追捕者同一节点开局。"
            "原实现开局不判抓捕，本环境会在第 0 步直接判被捕，所以不能照搬这组条件")
    env = PursuitEnv(case.graph, RuleConfig(max_steps=max_steps), seed=seed)
    for start in case.pursuers:
        env.add_agent(Role.PURSUER, start=start, capture_radius=0)
    env.add_agent(Role.EVADER, start=case.evader)
    return env
