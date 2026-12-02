"""局面的标签：用 epg.ceiling 的精确求解器判定局面是不是必守，必守的局面给出一步一定守得住的全队走法。

做法：对一个开局跑一次“追捕方先走”的与或搜索（epg.ceiling.Solver.pursuers_hold）。搜索结束后，记忆表里每个局面的结论
都是精确的（搜索超时也一样：没搜完的局面不进记忆表）。一次搜索会证明成千上万个局面，全部可以拿来当标签：

  HELD      必守，且不是必封。标签是搜索在这里选中的那一行：按搜索的顺序（要往下搜的格子少的先试，同样少时出口余量大的先试）
            第一个“逃逸者怎么走都还是必守”的联合动作。它只由局面决定，与搜索的先后无关，所以是一个确定的、一定守得住的策略，
            一直照它走就一定守住（epg.ceiling 的定理）。走完后位置相同、一步结局也相同的几种联合动作（追捕者互换去向）都算对
  NOT_HELD  不必守（要靠随机或必逃，没有再分）
  MIXED     不必守，也不必逃：要靠随机（第二版起再做一次“逃逸者先走”的搜索来分）
  LOST      必逃
  SEALED    必封：每个够得着的出口各分一名不晚于逃逸者到的追捕者。部署时有必封就照必封走，网络用不上，只少量留给价值头
  FOCUS_NOT_HELD  第三版起：人多时只放开最近几人求解（epg.ceiling.Solver 的 focus），缩小后的队伍守不住。完整的队伍
            未必守不住，价值头仍当作不必守学（偏保守）；必守的结论和选中的走法对完整的队伍照样成立

另外记下搜索试过的格子：选中的那一行，逃逸者每个去向走完后都是必守（0）；被否掉的行，导致否掉的那个去向走完后不必守（1）。
这些“走完一步后的局面”给价值头学，网络出招时可以用它检查候选动作。

判定局面不靠任何启发式：被抓、到出口、撑到时限、到不了出口，以及必封、必逃的剪枝，都是 epg.ceiling 里有证明的规则。
"""

from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["HELD", "NOT_HELD", "SEALED", "MIXED", "LOST", "FOCUS_NOT_HELD", "CLASS_NAMES", "LabelSolver", "options", "equivalent_moves", "harvest",
           "sample_openings", "run_task", "Recorder", "SOURCES"]

HELD, NOT_HELD, SEALED, MIXED, LOST, FOCUS_NOT_HELD = 0, 1, 2, 3, 4, 5
CLASS_NAMES = {HELD: "held", NOT_HELD: "not_held", SEALED: "sealed", MIXED: "mixed", LOST: "lost",
               FOCUS_NOT_HELD: "focus_not_held"}
HORIZON = 10
Key = Tuple[int, Tuple[int, ...], int]


def options(nbrs: Sequence[Tuple[int, ...]], P: Sequence[int]) -> List[Tuple[int, ...]]:
    """各追捕者的候选去向：停留在前，邻居按编号升序（与环境的动作编号相同）。"""
    return [(int(p),) + tuple(int(u) for u in nbrs[p]) for p in P]


_CLASS: List[Any] = []


def _solver_class():
    if _CLASS:
        return _CLASS[0]
    from epg.ceiling import Solver

    class _LabelSolver(Solver):
        """epg.ceiling.Solver，另外记下必守局面上选中的行和搜索试过的格子。判定结果与 Solver 完全相同。"""

        def __init__(self, *args, cells_per_state: int = 4, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.choice: Dict[Key, Tuple[Tuple[int, ...], bytes]] = {}      # 必守局面 -> (选中行走完后的位置, 这一行的一步结局)
            self.cells: Dict[Key, List[Tuple[Tuple[int, ...], int, int]]] = {}  # 局面 -> [(走完后的位置, 逃逸者去向, 0/1)]
            self.cells_per_state = cells_per_state

        def _note(self, key: Key, child: Tuple[int, ...], e2: int, y: int) -> None:
            lst = self.cells.setdefault(key, [])
            if len(lst) < self.cells_per_state:
                lst.append((child, int(e2), y))

        def _pursuer(self, e: int, P: Tuple[int, ...], t: int) -> bool:        # 与 Solver._pursuer 相同，只多了记录
            key = (e, P, t)
            memo = self.memo["pursuer"]
            if key in memo:
                return memo[key]
            self._tick()
            if self._certified(e, P, t):
                memo[key] = True
                return True
            nxt, cols, codes, margin, joint = self.table(e, P, t, with_moves=True)
            result = False
            open_rows = np.flatnonzero(~(codes == 1).any(axis=1))
            if len(open_rows):
                mask = codes[open_rows] == 2
                unknown = mask.sum(axis=1)
                keyed = np.where(mask, margin[open_rows], np.inf)
                order = np.lexsort((-keyed.min(axis=1), unknown))
                cells = np.argsort(keyed, axis=1, kind="stable")[order].tolist()
                nxt_list, t1 = nxt.tolist(), t + 1
                for i, n_unknown, row in zip(open_rows[order].tolist(), unknown[order].tolist(), cells):
                    child = tuple(nxt_list[i])
                    todo = [cols[j] for j in row[:n_unknown]]
                    known_bad = next((e2 for e2 in todo if memo.get((e2, child, t1)) is False), None)
                    if known_bad is not None:
                        self._note(key, child, known_bad, 1)
                        continue
                    failed = None
                    for e2 in todo:
                        if not self._pursuer(e2, child, t1):
                            failed = e2
                            break
                    if failed is not None:
                        self._note(key, child, failed, 1)
                        continue
                    result = True
                    self.choice[key] = (child, codes[i].tobytes(), tuple(int(v) for v in joint[i]))
                    for e2 in todo:
                        self._note(key, child, e2, 0)
                    break
            memo[key] = result
            return result

    _CLASS.append(_LabelSolver)
    return _LabelSolver


def LabelSolver(*args, **kwargs):
    """epg.ceiling.Solver 的子类实例（判定与 Solver 相同，另外记下选中的行和试过的格子）。"""
    return _solver_class()(*args, **kwargs)


def _assignments_to(child: Sequence[int], opts: Sequence[Tuple[int, ...]], limit: int = 5000) -> List[Tuple[int, ...]]:
    """把 child 里的位置（可以重复）分给各追捕者、每人落在自己的候选里的全部分法（各追捕者走完后的位置，P 的顺序）。
    逐个追捕者回溯，比枚举 child 的全部排列（10 人时 360 万种）快得多；超过 limit 种时只留前 limit 种（都是对的）。"""
    from collections import Counter

    need = Counter(int(v) for v in child)
    out: List[Tuple[int, ...]] = []
    cur: List[int] = []

    def rec(i: int) -> None:
        if len(out) >= limit:
            return
        if i == len(opts):
            out.append(tuple(cur))
            return
        for v in opts[i]:
            if need[v] > 0:
                need[v] -= 1
                cur.append(v)
                rec(i + 1)
                cur.pop()
                need[v] += 1

    rec(0)
    return out


def equivalent_moves(solver, nbrs, e: int, P: Tuple[int, ...], t: int, child: Tuple[int, ...],
                     codes: bytes, row: Optional[Sequence[int]] = None) -> List[Tuple[int, ...]]:
    """走完后位置（排好序）是 child、一步结局与选中行相同的全部联合动作，每个写成各追捕者候选的下标（P 的顺序）。
    row 是选中行的实际走法（各追捕者走完后的位置，P 的顺序），一定在结果里（_assignments_to 截断时也是）。"""
    from .labels_codes import cell_codes

    opts = options(nbrs, P)
    k = len(P)
    found = set(_assignments_to(child, opts))
    if row is not None:
        found.add(tuple(int(v) for v in row))
    rows = sorted(found)
    if not rows:
        return []
    joint = np.array(rows, dtype=np.int64).reshape(len(rows), k)
    got, _ = cell_codes(solver, e, P, joint, t)
    want = np.frombuffer(codes, dtype=np.int8)
    return [tuple(opts[i].index(int(v)) for i, v in enumerate(r)) for r, c in zip(rows, got) if np.array_equal(c, want)]


def harvest(solver, nbrs, rng: random.Random, limit: int, *, must: Sequence[Key] = (), sealed_share: float = 0.05,
            not_held_share: float = 0.3, split_lost: bool = False, split_seconds: float = 2.0,
            held_only: bool = False) -> List[Dict[str, Any]]:
    """从求解器的记忆表里取最多 limit 个局面当标签，按已走步数分层抽（深的局面多，不分层会被它们占满）。

    must 里的局面（例如 Voronoi 或网络实际走到的局面）只要在记忆表里就一定取。
    split_lost 为真时，不必守的局面再做一次“逃逸者先走”的搜索（每个最多 split_seconds 秒、2 万个局面），
    分成要靠随机（MIXED）和必逃（LOST）；超时的仍记 NOT_HELD。
    held_only 为真时只取必守、选中了走法的局面（第四版里放开人更少的兜底求解器用：它判出的不必守连缩小的博弈都算不上，
    会和主求解器的结论打架）。
    """
    from epg.exploit import SearchLimit
    from pursuit_env import ScenarioError

    focused = getattr(solver, "focus", None) is not None          # 只放开最近几人求的：“不必守”只对缩小后的队伍成立
    memo = solver.memo["pursuer"]
    held, nothl, sealed = [], [], []
    for key, v in memo.items():
        if v and key in solver.choice:
            held.append(key)
        elif v:
            sealed.append(key)
        else:
            nothl.append(key)
    picks: List[Key] = [k for k in dict.fromkeys(must) if k in memo and (not held_only or (memo[k] and k in solver.choice))]
    chosen = set(picks)

    def stratified(keys: List[Key], n: int) -> List[Key]:
        by_t: Dict[int, List[Key]] = {}
        for k in keys:
            if k not in chosen:
                by_t.setdefault(k[2], []).append(k)
        out: List[Key] = []
        buckets = [rng.sample(v, len(v)) for _, v in sorted(by_t.items())]
        while len(out) < n and any(buckets):
            for b in buckets:
                if b and len(out) < n:
                    out.append(b.pop())
        return out

    n_not = 0 if held_only else int(limit * not_held_share)
    n_seal = 0 if held_only else int(limit * sealed_share)
    picks += stratified(held, max(0, limit - n_not - n_seal - len(picks)))
    picks += stratified(nothl, n_not)
    picks += stratified(sealed, n_seal)
    out = []
    for key in picks:
        e, P, t = key
        if memo[key] and key in solver.choice:
            child, codes, row = solver.choice[key]
            moves = equivalent_moves(solver, nbrs, e, P, t, child, codes, row)
            if not moves:
                raise RuntimeError(f"局面 {key} 选中的行找不到对应的联合动作")
            out.append({"e": e, "P": P, "t": t, "cls": HELD, "moves": moves, "cells": solver.cells.get(key, [])})
        elif memo[key]:
            out.append({"e": e, "P": P, "t": t, "cls": SEALED, "moves": [], "cells": []})
        else:
            cls = FOCUS_NOT_HELD if focused else NOT_HELD
            if split_lost and not focused:
                try:
                    lost = solver.evader_escapes(e, P, t=t, max_states=20_000, deadline=time.time() + split_seconds)
                    cls = LOST if lost else MIXED
                except (SearchLimit, ScenarioError):
                    pass
            out.append({"e": e, "P": P, "t": t, "cls": cls, "moves": [], "cells": solver.cells.get(key, [])})
    return out


def sample_openings(D: np.ndarray, exits: Sequence[int], k: int, n: int, rng: random.Random, *, min_d: int,
                    guarded: bool = True, horizon: int = HORIZON) -> List[Tuple[int, Tuple[int, ...]]]:
    """与 epg.data.sample_cases 相同的抽法（论文附录 D.2）：逃逸者离最近出口 min_d 到 horizon 步；guarded 时
    它 horizon 步内够得着的每个出口都有追捕者不比它远。追捕者不在出口上、不和逃逸者同节点，彼此可以重叠。"""
    N = D.shape[0]
    ex = np.asarray(sorted(exits))
    is_exit = np.zeros(N, bool)
    is_exit[ex] = True
    nearest = D[ex].min(axis=0)
    starts = [v for v in range(N) if not is_exit[v] and min_d <= nearest[v] <= horizon]
    out: List[Tuple[int, Tuple[int, ...]]] = []
    if not starts:
        return out
    free_all = [v for v in range(N) if not is_exit[v]]
    for _ in range(200 * n):
        if len(out) == n:
            break
        e = rng.choice(starts)
        P = tuple(sorted(rng.choice([v for v in free_all if v != e]) for _ in range(k)))
        if guarded:
            reach = ex[D[e, ex] <= horizon]
            if len(reach) and (D[np.asarray(P)][:, reach].min(axis=0) > D[e, reach]).any():
                continue
        out.append((e, P))
    return out


class Recorder:
    """把一批带标签的局面攒起来，存成一个分片（npz）。局面里的追捕者按编号排好序（追捕者可以互换）。"""

    def __init__(self) -> None:
        self.scen_map: List[int] = []
        self.scen_exits: List[List[int]] = []
        self.rows: List[Tuple[int, int, int, Tuple[int, ...], int, int]] = []
        self.moves: List[List[Tuple[int, ...]]] = []
        self.cells: List[List[Tuple[Tuple[int, ...], int, int]]] = []

    def scenario(self, map_id: int, exits: Sequence[int]) -> int:
        self.scen_map.append(int(map_id))
        self.scen_exits.append(sorted(int(x) for x in exits))
        return len(self.scen_map) - 1

    def add(self, scen: int, lab: Dict[str, Any], source: int) -> None:
        self.rows.append((scen, int(lab["e"]), int(lab["t"]), tuple(int(p) for p in lab["P"]), int(lab["cls"]), source))
        self.moves.append([tuple(int(c) for c in m) for m in lab["moves"]])
        self.cells.append([(tuple(int(v) for v in c), int(e2), int(y)) for c, e2, y in lab["cells"]])

    def __len__(self) -> int:
        return len(self.rows)

    def save(self, path) -> None:
        from pathlib import Path

        n = len(self.rows)
        P = np.full((n, 10), -1, dtype=np.int32)
        for i, r in enumerate(self.rows):
            P[i, :len(r[3])] = r[3]
        mv_off = np.cumsum([0] + [len(m) for m in self.moves]).astype(np.int64)
        mv = np.full((int(mv_off[-1]), 10), -1, dtype=np.int8)
        j = 0
        for ms in self.moves:
            for m in ms:
                mv[j, :len(m)] = m
                j += 1
        c_off = np.cumsum([0] + [len(c) for c in self.cells]).astype(np.int64)
        c_pos = np.full((int(c_off[-1]), 10), -1, dtype=np.int32)
        c_e, c_y = np.zeros(int(c_off[-1]), np.int32), np.zeros(int(c_off[-1]), np.int8)
        j = 0
        for cs in self.cells:
            for child, e2, y in cs:
                c_pos[j, :len(child)] = child
                c_e[j], c_y[j] = e2, y
                j += 1
        ex_off = np.cumsum([0] + [len(x) for x in self.scen_exits]).astype(np.int64)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, scen_map=np.array(self.scen_map, dtype=np.int32), scen_ex_off=ex_off,
            scen_exits=np.array([x for xs in self.scen_exits for x in xs], dtype=np.int32),
            scen=np.array([r[0] for r in self.rows], dtype=np.int32), e=np.array([r[1] for r in self.rows], dtype=np.int32),
            t=np.array([r[2] for r in self.rows], dtype=np.int8), P=P,
            cls=np.array([r[4] for r in self.rows], dtype=np.int8), source=np.array([r[5] for r in self.rows], dtype=np.int8),
            mv_off=mv_off, mv=mv, c_off=c_off, c_pos=c_pos, c_e=c_e, c_y=c_y)


# --------------------------------------------------------------------------- 打标签的任务
SOURCES = {"proof": 0, "voronoi": 1, "random": 2, "mine": 3}
_BANK: Dict[str, Any] = {}


def _bank(path):
    from .maps import MapBank

    if path not in _BANK:
        _BANK.clear()
        _BANK[path] = MapBank(path)
    return _BANK[path]


def _sample(dist, rng: random.Random):
    r, acc = rng.random(), 0.0
    for move, pr in dist:
        acc += pr
        if r <= acc:
            return move
    return dist[-1][0]


def run_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """一个打标签的任务：一张图、一组出口、k 名追捕者、若干开局。对每个开局跑一次搜索，最后从记忆表里取标签，存成一个分片。

    task 的键：bank、map_id、k、m、seed、openings、keep（这个任务最多留几个局面）、mode、out、
    seconds（每次搜索的时间上限）、max_states（每次搜索的局面数上限）、budget（整个任务的时间上限，秒）、
    max_rows（联合动作数的上限，超过就跳过这个开局：人多、度数高时一个局面的结局表太大）、
    focus（可选：只放开离逃逸者最近的这么多人求解，见 epg.ceiling.Solver；这时不按 max_rows 跳过开局）、
    seal_enum_limit、margin_floor（可选，见 epg.ceiling.Solver）、fallback_focus（可选，第四版：主求解器判不完的局面再用只放开这么多人的求解器
    判一次，只取它判出的必守局面，最多 fallback_keep 个，默认 keep 的三分之一）。

    mode：proof   只搜开局
          voronoi 从开局起让追捕方照 Voronoi 走、逃逸者随机走，每个走到的局面都搜一次，并且一定取作标签（Voronoi 走错的
                  局面正在这里面）
          random  随机局面（已走步数也随机），搜一次
    """
    import warnings

    from epg.exploit import CONTINUE, Game, SearchLimit
    from pursuit_env import ScenarioError

    from .maps import choose_exits

    warnings.simplefilter("ignore")
    t_start = time.time()
    rng = random.Random(task["seed"])
    bank = _bank(task["bank"])
    mid, k = int(task["map_id"]), int(task["k"])
    D, nbrs = bank.dist(mid), bank.neighbors(mid)
    exits = choose_exits(D, nbrs, int(task["m"]), rng, weights=task.get("exit_weights"))
    graph = bank.graph(mid, exits)
    game = Game(graph, HORIZON)
    focus = task.get("focus")
    opts = {"seal_enum_limit": task.get("seal_enum_limit"), "margin_floor": task.get("margin_floor")}
    solver = LabelSolver(graph, k, HORIZON, plan_budget=0, focus=focus, **opts)   # 搜索里只用必封剪枝：实测比带封堵方案搜索快
    fb = task.get("fallback_focus")
    solver2 = (LabelSolver(graph, k, HORIZON, plan_budget=0, focus=int(fb), **opts)
               if fb is not None and int(fb) < (solver.focus or k) else None)
    mode = task["mode"]
    stop_at = t_start + float(task.get("budget", 1e9))
    max_rows = int(task.get("max_rows", 20_000))
    stats = {"searches": 0, "limit": 0, "skipped": 0, "openings": 0, "fallback_searches": 0, "fallback_held": 0}

    def rows(P) -> int:
        if solver.focus is not None:                        # 只有最近的几人自由选，结局表的行数有上限
            return 0
        return int(np.prod([1 + len(nbrs[p]) for p in P]))

    def search(e, P, t) -> Optional[bool]:
        if time.time() > stop_at:
            return None
        stats["searches"] += 1
        try:
            return solver.pursuers_hold(e, P, t=t, max_states=int(task.get("max_states", 300_000)),
                                        deadline=min(time.time() + float(task["seconds"]), stop_at))
        except (SearchLimit, ScenarioError):        # ScenarioError：搜到的局面联合动作超过上限（20 万种）
            stats["limit"] += 1
        if solver2 is not None and time.time() < stop_at:      # 兜底：放开更少的人再判一次，只信它判出的必守
            stats["fallback_searches"] += 1
            try:
                if solver2.pursuers_hold(e, P, t=t, max_states=int(task.get("max_states", 300_000)),
                                         deadline=min(time.time() + float(task["seconds"]), stop_at)):
                    stats["fallback_held"] += 1
            except (SearchLimit, ScenarioError):
                pass
        return None

    must: List[Key] = []
    if mode == "random":
        N = int(bank.n[mid])
        ex = set(exits)
        free = [v for v in range(N) if v not in ex]
        for _ in range(int(task["openings"])):
            e = rng.choice(free)
            P = tuple(sorted(rng.choice([v for v in range(N) if v != e]) for _ in range(k)))
            t = rng.randrange(HORIZON - 1)
            if game.to_exit[e] > HORIZON - t or rows(P) > max_rows:
                continue
            search(e, P, t)
    else:
        min_d = rng.choice((2, 3, 4, 5, 6, 7))
        openings = sample_openings(D, exits, k, int(task["openings"]), rng, min_d=min_d, guarded=rng.random() < 0.9)
        stats["openings"] = len(openings)
        voronoi = None
        if mode == "voronoi":
            from epg.exploit import CpuPolicy

            voronoi = CpuPolicy("voronoi_seal")
        for e, P in openings:
            if rows(P) > max_rows:
                stats["skipped"] += 1
                continue
            if mode == "proof":
                search(e, P, 0)
                continue
            t = 0
            while t < HORIZON and time.time() < stop_at:
                res = search(e, P, t)
                if res is not None:
                    must.append((e, tuple(sorted(P)), t))
                if res is not True or solver.core.seal_plan(e, tuple(sorted(P)), HORIZON - t) is not None:
                    break                          # 不必守了，或者有必封（部署时照必封走）
                P2 = _sample(voronoi.joint(game.view(e, P, t)), rng)
                cand = [v for v in game.moves[e] if game.step(e, P, v, P2, t) == CONTINUE]
                if not cand:
                    break
                e, P, t = rng.choice(cand), tuple(P2), t + 1
    labs = harvest(solver, nbrs, rng, int(task["keep"]), must=must, split_lost=bool(task.get("split_lost")))
    if solver2 is not None:
        labs += harvest(solver2, nbrs, rng, int(task.get("fallback_keep", int(task["keep"]) // 3)), held_only=True)
    rec = Recorder()
    scen = rec.scenario(mid, exits)
    for lab in labs:
        rec.add(scen, lab, SOURCES[mode])
    if len(rec):
        rec.save(task["out"])
    counts = {name: sum(lab["cls"] == c for lab in labs) for c, name in CLASS_NAMES.items()}
    return {"out": task["out"] if len(rec) else None, "states": len(rec), **counts, **stats, "k": k, "map_id": mid,
            "mode": mode, "focus": solver.focus, "memo": len(solver.memo["pursuer"]),
            "fallback_memo": len(solver2.memo["pursuer"]) if solver2 is not None else 0, "seconds": round(time.time() - t_start, 2)}


def focus_check_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """核对缩小的博弈：一张图上抽一个开局没有证书的局面，完整求解器和只放开最近 focus 人的求解器各判一次必守。

    task 的键：bank、map_id、k、m、seed、focus、max_rows（开局联合动作数的上限，超过就换一个开局）、
    exact_seconds、focus_seconds（两次判定各自的时间上限）、max_states。缩小后必守而完整的不必守，说明代码有错（违反了定理）。
    """
    import warnings

    from epg.ceiling import Solver
    from epg.exploit import SearchLimit
    from pursuit_env import ScenarioError

    from .maps import choose_exits
    from .policy import Certifier

    warnings.simplefilter("ignore")
    rng = random.Random(task["seed"])
    bank = _bank(task["bank"])
    mid, k = int(task["map_id"]), int(task["k"])
    D, nbrs = bank.dist(mid), bank.neighbors(mid)
    exits = choose_exits(D, nbrs, int(task["m"]), rng, weights=task.get("exit_weights"))
    graph = bank.graph(mid, exits)
    cert = Certifier(graph, k, HORIZON)
    row: Dict[str, Any] = {"map_id": mid, "k": k, "m": int(task["m"]), "focus": int(task["focus"])}
    for e, P in sample_openings(D, exits, k, 30, rng, min_d=rng.choice((3, 4, 5, 6, 7))):
        n_rows = int(np.prod([1 + len(nbrs[p]) for p in P]))
        if n_rows > int(task["max_rows"]) or cert.plan(e, P, 0) is not None:
            continue
        row.update(e=int(e), P=[int(p) for p in P], rows=n_rows)
        for name, focus, seconds in (("exact", None, task["exact_seconds"]), ("focus", int(task["focus"]), task["focus_seconds"])):
            solver = Solver(graph, k, HORIZON, plan_budget=0, focus=focus)
            t0 = time.time()
            try:
                row[name] = bool(solver.pursuers_hold(e, P, max_states=int(task.get("max_states", 3_000_000)),
                                                      deadline=time.time() + float(seconds)))
            except (SearchLimit, ScenarioError):
                row[name] = None
            row[name + "_seconds"] = round(time.time() - t0, 2)
            row[name + "_states"] = solver.expanded
        break
    return row
