"""找漏洞：让最强逃逸者对着当前的网络（加部署时的证书规则）走，找出网络在必守局面上走错的那一步，打上标签再训练。

一个任务：一张训练图、一组出口、k 名追捕者、若干开局。每个开局：
  1. 部署规则在开局就有证书的跳过（网络不出招）；用精确求解器判定开局是不是必守，不是的跳过（确定性策略本来就守不住）
  2. 对网络求最强逃逸者（policy.policy_tree）。逃不掉就记一次“守住”
  3. 逃得掉时沿逃脱路线往下找：第一个“网络走完这一步后，逃逸者能走到不再必守的局面（或者直接逃掉）”的局面就是走错的那一步。
     它本身是必守的，求解器给出它的正确走法
  4. 走错的局面、逃脱路线上之前的局面一定取作标签，再从求解器的记忆表里补一些别的局面
返回的统计里，held_escaped / held_openings 就是网络在这些训练开局上的失误率。

第四版加了两件事（任务里打开）。mine_unknown：开局判不完的也对网络求最强逃逸者，逃得掉时沿路线往下，从第一个判得出必守的局面起
照第 3 步找走错的那一步（越往后剩的步数越少，越判得出）。fallback_focus：主求解器判不完的局面再用只放开更少人的求解器判一次，
它判出必守就算必守（对完整的队伍也成立），判出的不必守不用。
"""

from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Optional

import numpy as np

__all__ = ["mine_task"]

_NET: Dict[str, Any] = {}


def _net(path: str):
    import os

    import torch

    from .policy import load_model

    key = (path, os.path.getmtime(path))
    if _NET.get("key") != key:
        torch.set_num_threads(1)
        _NET.clear()
        _NET["key"] = key
        _NET["net"] = load_model(path, "cpu")
    return _NET["net"]


def mine_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """task 的键：bank、map_id、k、m、seed、openings、model（权重文件）、mode（网络的出招方式，greedy 或 check，默认 check）、
    width、out、keep、seconds（每次搜索的时间上限）、max_states、budget（整个任务的时间上限）、max_rows，
    focus（可选：人多时只放开离逃逸者最近的这么多人求解，见 epg.ceiling.Solver；这时判出的必守、找到的走错局面仍然可靠，
    “不必守”只对缩小后的队伍成立，开局也不按 max_rows 跳过）、seal_enum_limit、margin_floor（见 epg.ceiling.Solver）、
    mine_unknown、path_seconds（开局判不完时，路线上每个局面判定的时间上限，默认同 seconds）、fallback_focus、fallback_keep（见模块说明）、
    tree_max_states（求最强逃逸者时展开局面数的上限，默认同 max_states）。"""
    import warnings

    from epg.exploit import Game, SearchLimit
    from pursuit_env import ScenarioError

    from .features import GraphInfo
    from .labels import HORIZON, LabelSolver, Recorder, SOURCES, harvest, sample_openings
    from .labels import _bank as bank_of
    from .maps import choose_exits
    from .policy import Certifier, NetPolicy, escape_path, policy_tree

    warnings.simplefilter("ignore")
    t_start = time.time()
    rng = random.Random(task["seed"])
    bank = bank_of(task["bank"])
    mid, k = int(task["map_id"]), int(task["k"])
    D, nbrs = bank.dist(mid), bank.neighbors(mid)
    exits = choose_exits(D, nbrs, int(task["m"]), rng, weights=task.get("exit_weights"))
    graph = bank.graph(mid, exits)
    game = Game(graph, HORIZON)
    opts = {"seal_enum_limit": task.get("seal_enum_limit"), "margin_floor": task.get("margin_floor")}
    solver = LabelSolver(graph, k, HORIZON, plan_budget=0, focus=task.get("focus"), **opts)
    fb = task.get("fallback_focus")
    solver2 = (LabelSolver(graph, k, HORIZON, plan_budget=0, focus=int(fb), **opts)
               if fb is not None and int(fb) < (solver.focus or k) else None)
    policy = NetPolicy(_net(task["model"]), "cpu", mode=task.get("mode", "check"), width=int(task.get("width", 4)))
    policy.prepare(info=GraphInfo(D, nbrs), exits=exits)
    cert = Certifier(graph, k, HORIZON)
    stop_at = t_start + float(task.get("budget", 1e9))
    max_rows = int(task.get("max_rows", 20_000))
    stats = {"openings": 0, "certified": 0, "not_held": 0, "unknown": 0, "held_openings": 0, "held_escaped": 0,
             "mistakes": 0, "tree_limit": 0, "unknown_escaped": 0, "unknown_mistakes": 0}
    must: List = []

    def holds(e, P, t, seconds: Optional[float] = None) -> Optional[bool]:
        sec = float(task["seconds"]) if seconds is None else float(seconds)
        try:
            return solver.pursuers_hold(e, P, t=t, max_states=int(task.get("max_states", 300_000)),
                                        deadline=min(time.time() + sec, stop_at))
        except (SearchLimit, ScenarioError):        # ScenarioError：搜到的局面联合动作超过上限（20 万种）
            pass
        if solver2 is not None and time.time() < stop_at:      # 兜底：放开更少的人判出必守，对完整的队伍也成立
            try:
                if solver2.pursuers_hold(e, P, t=t, max_states=int(task.get("max_states", 300_000)),
                                         deadline=min(time.time() + sec, stop_at)):
                    return True
            except (SearchLimit, ScenarioError):
                pass
        return None

    min_d = rng.choice((3, 4, 5, 6, 7))
    openings = sample_openings(D, exits, k, int(task["openings"]), rng, min_d=min_d)
    for e0, P0 in openings:
        if time.time() > stop_at:
            break
        if solver.focus is None and int(np.prod([1 + len(nbrs[p]) for p in P0])) > max_rows:
            continue
        stats["openings"] += 1
        if cert.plan(e0, P0, 0) is not None:
            stats["certified"] += 1
            continue
        h = holds(e0, P0, 0)
        if h is None:
            stats["unknown"] += 1
            if not task.get("mine_unknown"):
                continue
        elif not h:
            stats["not_held"] += 1
            continue
        else:
            stats["held_openings"] += 1
        try:
            deadline = min(time.time() + float(task["seconds"]), stop_at)
            tree = policy_tree(game, policy.decide, e0, P0, certify=lambda s, t: cert(s, t, deadline),
                               max_states=int(task.get("tree_max_states", task.get("max_states", 300_000))), deadline=deadline)
        except SearchLimit:
            stats["tree_limit"] += 1
            continue
        if not tree["value"]:
            continue
        stats["held_escaped" if h else "unknown_escaped"] += 1
        known = bool(h)                         # 已经知道这个局面必守：从这里起找走错的那一步
        path_sec = task.get("path_seconds") if not h else None
        for e, P, t, P2, e2 in escape_path(game, tree):
            if not known:                       # 开局判不完：找路线上第一个判得出必守的局面
                hk = holds(e, P, t, path_sec) if t > 0 else None
                if hk is None:
                    continue
                if not hk:
                    break                       # 已经走进不必守的局面，错在前面判不完的地方
                known = True
            must.append((e, tuple(sorted(P)), t))
            bad = e2 in game.exits
            if not bad:
                h2 = holds(e2, P2, t + 1, path_sec)
                if h2 is None:
                    break
                bad = not h2
            if bad:
                stats["mistakes" if h else "unknown_mistakes"] += 1
                break
    labs = harvest(solver, nbrs, rng, int(task["keep"]), must=must, split_lost=bool(task.get("split_lost")))
    if solver2 is not None:
        labs += harvest(solver2, nbrs, rng, int(task.get("fallback_keep", int(task["keep"]) // 3)), must=must, held_only=True)
    rec = Recorder()
    scen = rec.scenario(mid, exits)
    for lab in labs:
        rec.add(scen, lab, SOURCES["mine"])
    if len(rec):
        rec.save(task["out"])
    return {"out": task["out"] if len(rec) else None, "states": len(rec), **stats, "k": k, "map_id": mid,
            "focus": solver.focus, "seconds": round(time.time() - t_start, 2)}
