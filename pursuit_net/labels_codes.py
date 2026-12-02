"""一步结局表（不合并相同的行），以及“全部安全的联合动作”的掩码（核对标签、做分析用，比 labels.harvest 贵得多）。"""

from __future__ import annotations

import itertools
import time
from typing import List, Sequence, Tuple

import numpy as np

__all__ = ["joint_table", "cell_codes", "full_safe_mask"]


def joint_table(opts: Sequence[Tuple[int, ...]]) -> np.ndarray:
    """(行数, k)：全部联合动作走完后各追捕者所在节点，行的顺序与 itertools.product(*opts) 相同。"""
    count = int(np.prod([len(o) for o in opts]))
    return np.array(list(itertools.product(*opts)), dtype=np.int64).reshape(count, len(opts))


def cell_codes(solver, e: int, P: Sequence[int], joint: np.ndarray, t: int) -> Tuple[np.ndarray, List[int]]:
    """每个联合动作（行）对逃逸者每个去向（列）的一步结局：0 追捕方赢，1 逃逸者赢，2 未分胜负。

    判法就是 epg.ceiling.Solver.outcomes（抓到、对穿、到出口、撑到时限或到不了出口、必逃、走完后必封），只是不合并相同的行。
    """
    codes, _, cols = solver.outcomes(int(e), tuple(int(p) for p in P), joint, t)
    return codes, cols


def full_safe_mask(solver, opts, e: int, P: Sequence[int], t: int, *, deadline: float, max_states: int = 1_000_000):
    """必守局面上全部安全的联合动作（积空间上的布尔数组）。走完后不论逃逸者怎么走，结局是追捕方赢或必守，才算安全。"""
    from epg.exploit import SearchLimit

    joint = joint_table(opts)
    codes, cols = cell_codes(solver, e, P, joint, t)
    mask = ~(codes == 1).any(axis=1)
    child = {}
    for i in np.flatnonzero(mask).tolist():
        for j in np.flatnonzero(codes[i] == 2).tolist():
            key = (cols[j], tuple(sorted(int(v) for v in joint[i])))
            if key not in child:
                if time.time() > deadline:
                    raise SearchLimit("超过时间上限")
                child[key] = solver.pursuers_hold(key[0], key[1], t=t + 1, max_states=max_states, deadline=deadline)
            if not child[key]:
                mask[i] = False
                break
    return mask.reshape([len(o) for o in opts])
