"""部署时改进随机出招用到的 Voronoi 一步矩阵博弈（NetPolicy 的 lpv、lpa 两种出招方式）。

FastVoronoiCore 与 pursuit_env.algorithms.voronoi_core.VoronoiGameCore 的结果逐位相同，只改了一处算法：
格子打分要“最好的一对一分配里最紧的出口余量”，原实现枚举追捕者到出口的全部分配（10 人、10 个够得着的出口有 360 万种，
每一行都要枚举一遍，所以 Voronoi 放开 3 人在 9、10 人时有的局面一步要 1 分钟以上）。分配太多时改用 Hall 定理逐级判
（epg.ceiling._hall_levels）：余量不小于 θ 的分配存在，当且仅当只用余量不小于 θ 的边时每组出口都分得到足够多的追捕者。
余量截到 [−T, 0] 后两者相同（Voronoi 也是这样截的）。
"""

from __future__ import annotations

import math

import numpy as np

from pursuit_env.algorithms.voronoi_core import VoronoiGameCore

__all__ = ["FastVoronoiCore", "PERM_LIMIT"]

PERM_LIMIT = 100            # 分配数超过它时用 Hall 定理。两种算法结果逐位相同，只是快慢：每行的用时枚举与分配数成正比，Hall 定理与
                            # 出口子集数 2^r 成正比，分配数过百时 Hall 定理就更快（7 人 5 个出口 2,520 种：每行约 40 µs 对 1 µs）


class FastVoronoiCore(VoronoiGameCore):
    """VoronoiGameCore，格子打分里的出口分配在分配太多时用 Hall 定理算；Voronoi 区域长度只算可能有贡献的边。
    参数与 VoronoiGameCore 相同。"""

    def pursuer_field(self, joint):
        """与 VoronoiGameCore.pursuer_field 逐位相同（取最小值与顺序无关）：各行位置都一样的追捕者（不参与博弈的人）先合成
        一个最小值，只对其余的人逐行取。"""
        joint = np.atleast_2d(joint)
        if len(joint) * self.n > 25_000_000:
            return None
        same = (joint == joint[:1]).all(axis=0)
        if not same.any() or same.all():
            return super().pursuer_field(joint)
        eff = self.D[joint[0, same]] - self.radii[same][:, None]
        base = eff.min(axis=0)                                        # (n,)
        var = np.flatnonzero(~same)
        out = np.empty((len(joint), self.n))
        chunk = max(1, 4_000_000 // max(1, len(var) * self.n))
        for s in range(0, len(joint), chunk):
            part = (self.D[joint[s:s + chunk][:, var]] - self.radii[var][None, :, None]).min(axis=1)
            out[s:s + chunk] = np.minimum(part, base[None, :])
        return out

    def cell_length(self, e, joint, field=None):
        """与 VoronoiGameCore.cell_length 逐位相同，只算可能有贡献的边。一条边 (u, v) 上逃逸者占的长度不为 0，至少要有一端
        逃逸者严格先到（a_u < P_u 或 a_v < P_v），否则 hi − lo = ((P_u − a_u) + (P_v − a_v)) / 2 ≤ 0；所以两端在每一行都
        不先到的边可以不算。边长都是 1、距离都是整数，每条边的长度是 0.5 的整数倍，求和是精确的，少加几个 0 不改变结果。"""
        joint = np.atleast_2d(joint)
        if self.radii.any() or not np.all(self.ew == 1.0):
            return super().cell_length(e, joint, field)
        a = self.D[e]
        out = np.empty(len(joint))
        chunk = max(1, 4_000_000 // max(1, joint.shape[1] * self.n))
        for s in range(0, len(joint), chunk):
            if field is None:
                pm = (self.D[joint[s:s + chunk]] - self.radii[None, :, None]).min(axis=1)     # (rows, n)
            else:
                pm = field[s:s + chunk]
            ahead = a < pm.max(axis=0)                               # 某一行里逃逸者严格先到的节点
            keep = np.flatnonzero(ahead[self.eu] | ahead[self.ev])
            eu, ev, w = self.eu[keep], self.ev[keep], self.ew[keep]
            au, av = a[eu], a[ev]
            pu, pv = pm[:, eu], pm[:, ev]
            lo = np.where(au < pu, 0.0, (av + w - pu) / 2)
            hi = np.where(av < pv, w, (pv + w - au) / 2)
            out[s:s + chunk] = np.clip(np.minimum(hi, w) - np.maximum(lo, 0.0), 0.0, None).sum(axis=1)
        return out

    def leaf_values(self, e, P, e2, joint, tau2, field=None):
        from epg.ceiling import _hall_levels

        rows, k = joint.shape
        if e2 in self.exit_set:
            return super().leaf_values(e, P, e2, joint, tau2, field)
        reach = self._reachable_exits(e2, tau2)
        r = len(reach)
        if r == 0 or k < r or math.perm(k, r) <= PERM_LIMIT:
            return super().leaf_values(e, P, e2, joint, tau2, field)
        # 下面与 VoronoiGameCore.leaf_values 相同，只有 margin 的算法不同
        caught = ((self.D[joint, e2] - self.radii[None, :]) <= 0).any(axis=1)
        if e2 != e:
            P_arr = np.asarray(P, dtype=np.int64)
            swap = (self.radii[None, :] == 0) & (P_arr[None, :] == e2) & (joint == e)
            caught |= swap.any(axis=1)
        de = self.D[e2, reach]
        dp = self.D[:, reach][joint] - self.radii[None, :, None]
        surely_escape = (de[None, :] < dp.min(axis=1)).any(axis=1)
        margin = np.zeros(rows)
        todo = np.flatnonzero(~caught & ~surely_escape)          # 只有这些行用得上余量
        step = max(1, 4_000_000 >> r)                            # Hall 定理每行要 2^r 个子集：分块算，行多时内存不涨（结果与不分块相同）
        for s in range(0, len(todo), step):
            part = todo[s:s + step]
            margin[part] = _hall_levels(de[None, None, :] - dp[part], -self.T)   # = min(clip(余量, −T, T), 0)
        guarded = margin >= 0
        level = self.T - margin
        v = np.where(caught, 0.0, np.where(surely_escape, 1.0, np.where(guarded, 0.0, -1.0)))
        need = v < 0
        if need.any():
            if self.total_len > 0:
                cell = self.cell_length(e2, joint[need], None if field is None else field[need]) / self.total_len
            else:
                cell = np.zeros(int(need.sum()))
            v[need] = self.cell_weight * (level[need] + 0.5 * cell) / (2 * self.T + 1)
        return v
