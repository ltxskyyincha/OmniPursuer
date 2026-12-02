"""新网络：与人数、出口数无关。

  图编码    稀疏消息传递（均值、最大值两种聚合，再加全图均值），每一步只算一次
  集合层    逃逸者、追捕者、够得着的出口各一个记号，几层带“两两特征偏置”的注意力（距离、出口余量、来不来得及守）
  解码      追捕者按离逃逸者从近到远逐个选“停留或某个邻居”。每个候选先看各出口：走过去之后还来不来得及守、
            这个出口是不是已经有前面的人守上了（claimed）；再结合这名追捕者的记号和前面几步的记忆打分
  价值头    逃逸者在双方都走得好时逃得掉的可能（训练目标：不必守记 1，必守记 0）。也用来给“走完一步后的局面”打分
  必逃头    第二版加的：不必守的局面里，是必逃（1）还是要靠随机（0）。lp 模式给候选打分时用它区分两种不必守的局面

claimed 的规则（训练和推理相同）：一名追捕者选定候选后，在它来得及守、还没人守的出口里，取余量最小的那个记为已守。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import F_CAND, F_CEXIT, F_NODE, F_PAIR, F_TOK, MAXC

__all__ = ["PursuitNet", "to_torch"]


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class GNNLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.msg = nn.Linear(d, d)
        self.upd = mlp(4 * d, 2 * d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, src, dst, deg_inv, gid, counts_inv, lengths=None):
        """lengths（各节点的入边数，边按终点排好）给定时用 segment_reduce 聚合：按顺序逐条相加、取最大，与 index_add_、
        scatter_reduce_ 的结果逐位相同，CPU 上更快（推理用）。"""
        m = self.msg(h)[src]
        if lengths is not None:
            mean = torch.segment_reduce(m, "sum", lengths=lengths, unsafe=True) * deg_inv[:, None]
            mx = torch.segment_reduce(m, "max", lengths=lengths, unsafe=True, initial=-1e4)
        else:
            mean = torch.zeros_like(h).index_add_(0, dst, m) * deg_inv[:, None]
            mx = torch.full_like(h, -1e4).scatter_reduce_(0, dst[:, None].expand_as(m), m, reduce="amax", include_self=True)
        mx = torch.where(mx < -1e3, torch.zeros_like(mx), mx)
        g = torch.zeros(counts_inv.shape[0], h.shape[1], device=h.device, dtype=h.dtype).index_add_(0, gid, h)
        g = g * counts_inv[:, None]
        return self.norm(h + self.upd(torch.cat([h, mean, mx, g[gid]], dim=-1)))


class SetBlock(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = mlp(d, 4 * d, d)

    def forward(self, x, bias, mask, key_major: bool = False):
        """key_major 为真时 bias 的后两维是 (键, 查询)，注意力按“键在前”算：softmax 沿倒数第二维归约。同一个函数，只差浮点舍入；
        CPU 上沿最后一维对很短的行做 softmax 很慢，这样快两倍多（推理用）。"""
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        if key_major:
            att = k @ q.transpose(-1, -2) / math.sqrt(d // self.h) + bias
            att = att.masked_fill(~mask[:, None, :, None], -1e9).softmax(dim=-2)
            y = (att.transpose(-1, -2) @ v).transpose(1, 2).reshape(B, T, d)
        else:
            att = q @ k.transpose(-1, -2) / math.sqrt(d // self.h) + bias
            att = att.masked_fill(~mask[:, None, None, :], -1e9).softmax(dim=-1)
            y = (att @ v).transpose(1, 2).reshape(B, T, d)
        x = x + self.o(y)
        return x + self.ff(self.n2(x))


class PursuitNet(nn.Module):
    def __init__(self, d: int = 64, gnn_layers: int = 5, set_layers: int = 3, heads: int = 4, lost_head: bool = False) -> None:
        super().__init__()
        self.config = {"d": d, "gnn_layers": gnn_layers, "set_layers": set_layers, "heads": heads, "lost_head": lost_head}
        self.d, self.heads, self.L = d, heads, set_layers
        self.node_in = mlp(F_NODE, d, d)
        self.gnn = nn.ModuleList(GNNLayer(d) for _ in range(gnn_layers))
        self.type_emb = nn.Embedding(3, d)
        self.tok_in = nn.Linear(d + F_TOK, d)
        self.pair = mlp(F_PAIR, 32, heads * set_layers)
        self.blocks = nn.ModuleList(SetBlock(d, heads) for _ in range(set_layers))
        self.value = mlp(4 * d, d, 1)
        self.lost = mlp(4 * d, d, 1) if lost_head else None
        self.q_in = mlp(3 * d, d, d)
        self.c_in = nn.Linear(d + F_CAND + 1, d)
        self.e_key = nn.Linear(d + F_CEXIT + 1, d)
        self.e_val = nn.Linear(d + F_CEXIT + 1, d)
        self.score = mlp(3 * d, d, 1)
        self.gru = nn.GRUCell(2 * d, d)

    # ------------------------------------------------------------------ 编码
    def encode_graph(self, b: Dict[str, torch.Tensor], fast: bool = False):
        h = self.node_in(b["x"])
        counts = torch.zeros(b["B"], device=h.device, dtype=h.dtype).index_add_(0, b["gid"], torch.ones_like(b["gid"], dtype=h.dtype))
        counts_inv = 1.0 / counts.clamp(min=1.0)
        lengths = None
        if fast and h.device.type == "cpu" and "deg" in b:
            lengths = b["deg"]                     # 边按终点排好了（build_batch），每个节点的入边是连续的一段
        for layer in self.gnn:
            h = layer(h, b["src"], b["dst"], b["deg_inv"], b["gid"], counts_inv, lengths)
        g = torch.zeros(b["B"], h.shape[1], device=h.device, dtype=h.dtype).index_add_(0, b["gid"], h) * counts_inv[:, None]
        return h, g

    def encode_set(self, h, tok_node, tok_type, tok_feat, tok_mask, pair, fast: bool = False):
        """fast 为真时注意力按“键在前”算（SetBlock 的 key_major，推理用）。"""
        x = self.tok_in(torch.cat([h[tok_node], tok_feat], dim=-1)) + self.type_emb(tok_type)
        B, T = tok_mask.shape
        bias = self.pair(pair).view(B, T, T, self.L, self.heads)
        if fast:
            bias = bias.permute(3, 0, 4, 2, 1).contiguous()                                 # (层, B, 头, 键, 查询)
        else:
            bias = bias.permute(3, 0, 4, 1, 2)                                              # (层, B, 头, 查询, 键)
        for layer, blk in enumerate(self.blocks):
            x = blk(x, bias[layer], tok_mask, key_major=fast)
        return x

    def _pool(self, tok, tok_type, tok_mask, g):
        m = tok_mask.float()
        pm = m * (tok_type == 1).float()
        xm = m * (tok_type == 2).float()
        pur = (tok * pm[..., None]).sum(1) / pm.sum(1, keepdim=True).clamp(min=1.0)
        ext = (tok * xm[..., None]).sum(1) / xm.sum(1, keepdim=True).clamp(min=1.0)
        return torch.cat([tok[:, 0], pur, ext, g], dim=-1)

    def value_logit(self, tok, tok_type, tok_mask, g):
        return self.value(self._pool(tok, tok_type, tok_mask, g)).squeeze(-1)

    def lost_logit(self, tok, tok_type, tok_mask, g):
        return self.lost(self._pool(tok, tok_type, tok_mask, g)).squeeze(-1)

    # ------------------------------------------------------------------ 解码
    def _step(self, b, h, tok, g, exit_tok, j: int, src, mem, claimed, chosen):
        """第 j 步各候选的打分。src：每一行对应哪个局面（束搜索时一个局面占几行）。返回 (logit, 候选编码, 出口摘要)。"""
        n = src.shape[0]
        d = self.d
        R = claimed.shape[1]
        cand = b["cand"][src, j]                                                             # (n, C)
        cnode = cand.clamp(min=0)
        nprev = (chosen[:, :, None] == cand[:, None, :]).sum(1).float().clamp(max=3) / 3       # 前面几个人选了这个节点
        ptok = tok[src, 1 + j] if 1 + j < tok.shape[1] else torch.zeros_like(mem)
        q = self.q_in(torch.cat([ptok, mem, g[src]], dim=-1))
        ce = self.c_in(torch.cat([h[cnode], b["cand_feat"][src, j], nprev[..., None]], dim=-1))     # (n, C, d)
        cl = claimed[:, None, :, None].expand(n, MAXC, R, 1).float()
        ef = torch.cat([b["cexit"][src, j], cl], dim=-1)                                      # (n, C, R, F_CEXIT + 1)
        et = exit_tok[src][:, None].expand(n, MAXC, R, d)
        key = self.e_key(torch.cat([et, ef], dim=-1))
        val = self.e_val(torch.cat([et, ef], dim=-1))
        emask = b["exit_mask"][src]
        att = ((ce + q[:, None])[:, :, None, :] * key).sum(-1) / math.sqrt(d)                 # (n, C, R)
        att = att.masked_fill(~emask[:, None, :], -1e9).softmax(dim=-1) * emask[:, None, :].float()
        summ = (att[..., None] * val).sum(2)                                                 # (n, C, d)
        logit = self.score(torch.cat([q[:, None].expand(n, MAXC, d), ce, summ], dim=-1)).squeeze(-1)
        return logit.masked_fill(cand < 0, -1e9), ce, summ

    def _advance(self, b, j: int, src, pick, ce_p, summ_p, mem, claimed, chosen):
        """选定第 j 步的候选之后更新记忆、claimed（规则见开头）、已选节点。ce_p、summ_p 是选中候选的编码和摘要。"""
        n = src.shape[0]
        ar = torch.arange(n, device=src.device)
        active = b["step_mask"][src, j]
        mem = torch.where(active[:, None], self.gru(torch.cat([ce_p, summ_p], dim=-1), mem), mem)
        grow = b["guard"][src, j][ar, pick] & ~claimed & b["exit_mask"][src]                  # (n, R)
        slack = b["slackp"][src, j][ar, pick]
        sp = torch.where(grow, slack, torch.full_like(slack, 1e9))
        jstar = sp.argmin(dim=-1)
        hit = (sp[ar, jstar] < 1e8) & active
        claimed = claimed.clone()
        claimed[ar[hit], jstar[hit]] = True
        chosen = chosen.clone()
        chosen[:, j] = torch.where(active, b["cand"][src, j][ar, pick], torch.full_like(pick, -2))
        return mem, claimed, chosen

    def _init_state(self, b, n: int, dev, dtype):
        K = b["step_mask"].shape[1]
        R = b["exit_mask"].shape[1]
        return (torch.zeros(n, self.d, device=dev, dtype=dtype), torch.zeros(n, R, dtype=torch.bool, device=dev),
                torch.full((n, K), -2, dtype=torch.long, device=dev))

    def _exit_tok(self, b, tok):
        B, R = b["exit_mask"].shape
        return torch.gather(tok, 1, b["exit_pos"][..., None].expand(B, R, self.d))

    def decode(self, b, h, tok, g, choice: Optional[torch.Tensor] = None):
        """逐人解码。choice 给定时按示范路径走（训练），否则每步取分数最高的候选（推理）。
        返回 (各步的对数概率 (B, K, MAXC)，各步选中的候选下标 (B, K))。"""
        B, K = b["step_mask"].shape
        src = torch.arange(B, device=h.device)
        mem, claimed, chosen = self._init_state(b, B, h.device, h.dtype)
        exit_tok = self._exit_tok(b, tok)
        logps, picks = [], []
        for j in range(K):
            logit, ce, summ = self._step(b, h, tok, g, exit_tok, j, src, mem, claimed, chosen)
            pick = choice[:, j] if choice is not None else logit.argmax(dim=-1)
            pick = torch.where(b["step_mask"][:, j], pick, torch.zeros_like(pick))
            logps.append(F.log_softmax(logit, dim=-1))
            picks.append(pick)
            mem, claimed, chosen = self._advance(b, j, src, pick, ce[src, pick], summ[src, pick], mem, claimed, chosen)
        return torch.stack(logps, 1), torch.stack(picks, 1)

    def _prep(self, b, h, tok, g) -> Dict[str, Any]:
        """推理用：解码里与束的状态无关的部分，每个局面先算一次（_step_fast 用）。

        e_key、e_val、c_in、q_in 和 score 的第一层都是线性层，按输入拆开：出口记号、候选节点的编码和固定特征、追捕者记号、
        全图摘要这几块每个局面只算一次；每一步只补上随束的状态变的几维（前面几人选了这个节点、claimed、记忆）。出口的键和值
        不再按“候选 × 出口”展开成 (行, 候选, 出口, d) 再过线性层，注意力分数和摘要直接由拆开的几块拼出。"""
        d = self.d
        K = b["step_mask"].shape[1]
        exit_tok = self._exit_tok(b, tok)                                                   # (B, R, d)
        wk, wv, wc, wq, ws = self.e_key.weight, self.e_val.weight, self.c_in.weight, self.q_in[0].weight, self.score[0].weight
        ce0 = F.linear(torch.cat([h[b["cand"].clamp(min=0)], b["cand_feat"]], dim=-1), wc[:, :-1], self.c_in.bias)   # (B, K, C, d)
        q0 = F.linear(tok[:, 1:1 + K], wq[:, :d], self.q_in[0].bias) + F.linear(g, wq[:, 2 * d:])[:, None]           # (B, K, d)
        return {"Ak": F.linear(exit_tok, wk[:, :d], self.e_key.bias), "Av": F.linear(exit_tok, wv[:, :d], self.e_val.bias),
                "wk_f": wk[:, d:].t().contiguous(), "wv_f": wv[:, d:].contiguous(),              # (3, d)、(d, 3)：cexit 两维和 claimed
                "ce0": ce0, "wc_n": wc[:, -1], "q0": q0, "wq_m": wq[:, d:2 * d],
                "sc0": F.linear(ce0, ws[:, d:2 * d]), "ws_n": ws[:, d:2 * d] @ wc[:, -1], "ws_q": ws[:, :d], "ws_s": ws[:, 2 * d:]}

    def beam(self, b, h, tok, g, width: int, fast: bool = True):
        """束搜索：每个局面留 width 个对数概率最高的联合动作。返回 (各束各步选中的候选下标 (B, W, K)，各束的对数概率 (B, W))；
        候选不够时多出来的束对数概率在 −1e9 左右。fast 为真时用 _prep / _step_fast（同一个函数，只差浮点舍入，快几倍），
        为假时逐步调用训练用的 _step。"""
        if fast:
            return self._beam_fast(b, h, tok, g, width)
        B, K = b["step_mask"].shape
        W = width
        dev = h.device
        src = torch.arange(B, device=dev).repeat_interleave(W)                               # (B*W,)
        mem, claimed, chosen = self._init_state(b, B * W, dev, h.dtype)
        exit_tok = self._exit_tok(b, tok)
        score = torch.full((B, W), -1e9, device=dev)
        score[:, 0] = 0.0
        picks = torch.zeros(B * W, K, dtype=torch.long, device=dev)
        for j in range(K):
            logit, ce, summ = self._step(b, h, tok, g, exit_tok, j, src, mem, claimed, chosen)
            logp = F.log_softmax(logit, dim=-1)                                              # (B*W, C)
            active = b["step_mask"][src, j]
            stay = torch.full_like(logp, -1e9)
            stay[:, 0] = 0.0
            logp = torch.where(active[:, None], logp, stay)                                  # 这个局面已经解完：原样保留
            total = (score.view(B * W, 1) + logp).view(B, W * MAXC)
            vals, idx = total.topk(W, dim=1)
            rows = (torch.arange(B, device=dev)[:, None] * W + idx // MAXC).view(-1)
            c = (idx % MAXC).view(-1)
            mem, claimed, chosen, picks = mem[rows], claimed[rows], chosen[rows], picks[rows].clone()
            picks[:, j] = torch.where(active[rows], c, torch.zeros_like(c))
            mem, claimed, chosen = self._advance(b, j, src, picks[:, j], ce[rows, c], summ[rows, c], mem, claimed, chosen)
            score = vals
        return picks.view(B, W, K), score

    def _beam_fast(self, b, h, tok, g, width: int):
        """beam 的快速版本：选法、claimed 的规则与 beam 相同，打分用 _prep 拆好的几块（见 _beam_loop）。"""
        pr = self._prep(b, h, tok, g)
        return _run_beam_loop(b["cand"], b["cexit"], b["guard"], b["slackp"], b["step_mask"], b["exit_mask"],
                              pr["q0"], pr["ce0"], pr["sc0"], pr["Ak"], pr["Av"], pr["wq_m"], self.q_in[2].weight,
                              self.q_in[2].bias, pr["wc_n"], pr["wk_f"], pr["wv_f"], pr["ws_q"], pr["ws_n"], pr["ws_s"],
                              self.score[0].bias, self.score[2].weight, self.score[2].bias, self.gru.weight_ih,
                              self.gru.weight_hh, self.gru.bias_ih, self.gru.bias_hh, int(width))

    def after_value(self, h, g, q, with_lost: bool = False, fast: bool = False):
        """“走完一步后的局面”的价值 logit（记号用父局面的节点编码）。q 里是 q_parent、q_tok_* 和 q_pair。
        with_lost 为真时另外返回必逃头的 logit（没有必逃头时是 None）。fast 见 encode_set（推理用）。"""
        qt = self.encode_set(h, q["q_tok_node"], q["q_tok_type"], q["q_tok_feat"], q["q_tok_mask"], q["q_pair"], fast=fast)
        gp = g[q["q_parent"]]
        v = self.value_logit(qt, q["q_tok_type"], q["q_tok_mask"], gp)
        if not with_lost:
            return v
        return v, (self.lost_logit(qt, q["q_tok_type"], q["q_tok_mask"], gp) if self.lost is not None else None)

    # ------------------------------------------------------------------ 训练
    def forward(self, b) -> Dict[str, torch.Tensor]:      # DDP 通过 forward 调用
        return self.losses(b)

    def losses(self, b) -> Dict[str, torch.Tensor]:
        h, g = self.encode_graph(b)
        tok = self.encode_set(h, b["tok_node"], b["tok_type"], b["tok_feat"], b["tok_mask"], b["pair"])
        out: Dict[str, torch.Tensor] = {}
        v = self.value_logit(tok, b["tok_type"], b["tok_mask"], g)
        out["value"] = F.binary_cross_entropy_with_logits(v, b["y_value"])
        out["value_acc"] = ((v > 0).float() == b["y_value"]).float().mean()
        if self.lost is not None:
            known = b["lost_known"]
            if known.any():
                lv = self.lost_logit(tok, b["tok_type"], b["tok_mask"], g)[known]
                out["lost"] = F.binary_cross_entropy_with_logits(lv, b["y_lost"][known])
                out["lost_acc"] = ((lv > 0).float() == b["y_lost"][known]).float().mean()
            else:
                out["lost"] = torch.zeros((), device=h.device)
                out["lost_acc"] = torch.zeros((), device=h.device)
        hp = b["has_policy"]
        if hp.any():
            logp, _ = self.decode(b, h, tok, g, choice=b["choice"])
            ok = torch.logsumexp(logp.masked_fill(~b["valid"], -1e9), dim=-1)                 # (B, K)：选中正确集合的对数概率
            step = b["step_mask"] & hp[:, None]
            per_state = -(ok * step.float()).sum(1)
            out["policy"] = per_state[hp].mean()
            # 贪心解码每一步都落在正确集合里的比例（按示范路径的前缀）
            greedy_ok = torch.gather(b["valid"], 2, logp.argmax(-1, keepdim=True)).squeeze(-1) | ~step
            out["policy_acc"] = greedy_ok.all(1)[hp].float().mean()
        else:
            out["policy"] = torch.zeros((), device=h.device)
            out["policy_acc"] = torch.zeros((), device=h.device)
        if b["q_parent"].numel():
            qv = self.after_value(h, g, b)
            out["after"] = F.binary_cross_entropy_with_logits(qv, b["q_y"])
            out["after_acc"] = ((qv > 0).float() == b["q_y"]).float().mean()
        else:
            out["after"] = torch.zeros((), device=h.device)
            out["after_acc"] = torch.zeros((), device=h.device)
        return out

    # ------------------------------------------------------------------ 推理
    @torch.no_grad()
    def encode(self, b, fast: bool = False):
        """推理用的编码。fast 为真时图编码的聚合用 segment_reduce（与训练时的写法逐位相同，更快），注意力按“键在前”算。"""
        h, g = self.encode_graph(b, fast=fast)
        tok = self.encode_set(h, b["tok_node"], b["tok_type"], b["tok_feat"], b["tok_mask"], b["pair"], fast=fast)
        return h, g, tok

    @torch.no_grad()
    def greedy(self, b, fast: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """每一步取分数最高的候选。返回 (各步选中的候选下标 (B, K)，局面的价值 logit (B,))。fast 见 encode。"""
        h, g, tok = self.encode(b, fast=fast)
        _, picks = self.decode(b, h, tok, g)
        return picks, self.value_logit(tok, b["tok_type"], b["tok_mask"], g)


def _beam_loop(cand_all: torch.Tensor, cexit_all: torch.Tensor, guard_all: torch.Tensor, slack_all: torch.Tensor,
               step_mask: torch.Tensor, exit_mask: torch.Tensor, q0: torch.Tensor, ce0: torch.Tensor, sc0: torch.Tensor,
               Ak0: torch.Tensor, Av0: torch.Tensor, wq_m: torch.Tensor, wq2: torch.Tensor, bq2: torch.Tensor,
               wc_n: torch.Tensor, wk_f: torch.Tensor, wv_f: torch.Tensor, ws_q: torch.Tensor, ws_n: torch.Tensor,
               ws_s: torch.Tensor, bs1: torch.Tensor, ws2: torch.Tensor, bs2: torch.Tensor, w_ih: torch.Tensor,
               w_hh: torch.Tensor, b_ih: torch.Tensor, b_hh: torch.Tensor, W: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """PursuitNet._beam_fast 的循环。与 beam（逐步调用 _step、_advance）是同一个函数，只差浮点舍入：选法、claimed 的规则相同，
    打分用 _prep 拆好的几块（e_key、e_val、c_in、q_in、score 的第一层都是线性层，按输入拆开，出口的键和值不再按
    “候选 × 出口”展开成 (行, 候选, 出口, d)）。写成只用张量参数的函数，能编译成 TorchScript（_run_beam_loop），
    省掉每个小算子的 Python 开销。

    cand_all (B, K, C)、cexit_all (B, K, C, R, 2)、guard_all、slack_all (B, K, C, R)、step_mask (B, K)、exit_mask (B, R)
    来自 build_batch；q0 (B, K, d)、ce0、sc0 (B, K, C, d)、Ak0、Av0 (B, R, d) 来自 _prep，其余是权重。"""
    B = cand_all.shape[0]
    K = cand_all.shape[1]
    C = cand_all.shape[2]
    R = exit_mask.shape[1]
    d = q0.shape[2]
    n = B * W
    dev = q0.device
    src = torch.arange(B, device=dev).repeat_interleave(W)                                   # 每一行属于哪个局面
    all_active = bool(step_mask.all())
    Akt = Ak0[src].transpose(1, 2)                                                           # (n, d, R)
    Av = Av0[src]
    emask = exit_mask[src]                                                                   # (n, R)
    em3 = emask[:, None, :]
    emf3 = em3.float()
    mem = torch.zeros(n, d, device=dev, dtype=q0.dtype)
    claimed = torch.zeros(n, R, dtype=torch.bool, device=dev)
    chosen = torch.full((n, K), -2, dtype=torch.long, device=dev)
    score = torch.full((B, W), -1e9, device=dev)
    score[:, 0] = 0.0
    picks = torch.zeros(n, K, dtype=torch.long, device=dev)
    ar = torch.arange(n, device=dev)
    base = torch.arange(B, device=dev)[:, None] * W
    stay = torch.full((n, C), -1e9, device=dev)
    stay[:, 0] = 0.0
    exit_ids = torch.arange(R, device=dev)[None, :]
    for j in range(K):
        cand = cand_all[src, j]                                                              # (n, C)
        cexit = cexit_all[src, j]                                                            # (n, C, R, 2)
        nprev = (chosen[:, :, None] == cand[:, None, :]).sum(1).float().clamp(max=3.0) / 3  # 前面几个人选了这个节点
        q = F.linear(F.relu(q0[src, j] + F.linear(mem, wq_m)), wq2, bq2)                    # (n, d)
        ce = ce0[src, j] + nprev[:, :, None] * wc_n                                         # (n, C, d)
        u = ce + q[:, None]
        uf = u @ wk_f.t()                                                                    # (n, C, 3)
        cl = claimed.float()[:, None, :]                                                     # (n, 1, R)
        att = torch.bmm(u, Akt)                                                              # (n, C, R)
        att = (att + cexit[:, :, :, 0] * uf[:, :, 0:1] + cexit[:, :, :, 1] * uf[:, :, 1:2] + cl * uf[:, :, 2:3]) / math.sqrt(d)
        att = att.masked_fill(~em3, -1e9).softmax(dim=-1) * emf3
        ef = torch.stack([(att * cexit[:, :, :, 0]).sum(-1), (att * cexit[:, :, :, 1]).sum(-1), (att * cl).sum(-1)], dim=-1)
        summ = torch.bmm(att, Av) + ef @ wv_f.t()                                            # (n, C, d)
        pre = F.linear(q, ws_q)[:, None] + sc0[src, j] + nprev[:, :, None] * ws_n + F.linear(summ, ws_s, bs1)
        logit = F.linear(F.relu(pre), ws2, bs2).squeeze(-1).masked_fill(cand < 0, -1e9)
        logp = F.log_softmax(logit, dim=-1)
        active = step_mask[src, j]
        if not all_active:
            logp = torch.where(active[:, None], logp, stay)                                  # 这个局面已经解完：原样保留
        total = (score.view(n, 1) + logp).view(B, W * C)
        vals, idx = total.topk(W, dim=1)
        rows = (base + idx // C).view(-1)
        c = (idx % C).view(-1)
        mem, claimed, chosen, picks = mem[rows], claimed[rows], chosen[rows], picks[rows]
        new_mem = torch.gru_cell(torch.cat([ce[rows, c], summ[rows, c]], dim=-1), mem, w_ih, w_hh, b_ih, b_hh)
        pick_node = cand[rows, c]
        hit_ok = active[rows]
        if all_active:
            picks[:, j] = c
            mem = new_mem
        else:
            picks[:, j] = torch.where(hit_ok, c, torch.zeros_like(c))
            mem = torch.where(hit_ok[:, None], new_mem, mem)
            pick_node = torch.where(hit_ok, pick_node, torch.full_like(c, -2))
        # claimed：选定的候选来得及守、还没人守的出口里，余量最小的那个（与 _advance 相同）
        pk = picks[:, j]
        gj = guard_all[src, j][ar, pk] & ~claimed & emask                                    # (n, R)
        sp = torch.where(gj, slack_all[src, j][ar, pk], torch.full(gj.shape, 1e9, device=dev))
        smin, jstar = sp.min(dim=-1)
        hit = smin < 1e8
        if not all_active:
            hit = hit & hit_ok
        claimed = claimed | ((exit_ids == jstar[:, None]) & hit[:, None])
        chosen[:, j] = pick_node
        score = vals
    return picks.view(B, W, K), score


_COMPILED: Dict[str, Any] = {}


def _run_beam_loop(*args):
    """调用 _beam_loop：第一次调用时编译成 TorchScript（之后同一进程里复用）；编译不了（没有 TorchScript 的环境）就直接执行。
    编译版和直接执行算的是同一串算子，结果逐位相同（测试核对）。"""
    fn = _COMPILED.get("beam")
    if fn is None:
        import warnings

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")          # torch 2.10 起 torch.jit.script 提示已弃用，功能照旧
                fn = torch.jit.script(_beam_loop)
        except Exception:
            fn = _beam_loop
        _COMPILED["beam"] = fn
    return fn(*args)


_LONG = {"src", "dst", "gid", "deg", "tok_node", "tok_type", "k", "exit_pos", "cand", "order", "choice", "q_parent",
         "q_tok_node", "q_tok_type"}
_BOOL = {"tok_mask", "exit_mask", "guard", "step_mask", "valid", "has_policy", "q_tok_mask", "lost_known"}


def to_torch(batch: Dict[str, Any], device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, v in batch.items():
        if key == "B":
            out[key] = int(v)
        elif key in _LONG:
            out[key] = torch.as_tensor(v, dtype=torch.long).to(device, non_blocking=True)
        elif key in _BOOL:
            out[key] = torch.as_tensor(v, dtype=torch.bool).to(device, non_blocking=True)
        else:
            out[key] = torch.as_tensor(v, dtype=torch.float32).to(device, non_blocking=True)
    return out
