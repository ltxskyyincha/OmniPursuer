"""训练新网络（策略：选中正确集合的对数概率；价值：局面、走完一步后的局面是不是必守）。

单卡或本机：  python -m pursuit_net.train --labels <标签目录> --bank <图库.npz> --out <输出目录>
多卡：        torchrun --standalone --nproc_per_node 8 -m pursuit_net.train ...（DDP，每张卡一份数据）

--labels 可以给几个目录（逗号分隔），读里面全部的 *.npz 分片。--init 从已有的权重接着训。
输出：<out>/model.pt（最后的权重）、<out>/train_log.jsonl（训练和验证的损失、准确率）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

__all__ = ["LabelData", "main"]


class LabelData:
    """全部分片读进内存；图的距离矩阵等按图预先算好（多进程读数据时共享）。"""

    def __init__(self, label_dirs: Sequence[str], bank_path: str, log=print) -> None:
        from .features import GraphInfo
        from .maps import MapBank

        files = sorted(p for d in label_dirs for p in Path(d).glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"{label_dirs} 下没有标签分片")
        cols: Dict[str, List[np.ndarray]] = {k: [] for k in ("e", "t", "P", "cls", "source", "scen", "mv_lo", "mv_hi",
                                                             "c_lo", "c_hi")}
        self.mv: List[np.ndarray] = []
        self.c_pos: List[np.ndarray] = []
        self.c_e: List[np.ndarray] = []
        self.c_y: List[np.ndarray] = []
        self.scen_map: List[int] = []
        self.scen_exits: List[np.ndarray] = []
        mv_base = c_base = 0
        for f in files:
            z = np.load(f)
            s0 = len(self.scen_map)
            off = z["scen_ex_off"]
            for i, m in enumerate(z["scen_map"].tolist()):
                self.scen_map.append(int(m))
                self.scen_exits.append(z["scen_exits"][off[i]:off[i + 1]].astype(np.int64))
            cols["e"].append(z["e"])
            cols["t"].append(z["t"])
            cols["P"].append(z["P"])
            cols["cls"].append(z["cls"])
            cols["source"].append(z["source"])
            cols["scen"].append(z["scen"] + s0)
            cols["mv_lo"].append(z["mv_off"][:-1] + mv_base)
            cols["mv_hi"].append(z["mv_off"][1:] + mv_base)
            cols["c_lo"].append(z["c_off"][:-1] + c_base)
            cols["c_hi"].append(z["c_off"][1:] + c_base)
            self.mv.append(z["mv"])
            self.c_pos.append(z["c_pos"])
            self.c_e.append(z["c_e"])
            self.c_y.append(z["c_y"])
            mv_base += len(z["mv"])
            c_base += len(z["c_e"])
        self.cols = {k: np.concatenate(v) for k, v in cols.items()}
        self.mv_all = np.concatenate(self.mv) if self.mv else np.zeros((0, 10), np.int8)
        self.c_pos_all = np.concatenate(self.c_pos)
        self.c_e_all = np.concatenate(self.c_e)
        self.c_y_all = np.concatenate(self.c_y)
        del self.mv, self.c_pos, self.c_e, self.c_y
        self.bank = MapBank(bank_path)
        used = sorted(set(self.scen_map))
        t0 = time.time()
        self.graphs = {m: GraphInfo(self.bank.dist(m), self.bank.neighbors(m)) for m in used}
        self.n = len(self.cols["e"])
        log(f"读入 {len(files)} 个分片、{self.n} 个局面、{len(self.scen_map)} 组出口、{len(used)} 张图"
            f"（建图 {time.time() - t0:.0f} 秒）")

    def counts(self) -> Dict[str, Any]:
        from .labels import CLASS_NAMES

        cls = self.cols["cls"]
        k = (self.cols["P"] >= 0).sum(axis=1)
        return {"states": int(self.n), "by_class": {CLASS_NAMES[c]: int((cls == c).sum()) for c in CLASS_NAMES},
                "by_k": {int(v): int((k == v).sum()) for v in np.unique(k)}}

    def spec(self, i: int):
        from .features import StateSpec

        c = self.cols
        P = [int(p) for p in c["P"][i] if p >= 0]
        k = len(P)
        moves = [tuple(int(v) for v in row[:k]) for row in self.mv_all[c["mv_lo"][i]:c["mv_hi"][i]]]
        lo, hi = c["c_lo"][i], c["c_hi"][i]
        cells = [(tuple(int(v) for v in self.c_pos_all[j][:k]), int(self.c_e_all[j]), int(self.c_y_all[j]))
                 for j in range(lo, hi)]
        s = int(c["scen"][i])
        return StateSpec(self.graphs[self.scen_map[s]], self.scen_exits[s], int(c["e"][i]), P, int(c["t"][i]),
                         int(c["cls"][i]), moves, cells)

    def collate(self, idx: Sequence[int]):
        from .features import build_batch

        rng = random.Random(random.getrandbits(64))
        return build_batch([self.spec(int(i)) for i in idx], teacher=True, rng=rng)

    def split(self, val_every: int = 50):
        """按出口组分训练集和验证集：每 val_every 组出口里的局面留一组做验证。"""
        scen = self.cols["scen"]
        is_val = (scen % val_every) == 0
        return np.flatnonzero(~is_val), np.flatnonzero(is_val)


class _Index:
    def __init__(self, idx):
        self.idx = idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return int(self.idx[i])


def main(argv: Optional[List[str]] = None) -> int:
    import torch
    import torch.distributed as dist

    from .model import PursuitNet, to_torch

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--labels", required=True, help="标签目录，逗号分隔")
    p.add_argument("--bank", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init", default="", help="从这份权重接着训")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=256, help="每张卡的批大小")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--workers", type=int, default=8, help="每张卡读数据的进程数")
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--gnn-layers", type=int, default=5)
    p.add_argument("--set-layers", type=int, default=3)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mine-repeat", type=int, default=1, help="找漏洞得到的局面在训练集里重复几次（加重）")
    p.add_argument("--lost-head", action="store_true", help="加必逃头（第二版）")
    p.add_argument("--device", default="", help="默认有显卡用显卡")
    args = p.parse_args(argv)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local)
    device = torch.device(args.device or (f"cuda:{local}" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed * 1000 + rank)
    torch.manual_seed(args.seed * 1000 + rank)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        if rank == 0:
            print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    data = LabelData([d for d in args.labels.split(",") if d], args.bank, log)
    tr_idx, va_idx = data.split()
    if args.mine_repeat > 1:
        from .labels import SOURCES

        mined = tr_idx[data.cols["source"][tr_idx] == SOURCES["mine"]]
        tr_idx = np.concatenate([tr_idx] + [mined] * (args.mine_repeat - 1))
        log(f"找漏洞得到的 {len(mined)} 个局面重复 {args.mine_repeat} 次")
    tr_idx = tr_idx[np.random.default_rng(args.seed).permutation(len(tr_idx))]
    log(f"训练 {len(tr_idx)} 个局面，验证 {len(va_idx)} 个；{json.dumps(data.counts(), ensure_ascii=False)}")

    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=True)
        cfg = dict(ck["config"])
        if args.lost_head:
            cfg["lost_head"] = True
        net = PursuitNet(**cfg)
        missing, unexpected = net.load_state_dict(ck["model"], strict=False)
        if unexpected or any(not k.startswith("lost.") for k in missing):
            raise RuntimeError(f"{args.init} 与网络结构不符：缺 {missing}，多 {unexpected}")
        log(f"从 {args.init} 接着训" + ("（必逃头是新加的）" if missing else ""))
    else:
        net = PursuitNet(d=args.d, gnn_layers=args.gnn_layers, set_layers=args.set_layers, lost_head=args.lost_head)
    net.to(device)
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local], find_unused_parameters=True) \
        if world > 1 else net
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)

    warmup = min(args.warmup, max(1, args.steps // 10))

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        frac = (step - warmup) / max(1, args.steps - warmup)
        return 1e-5 + 0.5 * (args.lr - 1e-5) * (1 + math.cos(math.pi * min(1.0, frac)))

    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    ds = _Index(tr_idx)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True) \
        if world > 1 else None
    loader = DataLoader(ds, batch_size=args.batch, shuffle=sampler is None, sampler=sampler, collate_fn=data.collate,
                        num_workers=args.workers, persistent_workers=args.workers > 0, drop_last=True,
                        prefetch_factor=4 if args.workers > 0 else None)
    val_batches = [va_idx[i:i + args.batch] for i in range(0, min(len(va_idx), 8 * args.batch), args.batch)]
    log_path = out / "train_log.jsonl"
    step, epoch, t0, seen = 0, 0, time.time(), 0
    acc: Dict[str, float] = {}

    def evaluate() -> Dict[str, float]:
        net.eval()
        tot: Dict[str, float] = {}
        with torch.no_grad():
            for vb in val_batches:
                res = net.losses(to_torch(data.collate(vb), device))
                for k_, v_ in res.items():
                    tot[k_] = tot.get(k_, 0.0) + float(v_) / len(val_batches)
        net.train()
        return tot

    net.train()
    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for nb in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            b = to_torch(nb, device)
            res = _losses(model, b, world)
            loss = res["policy"] + 0.5 * res["value"] + 0.5 * res["after"] + 0.5 * res.get("lost", 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            seen += nb["B"] * world
            for k_, v_ in res.items():
                acc[k_] = acc.get(k_, 0.0) + float(v_.detach())
            if step % args.log_every == 0 or step == args.steps:
                n_ = args.log_every if step % args.log_every == 0 else step % args.log_every
                row = {"step": step, "epoch": epoch, "lr": lr_at(step), "states_per_s": round(seen / (time.time() - t0), 1),
                       **{k_: round(v_ / n_, 4) for k_, v_ in acc.items()}}
                acc = {}
                if step % args.eval_every == 0 or step == args.steps:
                    row["val"] = {k_: round(v_, 4) for k_, v_ in evaluate().items()} if rank == 0 and val_batches else {}
                if rank == 0:
                    with open(log_path, "a", encoding="utf-8", newline="\n") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                log(f"第 {step} 步：策略 {row.get('policy')}（贪心全对 {row.get('policy_acc')}），价值 {row.get('value')}"
                    f"（{row.get('value_acc')}），走完一步后 {row.get('after')}（{row.get('after_acc')}），"
                    f"{row['states_per_s']} 局面/秒" + (f"；验证 {row['val']}" if row.get("val") else ""))
            if step >= args.steps:
                break
        epoch += 1
    if rank == 0:
        torch.save({"config": net.config, "model": {k_: v_.cpu() for k_, v_ in net.state_dict().items()}, "step": step},
                   out / "model.pt")
        log(f"已保存 {out / 'model.pt'}（{step} 步，{(time.time() - t0) / 60:.1f} 分钟）")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


def _losses(model, b, world: int):
    """DDP 下要通过包装后的对象调用前向，梯度才会同步。"""
    if world > 1:
        return model(b)
    return model.losses(b)


if __name__ == "__main__":
    raise SystemExit(main())
