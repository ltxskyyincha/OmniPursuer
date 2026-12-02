"""训练 OmniPursuer：造图 → 打标签 → 训练 → 找漏洞再训练（4 轮）。这是发布的权重最后一个训练阶段的配方。

用法（仓库根目录）：
    python -u -m pursuit_net.run train --out runs/train --init weights/omnipursuer.pt   # 从发布的权重接着训
    python -u -m pursuit_net.run train --out runs/train                                   # 从头训（只有这一阶段的数据）
    python -u -m pursuit_net.run train --smoke --gpus cpu --out runs/train_smoke          # 试跑：每一步都跑一点

发布的权重是先后四个阶段接着训出来的：每个阶段从上一阶段最后一轮的权重接着训，标签是此前各阶段的标签加这一阶段新打的。
这里是最后一个阶段的配方（--labels 可以把以前打的标签目录一起拿来训练）：
  图库    程序生成的八类图 4,000 张、EPG 原仓库的 152 张地牢训练图、1,500 张 osmlike 图（与发布的权重用的图库相同）
  标签    8,000 个任务，6 到 10 人，只放开离逃逸者最近的 3 人求解；判不完的局面再放开 2 人判一次，只取判出的必守；
          图按类别抽（FAMILY_WEIGHTS）
  训练    第 0 轮 15,000 步；找漏洞 4 轮，每轮 2,000 个任务，2 到 10 人：对当前网络求最强逃逸者，沿逃脱路线找出第一个走错的局面，
          打标签后合进训练集，再训 10,000 步；找漏洞得到的局面在训练集里重复 4 次
图库里的地牢训练图要用 EPG 原仓库（见 README）。中断后再运行同一条命令会接着跑：每个阶段的结果都落盘，打标签、找漏洞按任务记账，
已完成的跳过。CPU 部分（打标签、找漏洞）用多进程，训练用 torchrun 在各张卡上做 DDP。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]

FULL = {"maps": 4000, "osmlike": 1500, "label_tasks": 8000, "label_keep": 300, "label_budget": 240, "train_steps": 15000,
        "mine_tasks": 2000, "mine_openings": 30, "mine_keep": 150, "mine_budget": 240, "mine_steps": 10000,
        "rounds": 4, "mine_repeat": 4, "focus": 3, "fallback_focus": 2, "margin_floor": None, "path_seconds": 20,
        "search_seconds": 60}
SMOKE = {"maps": 60, "osmlike": 30, "label_tasks": 40, "label_keep": 60, "label_budget": 30, "train_steps": 200,
         "mine_tasks": 27, "mine_openings": 8, "mine_keep": 40, "mine_budget": 40, "mine_steps": 100,
         "rounds": 1, "mine_repeat": 4, "focus": 3, "fallback_focus": 2, "margin_floor": None, "path_seconds": 4,
         "search_seconds": 6}
K_WEIGHTS = {6: 0.15, 7: 0.2, 8: 0.2, 9: 0.2, 10: 0.25}                                    # 新打的标签：6 到 10 人
K_WEIGHTS_MINE = {2: 0.04, 3: 0.08, 4: 0.08, 5: 0.10, 6: 0.14, 7: 0.14, 8: 0.14, 9: 0.14, 10: 0.14}
# 按图的类别抽图（标签、找漏洞都是）：难开局多在地牢、OSM 城市、苏格兰场，地牢类的图（上游的 152 张训练图与测试图同一个生成器）
# 多给一些，osmlike 占四分之一
FAMILY_WEIGHTS = {"dungeon_train": 0.2, "dungeon": 0.1, "osmlike": 0.25, "city": 0.1, "planar": 0.1, "rgg": 0.1,
                  "grid": 0.05, "smallworld": 0.05, "sparse": 0.05}
FOCUS_FROM = 6                                                   # 6 人起打标签、找漏洞都用缩小的博弈
OSM_EXITS = {"stubs": 0.8, "spread": 0.1, "uniform": 0.1}      # osmlike 图上出口的摆法
MAX_ROWS = {6: 8_000}                                          # 开局联合动作数的上限，其余人数 20,000


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=1) + "\n")


def _append(path: Path, row) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_rows(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def _init_worker() -> None:
    import warnings

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    warnings.simplefilter("ignore")


def _call(fn_name: str, task: Dict[str, Any]) -> Dict[str, Any]:
    """在子进程里跑一个任务；出错时把错误记下来，不让整个进程池停掉。"""
    import importlib

    mod, fn = fn_name.rsplit(".", 1)
    t0 = time.time()
    try:
        res = getattr(importlib.import_module(mod), fn)(task)
    except Exception as ex:
        res = {"error": f"{type(ex).__name__}: {ex}"[:400], "trace": traceback.format_exc()[-1500:], "out": None,
               "seconds": round(time.time() - t0, 2)}
    res["task_id"] = task["task_id"]
    return res


def _call_star(args):
    return _call(*args)


def run_pool(fn_name: str, tasks: List[Dict[str, Any]], manifest: Path, workers: int, log, what: str) -> List[Dict[str, Any]]:
    """多进程跑一批任务。manifest 里已有的任务跳过；每完成一个就追加一行。返回全部任务的结果（含以前跑完的）。"""
    import multiprocessing as mp

    done = {r["task_id"]: r for r in _read_rows(manifest)}
    todo = [t for t in tasks if t["task_id"] not in done]
    log(f"{what}：{len(tasks)} 个任务，已完成 {len(tasks) - len(todo)}，还要跑 {len(todo)}（{workers} 个进程）")
    if todo:
        t0, n, errors = time.time(), 0, 0
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, maxtasksperchild=25) as pool:
            for res in pool.imap_unordered(_call_star, [(fn_name, t) for t in todo], chunksize=1):
                _append(manifest, res)
                done[res["task_id"]] = res
                n += 1
                if res.get("error"):
                    errors += 1
                    if errors <= 5:
                        log(f"{what}：任务 {res['task_id']} 出错：{res['error']}\n{res.get('trace', '')}")
                    if errors >= 20 and errors * 2 > n:
                        raise RuntimeError(f"{what} 出错太多（{errors}/{n}），最近一次：{res['error']}")
                if n % max(1, len(todo) // 20) == 0 or n == len(todo):
                    log(f"{what}：{n}/{len(todo)}，出错 {errors}，已用 {(time.time() - t0) / 60:.1f} 分钟")
    return [done[t["task_id"]] for t in tasks]


# --------------------------------------------------------------------------- 各阶段
def stage_maps(out: Path, cfg, log) -> Path:
    """图库：先造 cfg["maps"] 张程序生成的图加上游的地牢训练图，再在后面接着加 cfg["osmlike"] 张 osmlike 图。"""
    from .maps import build_bank, extend_bank, summary

    path = out / "maps" / "bank.npz"
    if not path.is_file():
        t0 = time.time()
        base = out / "maps" / "bank_base.npz"
        if not base.is_file():
            counts = build_bank(base, cfg["maps"], seed=0, upstream=True)
            log(f"造图：{sum(counts.values())} 张（{counts}）")
        counts = extend_bank(base, path, {"osmlike": cfg["osmlike"]}, seed=1)
        log(f"造图：加 osmlike 后 {sum(counts.values())} 张（{counts}），{time.time() - t0:.0f} 秒")
        _write_json(out / "maps" / "summary.json", summary(path))
    return path


def _family_ids(names: List[str]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for i, nm in enumerate(names):
        out.setdefault(nm.split("/")[0], []).append(i)
    return out


def _pick_family_map(rng: random.Random, fam_ids: Dict[str, List[int]], weights: Dict[str, float]):
    """先按 weights 抽图的类别，再在这一类里随便抽一张：(图的编号, 出口摆法的比例)。图库里没有的类别不抽。"""
    from .maps import EXIT_STRATEGIES_V2

    fams = [f for f in weights if fam_ids.get(f)]
    fam = rng.choices(fams, [weights[f] for f in fams])[0]
    return rng.choice(fam_ids[fam]), (OSM_EXITS if fam == "osmlike" else EXIT_STRATEGIES_V2)


def _label_tasks(bank_path: Path, cfg, out_dir: Path) -> List[Dict[str, Any]]:
    """新打的标签：6 到 10 人，放开最近 cfg["focus"] 人求解；判不完的局面再放开 cfg["fallback_focus"] 人判一次（只取必守）；
    图按 FAMILY_WEIGHTS 抽。"""
    from .maps import MapBank

    bank = MapBank(bank_path)
    fam_ids = _family_ids(bank.names)
    rng = random.Random("labels/v4")
    ks, kw = list(K_WEIGHTS), list(K_WEIGHTS.values())
    tasks = []
    for i in range(cfg["label_tasks"]):
        k = rng.choices(ks, kw)[0]
        mode = rng.choices(["proof", "random"], [0.7, 0.3])[0]
        mid, ew = _pick_family_map(rng, fam_ids, FAMILY_WEIGHTS)
        tasks.append({"task_id": i, "bank": str(bank_path), "map_id": mid, "k": k,
                      "m": rng.randint(max(2, k - 1), min(20, 2 * k + 2)), "seed": rng.getrandbits(48),
                      "openings": 6 if mode != "random" else 40, "keep": cfg["label_keep"], "mode": mode,
                      "out": str(out_dir / f"t{i:05d}.npz"), "seconds": cfg["search_seconds"], "max_states": 300_000,
                      "budget": cfg["label_budget"], "focus": cfg["focus"], "fallback_focus": cfg["fallback_focus"],
                      "margin_floor": cfg["margin_floor"], "exit_weights": ew})
    return tasks


def stage_labels(out: Path, bank: Path, cfg, workers: int, log) -> Path:
    d = out / "labels" / "r0"
    res = run_pool("pursuit_net.labels.run_task", _label_tasks(bank, cfg, d), d / "manifest.jsonl", workers, log, "打标签")
    ok = [r for r in res if not r.get("error")]
    log(f"打标签：{sum(r.get('states', 0) for r in ok)} 个局面（必守 {sum(r.get('held', 0) for r in ok)}，"
        f"不必守 {sum(r.get('not_held', 0) + r.get('mixed', 0) + r.get('lost', 0) for r in ok)}"
        f"（其中分出要靠随机 {sum(r.get('mixed', 0) for r in ok)}、必逃 {sum(r.get('lost', 0) for r in ok)}），"
        f"必封 {sum(r.get('sealed', 0) for r in ok)}；缩小后守不住 {sum(r.get('focus_not_held', 0) for r in ok)}），"
        f"搜索超时 {sum(r.get('limit', 0) for r in ok)} 次；超时后放开 {cfg['fallback_focus']} 人再判 "
        f"{sum(r.get('fallback_searches', 0) for r in ok)} 次，判出必守 {sum(r.get('fallback_held', 0) for r in ok)} 次")
    return d


def stage_train(out: Path, name: str, label_dirs: List[Path], bank: Path, steps: int, init: Optional[Path], gpus: List[str],
                log, smoke: bool, mine_repeat: int = 1, lost_head: bool = False) -> Path:
    model = out / "train" / name / "model.pt"
    if model.is_file():
        log(f"训练 {name}：已有 {model}，跳过")
        return model
    args = ["--labels", ",".join(str(d) for d in label_dirs), "--bank", str(bank), "--out", str(model.parent),
            "--steps", str(steps), "--log-every", "50" if smoke else "200", "--eval-every", "100" if smoke else "2000"]
    if init is not None:
        args += ["--init", str(init), "--warmup", "100", "--lr", "3e-4"]
    if mine_repeat > 1:
        args += ["--mine-repeat", str(mine_repeat)]
    if lost_head:
        args += ["--lost-head"]
    if smoke:
        args += ["--batch", "64", "--workers", "2"]
    else:
        args += ["--batch", "256", "--workers", "12"]
    env = dict(os.environ)
    if gpus and gpus != ["cpu"]:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={len(gpus)}",
               "-m", "pursuit_net.train"] + args if len(gpus) > 1 else [sys.executable, "-m", "pursuit_net.train"] + args
    else:
        cmd = [sys.executable, "-m", "pursuit_net.train", "--device", "cpu"] + args
    log(f"训练 {name}：{' '.join(cmd[1:6])} …（日志 {model.parent / 'train.out'}）")
    model.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(model.parent / "train.out", "a", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not model.is_file():
        tail = (model.parent / "train.out").read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"训练 {name} 失败（退出码 {proc.returncode}）：\n{tail}")
    last = _read_rows(model.parent / "train_log.jsonl")[-1:] or [{}]
    log(f"训练 {name}：完成，{(time.time() - t0) / 60:.1f} 分钟；最后：{json.dumps(last[0], ensure_ascii=False)[:600]}")
    return model


def stage_mine(out: Path, r: int, bank: Path, model: Path, cfg, workers: int, log) -> Path:
    """找漏洞第 r 轮：2 到 10 人，网络按 check 出招，对它求最强逃逸者，沿逃脱路线找出第一个走错的局面打标签。
    6 人起用缩小的博弈（cfg["focus"]）判必守；开局判不完的也找（沿逃脱路线找判得出的走错局面），判不完时放开更少的人兜底。"""
    from .maps import MapBank

    d = out / "labels" / f"mine_r{r}"
    fam_ids = _family_ids(MapBank(bank).names)
    rng = random.Random(f"mine/{r}/v4")
    ks, kw = list(K_WEIGHTS_MINE), list(K_WEIGHTS_MINE.values())
    tasks = []
    for i in range(cfg["mine_tasks"]):
        k = rng.choices(ks, kw)[0]
        mid, ew = _pick_family_map(rng, fam_ids, FAMILY_WEIGHTS)
        task = {"task_id": i, "bank": str(bank), "map_id": mid, "k": k,
                "m": rng.randint(max(2, k - 1), min(20, 2 * k + 2)), "seed": rng.getrandbits(48),
                "openings": cfg["mine_openings"], "model": str(model), "out": str(d / f"t{i:05d}.npz"),
                "keep": cfg["mine_keep"], "seconds": cfg["search_seconds"], "max_states": 300_000,
                "budget": cfg["mine_budget"], "max_rows": MAX_ROWS.get(k, 20_000), "mode": "check", "exit_weights": ew,
                "split_lost": True, "mine_unknown": True, "path_seconds": cfg["path_seconds"],
                "fallback_focus": cfg["fallback_focus"], "margin_floor": cfg["margin_floor"]}
        if k >= FOCUS_FROM:
            task["focus"] = cfg["focus"]
        tasks.append(task)
    res = [x for x in run_pool("pursuit_net.mine.mine_task", tasks, d / "manifest.jsonl", workers, log, f"找漏洞第 {r} 轮")
           if not x.get("error")]
    held = sum(x.get("held_openings", 0) for x in res)
    esc = sum(x.get("held_escaped", 0) for x in res)
    summary = {"round": r, "model": str(model), "tasks": len(tasks), "openings": sum(x.get("openings", 0) for x in res),
               "certified": sum(x.get("certified", 0) for x in res), "not_held": sum(x.get("not_held", 0) for x in res),
               "held_openings": held, "held_escaped": esc, "mistake_rate": round(esc / held, 4) if held else None,
               "mistakes": sum(x.get("mistakes", 0) for x in res), "states": sum(x.get("states", 0) for x in res),
               "unknown": sum(x.get("unknown", 0) for x in res), "unknown_escaped": sum(x.get("unknown_escaped", 0) for x in res),
               "unknown_mistakes": sum(x.get("unknown_mistakes", 0) for x in res),
               "by_k": {str(k): {key: sum(x.get(key, 0) for x in res if x.get("k") == k)
                                 for key in ("held_openings", "held_escaped", "mistakes", "unknown", "unknown_escaped",
                                             "unknown_mistakes")} for k in sorted({x.get("k") for x in res})}}
    _write_json(d / "summary.json", summary)
    log(f"找漏洞第 {r} 轮：必守、开局没证书的 {held} 个开局里，最强逃逸者逃掉 {esc} 个（{summary['mistake_rate']}），"
        f"找到走错的局面 {summary['mistakes']} 个，标签 {summary['states']} 个；开局判不完的 {summary['unknown']} 个里逃掉 "
        f"{summary['unknown_escaped']} 个，从路线上找到走错的局面 {summary['unknown_mistakes']} 个")
    return d


def _code_digest() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "pursuit_net").glob("*.py")) + [ROOT / "epg" / "ceiling.py", ROOT / "epg" / "exploit.py",
                                                             ROOT / "pursuit_env" / "algorithms" / "voronoi_core.py"]:
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _host_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"python": platform.python_version(), "cpu_count": os.cpu_count()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        info["gpus"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except ImportError:
        info["torch"] = None
    return info


def _interrupt(signum, frame) -> None:
    raise KeyboardInterrupt


def _workers(args) -> int:
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    return args.workers or max(2, ncpu - 4)


def cmd_train(args) -> int:
    cfg = dict(SMOKE if args.smoke else FULL)
    if args.rounds is not None:
        cfg["rounds"] = args.rounds
    out = Path(args.out or (ROOT / "runs" / ("train_smoke" if args.smoke else "train")))
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "run.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")

    signal.signal(signal.SIGTERM, _interrupt)
    t_start = time.time()
    try:
        workers = _workers(args)
        gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
        init = Path(args.init) if args.init else None
        label_dirs = [Path(d) for d in args.labels.split(",") if d.strip()]
        _append(out / "run_info.jsonl", {"started": time.strftime("%Y-%m-%d %H:%M:%S"), **_host_info(), "workers": workers,
                                         "gpus_arg": gpus, "config": cfg, "init": args.init, "labels": args.labels,
                                         "code_sha256": _code_digest(), "smoke": args.smoke})
        log(f"开始：主进程 PID {os.getpid()}（kill {os.getpid()} 停下；再运行同一条命令会接着跑），{workers} 个 CPU 进程，卡 {gpus}；"
            + (f"从 {init} 接着训" if init else "从头训") + (f"，另用 {len(label_dirs)} 个标签目录" if label_dirs else ""))
        bank = stage_maps(out, cfg, log)
        label_dirs.append(stage_labels(out, bank, cfg, workers, log))
        model = stage_train(out, "r0", label_dirs, bank, cfg["train_steps"], init, gpus, log, args.smoke,
                            cfg["mine_repeat"], True)
        for r in range(1, cfg["rounds"] + 1):
            label_dirs.append(stage_mine(out, r, bank, model, cfg, workers, log))
            model = stage_train(out, f"r{r}", label_dirs, bank, cfg["mine_steps"], model, gpus, log, args.smoke,
                                cfg["mine_repeat"], True)
        log(f"完成，用时 {(time.time() - t_start) / 3600:.1f} 小时；最后一轮的权重 {model}")
        return 0
    except KeyboardInterrupt:
        log("已手动停止；再运行同一条命令会接着跑")
        return 130
    except Exception as ex:
        log("出错：" + "".join(traceback.format_exception(type(ex), ex, ex.__traceback__))[-2500:])
        return 2


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train", help="全流程")
    a.add_argument("--out", default="")
    a.add_argument("--init", default="", help="从这份权重接着训（例如 weights/omnipursuer.pt）；省略时从头训")
    a.add_argument("--labels", default="", help="另外一起拿来训练的标签目录，逗号分隔（以前跑出的 labels/ 下的目录）")
    a.add_argument("--smoke", action="store_true", help="试跑：每一步都跑一点")
    a.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="训练用哪几张卡；cpu 表示只用 CPU")
    a.add_argument("--workers", type=int, default=0, help="CPU 进程数（默认可用核数减 4）")
    a.add_argument("--rounds", type=int, default=None, help="找漏洞的轮数（默认 4，试跑 1）")
    a.set_defaults(func=cmd_train)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
