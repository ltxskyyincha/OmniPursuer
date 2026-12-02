"""逐步记录、导出与文本回放。

记录头部保存地图、角色配置、规则配置和种子，足以完整重放一次实验。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO, Union

from .graph_map import GraphMap
from .types import CaptureEvent, CaptureMethod, EscapeEvent, Result, event_from_dict
from .view import ReadOnlySequence, StepRecord

RECORD_VERSION = 1
PathLike = Union[str, Path]


class Recorder:
    """一局实验的记录。由引擎创建和写入；使用者只读。"""

    def __init__(self, header: Dict[str, Any]) -> None:
        self._header = dict(header)
        self._steps: List[StepRecord] = []
        self._result: Optional[Result] = None

    # -- 引擎写入 ----------------------------------------------------------- #
    def _add(self, record: StepRecord) -> None:
        self._steps.append(record)

    def _finish(self, result: Result) -> None:
        self._result = result

    def _history_view(self) -> ReadOnlySequence:
        return ReadOnlySequence(self._steps)

    # -- 只读访问 ----------------------------------------------------------- #
    @property
    def header(self) -> Dict[str, Any]:
        return dict(self._header)

    @property
    def steps(self) -> ReadOnlySequence:
        """所有步的记录；steps[0] 是初始状态。"""
        return ReadOnlySequence(self._steps)

    @property
    def result(self) -> Optional[Result]:
        return self._result

    def __len__(self) -> int:
        return len(self._steps)

    def graph(self) -> GraphMap:
        """用记录头部保存的地图数据重建地图对象。"""
        return GraphMap.from_dict(self._header["map"])

    # -- 读回 --------------------------------------------------------------- #
    @classmethod
    def from_dict(cls, data: dict) -> "Recorder":
        """从 to_dict() / export() 的结果重建记录，用于回放和绘图。"""
        version = data.get("record_version", RECORD_VERSION)
        if version != RECORD_VERSION:
            raise ValueError(f"不支持的记录版本 {version!r}（当前为 {RECORD_VERSION}）")
        header = {k: data[k] for k in ("map", "agents", "rules", "seed")}
        recorder = cls(header)
        for item in data["steps"]:
            recorder._add(StepRecord(
                step=int(item["step"]),
                positions={int(k): v for k, v in item["positions"].items()},
                actions={int(k): int(v) for k, v in item["actions"].items()},
                events=tuple(event_from_dict(e) for e in item["events"]),
                notes=tuple(item.get("notes", ())),
            ))
        if data.get("result"):
            recorder._finish(Result.from_dict(data["result"]))
        return recorder

    @classmethod
    def load(cls, path: PathLike) -> "Recorder":
        """读取 export() 导出的 JSON 文件。"""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # -- 导出 --------------------------------------------------------------- #
    def to_dict(self) -> dict:
        return {
            "record_version": RECORD_VERSION,
            **self._header,
            "steps": [s.to_dict() for s in self._steps],
            "result": self._result.to_dict() if self._result else None,
        }

    def export(self, path: PathLike) -> None:
        """导出为 JSON 文件。"""
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    # -- 文本回放 ----------------------------------------------------------- #
    def replay(self, file: Optional[TextIO] = None) -> None:
        """把整局过程逐步打印出来。"""
        out = file if file is not None else sys.stdout
        agents = self._header.get("agents", [])
        roles = {a["id"]: a["role"] for a in agents}
        for rec in self._steps:
            parts = []
            for aid in sorted(rec.positions):
                tag = "P" if roles.get(aid) == "pursuer" else "E"
                node = rec.positions[aid]
                parts.append(f"{tag}{aid}@{'-' if node is None else node}")
            print(f"t={rec.step:<3d} " + "  ".join(parts), file=out)
            for ev in rec.events:
                print("      " + describe_event(ev), file=out)
            for note in rec.notes:
                print("      [告警] " + note, file=out)
        if self._result is not None:
            print(self._result.summary(), file=out)


def describe_event(event: Any) -> str:
    """把事件写成一行中文说明。"""
    if isinstance(event, CaptureEvent):
        how = "范围" if event.method is CaptureMethod.RANGE else "对穿"
        return (f"抓捕：逃逸者 {event.evader} 在节点 {event.node} 被捕"
                f"（{how}，追捕者 {list(event.pursuers)}）")
    if isinstance(event, EscapeEvent):
        return f"逃脱：逃逸者 {event.evader} 从出口 {event.node} 逃脱"
    return repr(event)


def load_record(path: PathLike) -> dict:
    """读取 :meth:`Recorder.export` 导出的 JSON 记录，返回字典。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))
