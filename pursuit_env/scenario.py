"""场景文件：把“地图 + 规则 + 角色 + 算法 + 种子”写成一个 JSON 文件。

有了场景文件，一次实验可以不写代码直接运行（``python -m pursuit_env run 场景.json``），
也方便把完整的实验配置交给别人复现。

格式::

    {
      "version": 1,
      "map": "maps/grid_7x7.json",          // 相对于场景文件所在目录的路径，或内嵌的地图对象
      "rules": {"max_steps": 50},            // 其余两项可省略
      "seed": 0,                             // 可省略
      "agents": [
        {"role": "pursuer", "start": 3, "capture_radius": 1, "policy": "greedy_pursuer"},
        {"role": "evader", "start_label": "a", "policy": "mypkg.mymod:MyEvader"},
        {"role": "evader"}                   // start 省略 = 随机初始位置；policy 省略 = 之后手动绑定
      ]
    }

``policy`` 可以是注册表里的名字（见 :data:`POLICIES`），也可以是 ``"模块:对象"`` 形式的导入路径。
同一个场景里名字相同的角色共用同一个算法对象，方便写团队算法。
"""

from __future__ import annotations

import importlib
import inspect
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

from . import policies as _builtin
from .algorithms.voronoi_game import VoronoiGamePursuers
from .engine import PursuitEnv
from .graph_map import GraphMap
from .types import Role, RuleConfig, ScenarioError

SCENARIO_VERSION = 1
PathLike = Union[str, Path]

# 名字 -> 工厂（无参可调用对象，返回一个算法）。无状态的函数直接返回自身。
POLICIES: Dict[str, Callable[[], Any]] = {
    "stay": lambda: _builtin.stay,
    "random_walk": _builtin.RandomWalk,
    "greedy_pursuer": lambda: _builtin.greedy_pursuer,
    "shortest_path_evader": lambda: _builtin.shortest_path_evader,
    "cautious_evader": lambda: _builtin.cautious_evader,
    "voronoi_game": VoronoiGamePursuers,        # 追捕方的团队算法，需要 numpy 和 scipy（pursuit_env/algorithms/）
}


def register_policy(name: str, factory: Callable[[], Any]) -> None:
    """把自己的算法注册到场景文件可用的名字表里。

    factory 是无参可调用对象，每个环境调用一次，返回算法对象。
    无状态的函数可以写成 ``register_policy("mine", lambda: my_policy)``；
    有状态的类直接传类本身：``register_policy("team", ExitGuardTeam)``。
    """
    if not isinstance(name, str) or not name or ":" in name:
        raise ScenarioError("算法名字必须是不含冒号的非空字符串")
    if not callable(factory):
        raise ScenarioError("factory 必须是可调用对象")
    POLICIES[name] = factory


def resolve_policy(spec: str) -> Any:
    """把场景文件里的 policy 字段变成算法对象。

    spec 是注册表里的名字，或 ``"模块:对象"``。后者指向类时会无参实例化，指向函数时直接使用。
    """
    if spec in POLICIES:
        return POLICIES[spec]()
    if ":" in spec:
        module_name, _, attr = spec.partition(":")
        try:
            target = getattr(importlib.import_module(module_name), attr)
        except (ImportError, AttributeError) as exc:
            raise ScenarioError(f"无法导入算法 {spec!r}：{exc}") from None
        return target() if inspect.isclass(target) else target
    known = "、".join(sorted(POLICIES))
    raise ScenarioError(f"未知的算法名 {spec!r}。可用的名字：{known}；或写成 \"模块:对象\"")


def _policy_name(policy: Any) -> Optional[str]:
    """反查内置算法的注册名；查不到返回 None。"""
    for name, factory in POLICIES.items():
        try:
            sample = factory()
        except Exception:   # 用户注册的工厂出错不应影响保存
            continue
        if sample is policy or (inspect.isclass(factory) and isinstance(policy, factory)):
            return name
    return None


def load_scenario(source: Union[PathLike, dict], *, base_dir: Optional[PathLike] = None) -> PursuitEnv:
    """读取场景，返回已配置好角色并绑定好算法的环境。

    source    场景文件路径，或已经解析好的字典
    base_dir  场景里的相对地图路径以它为基准；省略时取场景文件所在目录（字典则取当前目录）
    """
    if isinstance(source, dict):
        data = source
        base = Path(base_dir) if base_dir is not None else Path.cwd()
    else:
        path = Path(source)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ScenarioError(f"场景文件不是合法的 JSON：{exc}") from None
        base = Path(base_dir) if base_dir is not None else path.parent
    if not isinstance(data, dict):
        raise ScenarioError("场景数据必须是 JSON 对象")
    version = data.get("version", SCENARIO_VERSION)
    if version != SCENARIO_VERSION:
        raise ScenarioError(f"不支持的场景格式版本 {version!r}（当前为 {SCENARIO_VERSION}）")

    map_spec = data.get("map")
    if isinstance(map_spec, dict):
        graph = GraphMap.from_dict(map_spec)
    elif isinstance(map_spec, str):
        graph = GraphMap.load(base / map_spec)
    else:
        raise ScenarioError('场景缺少 "map"：应为地图文件路径或内嵌的地图对象')

    rules_spec = data.get("rules")
    if not isinstance(rules_spec, dict) or "max_steps" not in rules_spec:
        raise ScenarioError('场景缺少 "rules.max_steps"')
    unknown = set(rules_spec) - {"max_steps", "settle_on_reset", "on_illegal"}
    if unknown:
        raise ScenarioError(f"rules 里有无法识别的选项：{sorted(unknown)}")
    try:
        rules = RuleConfig(**rules_spec)
    except (TypeError, ValueError) as exc:
        raise ScenarioError(f"rules 不合法：{exc}") from None

    env = PursuitEnv(graph, rules, seed=data.get("seed"))
    agents = data.get("agents")
    if not isinstance(agents, list) or not agents:
        raise ScenarioError('场景缺少非空的 "agents" 列表')

    shared: Dict[str, Any] = {}   # 同名算法在一个环境里共用同一个对象
    for i, item in enumerate(agents):
        if not isinstance(item, dict) or "role" not in item:
            raise ScenarioError(f'第 {i} 个角色必须是含 "role" 的对象')
        try:
            role = Role(item["role"])
        except ValueError:
            raise ScenarioError(f'第 {i} 个角色的 role 只能是 "pursuer" 或 "evader"') from None
        start = item.get("start")
        if "start_label" in item:
            if start is not None:
                raise ScenarioError(f"第 {i} 个角色同时给了 start 和 start_label，只能二选一")
            start = graph.index_of(item["start_label"])
        agent_id = env.add_agent(role, start=start, capture_radius=item.get("capture_radius"),
                                 name=item.get("name", ""))
        spec = item.get("policy")
        if spec is not None:
            if not isinstance(spec, str):
                raise ScenarioError(f"第 {i} 个角色的 policy 必须是字符串")
            if spec not in shared:
                shared[spec] = resolve_policy(spec)
            env.bind(agent_id, shared[spec])
    return env


def scenario_dict(env: PursuitEnv, *, map_path: Optional[str] = None,
                  policies: Optional[Dict[int, str]] = None) -> dict:
    """把环境当前的配置写成场景字典。

    map_path  给出时场景只记录这个路径；省略时把地图整个内嵌进去
    policies  角色标识 -> policy 字段；省略的角色会尝试反查内置算法名，查不到则不写
    """
    policies = dict(policies or {})
    agents = []
    for spec in env.agents:
        entry: Dict[str, Any] = {"role": spec.role.value}
        if spec.start is not None:
            entry["start"] = spec.start
        if spec.role is Role.PURSUER:
            entry["capture_radius"] = spec.capture_radius
        if spec.name:
            entry["name"] = spec.name
        name = policies.get(spec.id)
        if name is None and env.policy_of(spec.id) is not None:
            name = _policy_name(env.policy_of(spec.id))
        if name is not None:
            entry["policy"] = name
        agents.append(entry)
    data: Dict[str, Any] = {
        "version": SCENARIO_VERSION,
        "map": map_path if map_path is not None else env.graph.to_dict(),
        "rules": env.rules.to_dict(),
        "agents": agents,
    }
    if env.seed is not None:
        data["seed"] = env.seed
    return data


def save_scenario(env: PursuitEnv, path: PathLike, *, map_path: Optional[str] = None,
                  policies: Optional[Dict[int, str]] = None) -> None:
    """把环境当前的配置保存为场景文件。参数含义同 :func:`scenario_dict`。"""
    data = scenario_dict(env, map_path=map_path, policies=policies)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
