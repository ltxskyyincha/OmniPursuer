"""pursuit_env：图上追逃运行环境。

环境独立于算法：算法只通过只读快照读取状态，只通过动作编号改变状态。
"""

from .engine import PursuitEnv
from .experiment import BatchSummary, run_batch, summarize
from .graph_map import GraphMap, inspect_map_data, split_components
from .policies import (
    RandomWalk,
    cautious_evader,
    greedy_pursuer,
    shortest_path_evader,
    stay,
)
from .recorder import Recorder, describe_event, load_record
from .rules import check_termination, settle
from .scenario import (
    POLICIES,
    load_scenario,
    register_policy,
    resolve_policy,
    save_scenario,
    scenario_dict,
)
from .types import (
    AgentSpec,
    CaptureEvent,
    CaptureMethod,
    EscapeEvent,
    EvaderOutcome,
    EvaderStatus,
    IllegalActionError,
    IllegalActionWarning,
    MapError,
    PolicyError,
    PursuitEnvError,
    Result,
    Role,
    RuleConfig,
    ScenarioError,
    ScenarioWarning,
    TerminationReason,
)
from .view import AgentInfo, StepRecord, WorldView

__version__ = "0.3.1"

__all__ = [
    "PursuitEnv", "GraphMap", "split_components", "inspect_map_data",
    "load_scenario", "save_scenario", "scenario_dict", "register_policy", "resolve_policy", "POLICIES",
    "run_batch", "summarize", "BatchSummary",
    "RuleConfig", "Role", "EvaderStatus", "CaptureMethod", "TerminationReason",
    "AgentSpec", "AgentInfo", "WorldView", "StepRecord",
    "CaptureEvent", "EscapeEvent", "EvaderOutcome", "Result",
    "Recorder", "describe_event", "load_record",
    "settle", "check_termination",
    "stay", "RandomWalk", "greedy_pursuer", "shortest_path_evader", "cautious_evader",
    "PursuitEnvError", "MapError", "ScenarioError", "IllegalActionError", "PolicyError",
    "IllegalActionWarning", "ScenarioWarning",
    "__version__",
]
