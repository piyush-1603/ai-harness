"""Orchestrator module for Track A.

Manages the core autonomous coding loop, coordinating:
- TaskSpec issue definition
- MemoryManager and ContextBuilder (Track B)
- ModelAdapter querying and decision parsing (Track A)
- ToolEngine execution (Track C)
- Recovery and escalation mechanisms (Track A)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
import json
import logging
import os
import posixpath
import re
import time
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from src.common.types import (
    AgentStatus,
    FailureClassification,
    ScratchpadState,
    TaskSpec,
    TelemetryReport,
    ToolCall,
    ToolName,
    ToolResult,
    VerificationReport,
    VerificationResult,
    VerificationStatus,
)
from src.context.budget import DEFAULT_CHARS_PER_TOKEN, ContextBudgeter
from src.context.builder import ContextBuilder
from src.context.bundle import ContextBundle
from src.context.config import ContextConfig
from src.context.policy import AdaptiveContextPolicy
from src.context.scanner import RepositoryIndex, RepositoryScanner
from src.memory.adapters import (
    attempt_from_tool_result,
    failure_from_verification_report,
    observation_from_tool_result,
    verification_from_report,
)
from src.memory.manager import MemoryManager
from src.memory.models import (
    Attempt,
    Failure,
    Observation,
    Phase,
    TaskState,
    TaskStatus,
)
from src.orchestrator.model_adapter import (
    ModelAdapter,
    ModelAPIError,
    ModelCompletion,
    ModelParseError,
)
from src.orchestrator.prompting import PromptBuilder
from src.orchestrator.recovery import RecoveryDecision, RecoveryManager
from src.tools.file_ops import truncate_output
from src.tools.registry import ToolEngine
from src.tools.schema import describe_tools
from src.tools.shell_ops import git_reset_hard
from src.verification.verifier import VerificationEngine

logger = logging.getLogger(__name__)


LOOP_WARN_TURNS = 4
LOOP_STOP_TURNS = 8


@dataclass
class Turn:
    """One executed tool call. message is the provider's own reply when it used native tool calling."""

    call: ToolCall
    result: ToolResult
    message: Optional[dict[str, Any]] = None

    @property
    def key(self) -> str:
        return f"{self.call.tool_name.value}({json.dumps(self.call.tool_args, sort_keys=True)})"

    @property
    def text(self) -> str:
        r = self.result
        body = "\n".join(part for part in (r.error, r.output) if part)
        return body if r.success else f"FAILED (exit code {r.exit_code})\n{body}"

    def to_messages(self, text: str) -> list[dict[str, Any]]:
        if self.message:
            calls = [c for c in self.message["tool_calls"] if isinstance(c, dict)]
            chosen = next((c for c in calls if c.get("id") == self.call.call_id), calls[0]) | {"id": self.call.call_id}
            return [
                {**self.message, "role": "assistant", "tool_calls": [chosen]},
                {"role": "tool", "tool_call_id": self.call.call_id, "content": text},
            ]
        call = json.dumps({"tool_name": self.call.tool_name.value, "tool_args": self.call.tool_args})
        return [{"role": "assistant", "content": call}, {"role": "user", "content": f"TOOL RESULT:\n{text}"}]


def repeating_turns(signatures: list[str], window: int) -> bool:
    """True when the last `window` turns only repeat one or two identical call-and-result pairs."""
    recent = signatures[-window:]
    distinct = set(recent)
    return len(recent) == window and len(distinct) <= 2 and all(recent.count(s) > 1 for s in distinct)


class OrchestratorConfig(BaseModel):
    step_limit: int = 8
    cost_limit: float = Field(default_factory=lambda: float(os.environ.get("HARNESS_COST_LIMIT") or 3.0))
    input_cost_per_m: float = Field(default_factory=lambda: float(os.environ.get("AI_INPUT_COST_PER_M") or 0.15))
    output_cost_per_m: float = Field(default_factory=lambda: float(os.environ.get("AI_OUTPUT_COST_PER_M") or 0.60))
    max_recoveries: int = 5
    system_template: str = ""
    instance_template: str = ""


# ---------------------------------------------------------------------------
# State machine for legacy stub compatibility
# ---------------------------------------------------------------------------

class State(Enum):
    EXPLORING = auto()
    EDITING = auto()
    TESTING = auto()
    DONE = auto()
    ESCALATE = auto()


class _LegacyContext:
    """Internal context fallback for legacy test harness backward compatibility."""

    def __init__(self) -> None:
        self._state = ScratchpadState()

    def get_scratchpad(self) -> ScratchpadState:
        return self._state

    def update_scratchpad(
        self, hypothesis: Optional[str] = None, attempt: Optional[str] = None
    ) -> None:
        if hypothesis:
            self._state.hypothesis = hypothesis
        if attempt:
            self._state.attempt_history.append(attempt)


class Orchestrator:
    def __init__(
        self,
        context=None,
        tool_engine=None,
        verifier=None,
        model=None,
        tools=None,
        model_adapter=None,
        memory_manager=None,
        context_builder=None,
        recovery_manager=None,
        config: OrchestratorConfig = None,
    ):
        """
        context: object implementing get_scratchpad() / update_scratchpad()
        tools: object implementing explore(), edit(), verify() (legacy)
        tool_engine: object implementing execute(ToolCall)
        verifier: object implementing verify() -> VerificationResult
        model: object implementing decide(prompt) -> Union[ToolCall, ModelCompletion]
        config: OrchestratorConfig holding step_limit, cost_limit, templates
        """
        self.context = context
        self.verifier = verifier if verifier is not None else VerificationEngine()
        self.model = model
        self.tools = tools
        self.config = config or OrchestratorConfig()

        self._is_legacy_stub = (
            (verifier is not None and model is not None)
            or (tools is not None and hasattr(tools, "explore"))
            or (self.context is not None and model_adapter is None and (verifier is not None or tools is not None))
        )

        # ModelAdapter
        self.model_adapter = model_adapter or (model if isinstance(model, ModelAdapter) else ModelAdapter())

        # ToolEngine resolution
        if tool_engine is not None and hasattr(tool_engine, "execute"):
            self.tool_engine = tool_engine
        elif tools is not None and hasattr(tools, "execute"):
            self.tool_engine = tools
        elif tools is not None:
            # Fallback to tools for legacy tests that pass StubToolEngine
            self.tool_engine = tools
        else:
            workspace_dir = os.environ.get("HARNESS_WORKSPACE_DIR", ".")
            self.tool_engine = ToolEngine(workspace_dir=workspace_dir)

        # Memory and Context systems
        self.memory_manager = memory_manager or MemoryManager()
        self.context_builder = context_builder or ContextBuilder()
        self.context_policy = AdaptiveContextPolicy()
        self.context_budgeter = ContextBudgeter()

        # Legacy and state tracking
        self.state = State.EXPLORING
        self.n_calls = 0
        self.cost = 0.0
        self.last_error: Optional[str] = None
        self.recovery_manager = recovery_manager or RecoveryManager()

        kwargs = {}
        if self.config.system_template:
            kwargs["system_template"] = self.config.system_template
        if self.config.instance_template:
            kwargs["instance_template"] = self.config.instance_template
        self.prompt_builder = PromptBuilder(**kwargs)

    def run(self, task: Union[TaskSpec, str]) -> dict:
        """Drive the orchestrator loop for an issue. Returns a report dict."""
        if self._is_legacy_stub:
            issue_str = task.issue_description if isinstance(task, TaskSpec) else str(task)
            return self._run_legacy(issue_str)

        return self._run_real_loop(task)

    def _run_real_loop(self, task: Union[TaskSpec, str]) -> dict:
        if isinstance(task, TaskSpec):
            task_spec = task
        else:
            task_spec = TaskSpec(
                issue_id="task-1",
                issue_description=str(task),
                workspace_dir=os.environ.get("HARNESS_WORKSPACE_DIR", "."),
            )

        self.memory_manager.initialize_task(
            task_id=task_spec.issue_id,
            task=task_spec.issue_description,
        )
        self.memory_manager.set_hypothesis(f"Investigating: {task_spec.issue_description}")
        self.memory_manager.set_phase(Phase.PLAN)

        scanner = RepositoryScanner()
        repo_index = scanner.scan(task_spec.workspace_dir)
        if hasattr(self.verifier, "begin"):
            self.verifier.begin(task_spec.workspace_dir)

        step_count = 0
        max_steps = self.config.step_limit
        max_recoveries = getattr(self.config, "max_recoveries", 5)
        if "HARNESS_MAX_RECOVERIES" in os.environ:
            try:
                max_recoveries = int(os.environ["HARNESS_MAX_RECOVERIES"])
            except ValueError:
                pass
        recovery_count = 0

        history: list[Turn] = []
        signatures: list[str] = []
        invalid_reply: Optional[str] = None
        last_verification_failure: Optional[dict[str, Any]] = None
        latest_verification_report: Optional[VerificationReport] = None
        latest_verification_error: Optional[str] = None
        start_time = time.perf_counter()

        tool_call_counts: Dict[str, int] = {}
        files_inspected: List[str] = []
        files_modified: List[str] = []
        prompt_tokens_accum = 0
        completion_tokens_accum = 0

        while step_count < max_steps:
            over_budget = self.cost >= self.config.cost_limit
            if over_budget or repeating_turns(signatures, LOOP_STOP_TURNS):
                self.memory_manager.set_status(TaskStatus.BLOCKED)
                return self._make_report(
                    status="blocked_cost_cap" if over_budget else "failed",
                    failure_classification=None if over_budget else FailureClassification.LOOP_DETECTED,
                    step_count=step_count,
                    task_spec=task_spec,
                    last_error=(
                        f"Reached cost limit (${self.config.cost_limit:.2f})"
                        if over_budget
                        else f"Stopped after {LOOP_STOP_TURNS} turns repeating the same actions with the same results"
                    ),
                    verified=False,
                    verification_report=latest_verification_report,
                    verification_error=latest_verification_error,
                    start_time=start_time,
                    tool_call_counts=tool_call_counts,
                    files_inspected=files_inspected,
                    files_modified=files_modified,
                    prompt_tokens=prompt_tokens_accum,
                    completion_tokens=completion_tokens_accum,
                    recovery_attempts=recovery_count,
                )
            step_count += 1
            self.n_calls = step_count
            self.memory_manager.increment_iteration()

            # 1. Build context from MemoryManager and accumulated interaction state
            profile = self.context_policy.evaluate(self.memory_manager, repo_index=repo_index)
            budget_result = self.context_budgeter.fit(
                state=self.memory_manager,
                config=profile,
                repository_index=repo_index,
            )
            messages = self._build_messages(
                task_spec=task_spec,
                context_text=budget_result.text,
                history=history,
                max_history_chars=(budget_result.max_tokens - budget_result.estimated_tokens_after) * DEFAULT_CHARS_PER_TOKEN,
                verification_failure=last_verification_failure,
                invalid_reply=invalid_reply,
                looping=repeating_turns(signatures, LOOP_WARN_TURNS),
            )

            # 2. Query model and parse decision
            try:
                decision = self.model_adapter.decide(messages)
            except ModelAPIError as e:
                is_rate_limit = (
                    getattr(e, "is_rate_limit", False)
                    or "429" in str(e)
                    or "rate limit" in str(e).lower()
                )
                if is_rate_limit:
                    self.last_error = str(e)
                    self.memory_manager.record_observation(
                        Observation(
                            type="error",
                            source="model_adapter",
                            summary=f"ModelAPIError: {e}",
                        )
                    )
                    self.memory_manager.add_failure(
                        Failure(
                            error_signature=FailureClassification.RATE_LIMIT.value,
                            summary=str(e),
                            action="model_call",
                        )
                    )
                    self.memory_manager.set_status(TaskStatus.FAILED)
                    self.memory_manager.set_current_errors([str(e)])
                    return self._make_report(
                        status="error",
                        step_count=step_count,
                        task_spec=task_spec,
                        last_error=self.last_error,
                        verified=False,
                        verification_report=latest_verification_report,
                        verification_error=latest_verification_error,
                        failure_classification=FailureClassification.RATE_LIMIT,
                        start_time=start_time,
                        tool_call_counts=tool_call_counts,
                        files_inspected=files_inspected,
                        files_modified=files_modified,
                        prompt_tokens=prompt_tokens_accum,
                        completion_tokens=completion_tokens_accum,
                        recovery_attempts=recovery_count,
                    )

                # If mock responses are exhausted during recovery, terminate cleanly as failed
                if (
                    latest_verification_report is not None
                    and not latest_verification_report.is_verified
                    and "Mock responses exhausted" in str(e)
                ):
                    return self._make_report(
                        status="failed",
                        step_count=step_count,
                        task_spec=task_spec,
                        last_error=self.last_error,
                        verified=False,
                        verification_report=latest_verification_report,
                        verification_error=latest_verification_error,
                        start_time=start_time,
                        tool_call_counts=tool_call_counts,
                        files_inspected=files_inspected,
                        files_modified=files_modified,
                        prompt_tokens=prompt_tokens_accum,
                        completion_tokens=completion_tokens_accum,
                        recovery_attempts=recovery_count,
                    )
                self.last_error = str(e)
                self.memory_manager.record_observation(
                    Observation(
                        type="error",
                        source="model_adapter",
                        summary=f"ModelAPIError: {e}",
                    )
                )
                return self._make_report(
                    status="error",
                    step_count=step_count,
                    task_spec=task_spec,
                    last_error=self.last_error,
                    start_time=start_time,
                    tool_call_counts=tool_call_counts,
                    files_inspected=files_inspected,
                    files_modified=files_modified,
                    prompt_tokens=prompt_tokens_accum,
                    completion_tokens=completion_tokens_accum,
                    recovery_attempts=recovery_count,
                )
            except ModelParseError as e:
                p_tok, c_tok = self._record_usage()
                prompt_tokens_accum += p_tok
                completion_tokens_accum += c_tok
                self.last_error = str(e)
                self.memory_manager.record_observation(
                    Observation(
                        type="error",
                        source="model_parser",
                        summary=f"ModelParseError: {e}",
                    )
                )
                # Malformed model response: NEVER execute a tool!
                invalid_reply = (
                    f"ModelParseError: {e}\nMake one tool call, or reply with exactly one JSON object: "
                    '{"tool_name": "<name>", "tool_args": {...}}'
                )
                signatures.append(invalid_reply)
                continue
            invalid_reply = None

            # Record token usage and cost
            p_tok, c_tok = self._record_usage()
            prompt_tokens_accum += p_tok
            completion_tokens_accum += c_tok

            # 3. Handle Decision: ModelCompletion vs ToolCall
            if isinstance(decision, ModelCompletion):
                self.memory_manager.record_observation(
                    Observation(
                        type="completion",
                        source="model",
                        summary=f"Model completion: {decision.message}",
                    )
                )
                self.memory_manager.set_phase(Phase.VERIFY)

                # Independent verification before declaring task completion
                verification_report: Optional[VerificationReport] = None
                verification_error: Optional[str] = None
                try:
                    if self.verifier is not None:
                        verification_report = self.verifier.verify(
                            workspace_dir=task_spec.workspace_dir,
                            test_command=task_spec.test_command,
                        )
                except Exception as e:
                    logger.error(f"VerificationEngine raised exception: {e}", exc_info=True)
                    verification_error = f"Verification raised unexpected exception: {e}"
                    verification_report = VerificationReport(
                        status=VerificationStatus.FAILED,
                        is_verified=False,
                        tests_passed=False,
                        test_command=task_spec.test_command or "",
                        test_output="",
                        files_modified=[],
                        git_diff="",
                        failure_classification=FailureClassification.UNKNOWN_ERROR,
                        syntax_valid=False,
                        summary=f"Verification raised unexpected exception: {e}",
                    )

                is_verified = bool(verification_report and verification_report.is_verified)
                latest_verification_report = verification_report
                latest_verification_error = verification_error

                # Record verification into MemoryManager via typed adapters
                if verification_report is not None:
                    v_res = verification_from_report(verification_report)
                    self.memory_manager.set_verification(v_res)
                    if verification_report.status == VerificationStatus.UNTESTED:
                        self.memory_manager.set_current_errors([])
                        self.memory_manager.set_status(TaskStatus.DONE)
                        return self._make_report(
                            status="completed",
                            step_count=step_count,
                            task_spec=task_spec,
                            completion_message=decision.message,
                            verified=False,
                            verification_report=verification_report,
                            start_time=start_time,
                            tool_call_counts=tool_call_counts,
                            files_inspected=files_inspected,
                            files_modified=files_modified,
                            prompt_tokens=prompt_tokens_accum,
                            completion_tokens=completion_tokens_accum,
                            recovery_attempts=recovery_count,
                        )
                    fail = failure_from_verification_report(verification_report)
                    if fail is not None:
                        self.memory_manager.add_failure(fail)
                        if verification_report.failure_classification:
                            self.memory_manager.set_current_errors([verification_report.failure_classification.value])
                        elif verification_report.summary:
                            self.memory_manager.set_current_errors([verification_report.summary])
                        self.memory_manager.record_observation(
                            Observation(
                                type="verification_failure",
                                source="verification_engine",
                                summary=verification_report.summary,
                                raw_output=verification_report.test_output,
                                files=verification_report.files_modified,
                            )
                        )
                    else:
                        self.memory_manager.record_observation(
                            Observation(
                                type="verification_success",
                                source="verification_engine",
                                summary=verification_report.summary,
                                raw_output=verification_report.test_output,
                                files=verification_report.files_modified,
                            )
                        )

                if is_verified:
                    self.memory_manager.set_current_errors([])
                    self.memory_manager.set_status(TaskStatus.DONE)
                    last_verification_failure = None
                    return self._make_report(
                        status="completed",
                        step_count=step_count,
                        task_spec=task_spec,
                        completion_message=decision.message,
                        last_error=self.last_error,
                        verified=True,
                        verification_report=verification_report,
                        verification_error=verification_error,
                        start_time=start_time,
                        tool_call_counts=tool_call_counts,
                        files_inspected=files_inspected,
                        files_modified=files_modified,
                        prompt_tokens=prompt_tokens_accum,
                        completion_tokens=completion_tokens_accum,
                        recovery_attempts=recovery_count,
                    )

                # Verification failed -> Recovery analysis
                self.memory_manager.set_phase(Phase.RECOVER)

                failing_items = getattr(verification_report, "failing_tests", [])
                raw_error = (
                    (verification_report.test_output or verification_report.summary)
                    if verification_report
                    else (verification_error or "Verification failed")
                )
                advice = self.recovery_manager.analyze_failure(failing_items, raw_error)

                # Check escalation or recovery bounds
                if advice.decision == RecoveryDecision.ESCALATE or recovery_count >= max_recoveries:
                    return self._make_report(
                        status="failed",
                        step_count=step_count,
                        task_spec=task_spec,
                        completion_message=decision.message,
                        last_error=self.last_error or (
                            f"Recovery escalated: {advice.hint}"
                            if advice.decision == RecoveryDecision.ESCALATE
                            else f"Exhausted maximum recovery attempts ({max_recoveries})"
                        ),
                        verified=False,
                        verification_report=verification_report,
                        verification_error=verification_error,
                        start_time=start_time,
                        tool_call_counts=tool_call_counts,
                        files_inspected=files_inspected,
                        files_modified=files_modified,
                        prompt_tokens=prompt_tokens_accum,
                        completion_tokens=completion_tokens_accum,
                        recovery_attempts=recovery_count,
                    )

                # Recovery allowed: RETRY_EDIT or FORCE_EXPLORE
                recovery_count += 1
                self.memory_manager.record_attempt(
                    Attempt(
                        id=f"recovery_{recovery_count}",
                        action=f"verification_recovery({advice.decision.name}): {advice.hint}",
                        success=False,
                        result=verification_report.summary if verification_report else (verification_error or "Verification failed"),
                        files_touched=list(verification_report.files_modified if verification_report else []),
                        iteration=step_count,
                    )
                )
                if hasattr(self.context, "update_scratchpad"):
                    self.context.update_scratchpad(
                        attempt=f"verification failed: {verification_report.summary if verification_report else (verification_error or 'failed')}",
                        hypothesis=advice.hint if advice.decision == RecoveryDecision.FORCE_EXPLORE else None,
                    )

                v_status = (
                    verification_report.status.value
                    if verification_report and hasattr(verification_report.status, "value")
                    else (str(verification_report.status) if verification_report else "FAILED")
                )
                f_class = (
                    verification_report.failure_classification.value
                    if verification_report and verification_report.failure_classification
                    else "UNKNOWN"
                )
                t_cmd = verification_report.test_command if verification_report else (task_spec.test_command or "")
                t_out = verification_report.test_output if verification_report else (verification_error or "")
                v_sum = verification_report.summary if verification_report else (verification_error or "Verification failed")

                last_verification_failure = {
                    "status": v_status,
                    "failure_classification": f_class,
                    "test_command": t_cmd,
                    "test_output": t_out,
                    "summary": v_sum,
                    "recovery_hint": advice.hint,
                    "decision": advice.decision.name,
                }
                continue

            elif isinstance(decision, ToolCall):
                self.memory_manager.set_phase(Phase.EXECUTE)
                call_name = decision.tool_name.value
                tool_call_counts[call_name] = tool_call_counts.get(call_name, 0) + 1

                # Execute through canonical ToolEngine
                if decision.tool_name == ToolName.RUN_TESTS and task_spec.test_command and not decision.tool_args.get("test_command"):
                    decision.tool_args = {**decision.tool_args, "test_command": task_spec.test_command}
                if decision.tool_name == ToolName.SET_PLAN:
                    tool_result = self._set_plan(decision.tool_args.get("steps"))
                else:
                    tool_result = self.tool_engine.execute(decision)
                turn = Turn(decision, tool_result, getattr(self.model_adapter, "last_message", None))
                history.append(turn)
                signatures.append(f"{turn.key}{re.sub(r'[0-9]+[.][0-9]+', '', turn.text)}")
                if decision.tool_name == ToolName.RUN_BASH or (
                    tool_result.success and decision.tool_name in (ToolName.EDIT_FILE, ToolName.WRITE_FILE)
                ):
                    repo_index = scanner.scan(task_spec.workspace_dir)

                # Track inspected/modified paths
                arg_path = decision.tool_args.get("path")
                if arg_path and isinstance(arg_path, str):
                    if decision.tool_name in (
                        ToolName.READ_FILE,
                        ToolName.LIST_DIRECTORY,
                        ToolName.GREP_SEARCH,
                    ):
                        if arg_path not in files_inspected:
                            files_inspected.append(arg_path)
                            self.memory_manager.add_relevant_file(arg_path)
                    elif decision.tool_name in (
                        ToolName.WRITE_FILE,
                        ToolName.EDIT_FILE,
                    ):
                        if arg_path not in files_modified:
                            files_modified.append(arg_path)
                            self.memory_manager.add_touched_file(arg_path)
                            if hasattr(self.context, "get_scratchpad"):
                                sp = self.context.get_scratchpad()
                                if hasattr(sp, "files_touched") and arg_path not in sp.files_touched:
                                    sp.files_touched.append(arg_path)

                # Record observation using I1 adapter
                obs = observation_from_tool_result(
                    tool_result,
                    files=[arg_path] if arg_path else [],
                )
                self.memory_manager.record_observation(obs)

                # Record attempt using I1 adapter
                action_str = f"{decision.tool_name.value}({json.dumps({k: truncate_output(v, 200) if isinstance(v, str) else v for k, v in decision.tool_args.items()}, sort_keys=True)})"
                attempt = attempt_from_tool_result(
                    tool_result,
                    attempt_id=f"step_{step_count}",
                    action=action_str,
                    files_touched=[arg_path] if decision.tool_name in (ToolName.EDIT_FILE, ToolName.WRITE_FILE) and arg_path else [],
                    iteration=step_count,
                )
                self.memory_manager.record_attempt(attempt)
                self.memory_manager.record_tool_call()

                if not tool_result.success:
                    self.last_error = tool_result.error or f"Tool {decision.tool_name.value} failed"
                    output_summary = (tool_result.output or tool_result.error or "")[:300]
                    self.memory_manager.add_failure(
                        Failure(
                            error_signature=f"{decision.tool_name.value}:{tool_result.error or 'failed'}",
                            summary=f"Tool {decision.tool_name.value} failed: {tool_result.error or output_summary}",
                            action=decision.tool_name.value,
                            files=[arg_path] if arg_path else [],
                        )
                    )

        # Exceeded step limit without completion
        self.state = State.ESCALATE
        self.memory_manager.set_status(TaskStatus.BLOCKED)
        return self._make_report(
            status="blocked_step_cap",
            step_count=step_count,
            task_spec=task_spec,
            last_error=self.last_error or "Exceeded HARNESS_MAX_STEPS limit",
            verified=False,
            verification_report=latest_verification_report,
            verification_error=latest_verification_error,
            start_time=start_time,
            tool_call_counts=tool_call_counts,
            files_inspected=files_inspected,
            files_modified=files_modified,
            prompt_tokens=prompt_tokens_accum,
            completion_tokens=completion_tokens_accum,
            recovery_attempts=recovery_count,
        )

    def _record_usage(self) -> tuple[int, int]:
        """Adds the latest call's tokens to memory and cost, returning (prompt, completion)."""
        usage = getattr(self.model_adapter, "last_token_usage", {})
        p_tok, c_tok = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        self.memory_manager.record_model_call(input_tokens=p_tok, output_tokens=c_tok)
        self.cost += (p_tok * self.config.input_cost_per_m + c_tok * self.config.output_cost_per_m) / 1_000_000
        return p_tok, c_tok

    def _set_plan(self, steps: Any) -> ToolResult:
        if not isinstance(steps, list) or not steps or not all(isinstance(s, str) and s.strip() for s in steps):
            return ToolResult(ToolName.SET_PLAN, success=False, exit_code=1, error="'steps' must be a non-empty list of strings.")
        self.memory_manager.set_plan(steps)
        return ToolResult(ToolName.SET_PLAN, output=f"Plan recorded ({len(steps)} steps).")

    @staticmethod
    def _history_messages(history: list[Turn], max_chars: int) -> tuple[list[dict[str, Any]], int]:
        """Returns the newest turns that fit in max_chars, oldest first, and how many were left out.

        The latest turn is always included.
        """
        kept: list[list[dict[str, Any]]] = []
        seen: set[str] = set()
        edited: set[str] = set()
        for turn in reversed(history):
            call, text = turn.call, turn.text
            path = posixpath.normpath(str(call.tool_args.get("path", ".")))
            if turn.key in seen:
                text = "[Superseded by a later identical call]"
            elif call.tool_name == ToolName.READ_FILE and path in edited:
                text = f"[OUTDATED: file edited since]\n{text}"
            size = len(turn.key) + len(text)
            if kept and size > max_chars:
                break
            max_chars -= size
            kept.append(turn.to_messages(text))
            seen.add(turn.key)
            if turn.result.success and call.tool_name in (ToolName.EDIT_FILE, ToolName.WRITE_FILE):
                edited.add(path)
        return [m for messages in reversed(kept) for m in messages], len(history) - len(kept)

    def _system_prompt(self, task_spec: TaskSpec) -> str:
        reply_format = (
            "Call exactly one tool per turn."
            if getattr(self.model_adapter, "native_tools", False)
            else "Reply with a single JSON object and nothing else.\n"
            'Tool call: {"tool_name": "<name>", "tool_args": {...}}\n'
            'Finished: {"action": "complete", "message": "<summary>"}\n\n'
            f"TOOLS:\n{describe_tools()}"
        )
        return f"""You are an autonomous coding agent working in a repository. Fix the task you are given.

WORKFLOW:
1. Find the relevant code. For anything beyond a small fix, record a short plan with set_plan and update it if it changes.
2. Reproduce the problem when practical, then fix its cause.
3. Run the tests and review git_diff.
4. Call complete. The harness then verifies your work independently.

RULES:
- Do not modify or delete existing test files. Put new tests in new files.
- Your work is verified with: {task_spec.test_command or "(no test command configured)"}

{reply_format}"""

    def _build_messages(
        self,
        task_spec: TaskSpec,
        context_text: str,
        history: list[Turn],
        max_history_chars: int,
        verification_failure: Optional[dict[str, Any]] = None,
        invalid_reply: Optional[str] = None,
        looping: bool = False,
    ) -> list[dict[str, Any]]:
        """Stable content first (rules, past turns), then one message with the current state."""
        turns, omitted = self._history_messages(history, max_history_chars)
        state = ["# CURRENT STATE", context_text]
        if omitted:
            state.append(f"({omitted} older tool calls were left out to save space. Read files again if you need them.)")
        if verification_failure:
            f = verification_failure
            state.append(
                "## VERIFICATION FAILURE (from your last attempt to complete)\n"
                f"Verification Status: {f['status']}\n"
                f"Failure Classification: {f['failure_classification']}\n"
                f"Test Command: {f['test_command']}\n"
                f"Verification Summary: {f['summary']}"
            )
            if output := (f["test_output"] or "").strip():
                state.append(f"Test Output:\n{truncate_output(output, 3000)}")
            state.append(f"## RECOVERY HINT\n{f['recovery_hint']}")
        if invalid_reply:
            state.append(f"## INVALID RESPONSE\nYour last reply was not executed. {invalid_reply}")
        if looping:
            state.append("## REPEATED ACTIONS\nYour recent turns repeat the same actions with the same results. Try something different.")
        state.append("What is your next action?")

        opening = [{"role": "user", "content": "Work on the task. The latest message holds the task and current state."}]
        return [
            {"role": "system", "content": self._system_prompt(task_spec)},
            *(opening + turns if turns else []),
            {"role": "user", "content": "\n\n".join(state)},
        ]

    def _build_scratchpad_from_memory(self, task_spec: Optional[TaskSpec] = None) -> ScratchpadState:
        try:
            mem_state = self.memory_manager.get_state()
        except Exception:
            mem_state = None

        if mem_state is not None:
            hypothesis = mem_state.current_hypothesis or ""
            identified = list(mem_state.relevant_files)
            touched = list(mem_state.touched_files)
            task_summary = mem_state.task
            attempt_history = [
                f"{a.action} -> {'success' if a.success else 'failure'}: {a.result}"
                for a in mem_state.attempts
            ]
            return ScratchpadState(
                task_summary=task_summary,
                identified_files=identified,
                active_hypothesis=hypothesis,
                files_modified=touched,
                hypothesis=hypothesis,
                files_touched=touched,
                attempt_history=attempt_history,
            )

        summary = task_spec.issue_description if task_spec else ""
        return ScratchpadState(task_summary=summary)

    def _make_report(
        self,
        status: str,
        step_count: int,
        task_spec: TaskSpec,
        completion_message: Optional[str] = None,
        last_error: Optional[str] = None,
        verified: bool = False,
        verification_report: Optional[VerificationReport] = None,
        verification_error: Optional[str] = None,
        start_time: float = 0.0,
        tool_call_counts: Optional[Dict[str, int]] = None,
        files_inspected: Optional[List[str]] = None,
        files_modified: Optional[List[str]] = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        recovery_attempts: int = 0,
        failure_classification: Optional[Union[FailureClassification, str]] = None,
    ) -> dict:
        wall_time = time.perf_counter() - start_time if start_time > 0 else 0.0
        if hasattr(self.context, "get_scratchpad"):
            sp = self.context.get_scratchpad()
        else:
            sp = self._build_scratchpad_from_memory(task_spec)

        effective_last_error = last_error if last_error is not None else self.last_error
        if effective_last_error is None and verification_error is not None:
            effective_last_error = verification_error

        merged_files_modified = list(files_modified or [])
        if verification_report and verification_report.files_modified:
            for f in verification_report.files_modified:
                if f not in merged_files_modified:
                    merged_files_modified.append(f)

        effective_recovery_attempts = recovery_attempts or len(getattr(sp, "history_attempts", []))

        effective_failure_classification = None
        if failure_classification is not None:
            effective_failure_classification = (
                failure_classification.value
                if hasattr(failure_classification, "value")
                else str(failure_classification)
            )
        elif verification_report and verification_report.failure_classification:
            effective_failure_classification = verification_report.failure_classification.value

        telemetry = TelemetryReport(
            total_model_calls=step_count,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            total_tool_calls=sum((tool_call_counts or {}).values()),
            tool_call_counts=dict(tool_call_counts or {}),
            files_inspected=list(files_inspected or []),
            files_modified=merged_files_modified,
            recovery_attempts=effective_recovery_attempts,
            total_wall_time_sec=wall_time,
        )

        return {
            "status": status,
            "n_calls": step_count,
            "cost": self.cost,
            "last_error": effective_last_error,
            "verification_error": verification_error,
            "message": completion_message or ("Task completed." if status == "completed" else ""),
            "verified": verified,
            "verification_report": verification_report,
            "test_command": verification_report.test_command if verification_report else (task_spec.test_command or ""),
            "test_output": verification_report.test_output if verification_report else "",
            "git_diff": verification_report.git_diff if verification_report else "",
            "verification_status": verification_report.status.value if verification_report else None,
            "failure_classification": effective_failure_classification,
            "files_modified": merged_files_modified,
            "recovery_attempts": effective_recovery_attempts,
            "scratchpad": sp,
            "telemetry": telemetry,
        }

    # -----------------------------------------------------------------------
    # Legacy Stub Handlers (Backward Compatibility for Unit Tests)
    # -----------------------------------------------------------------------

    def _run_legacy(self, issue: str) -> dict:
        if self.context is None:
            self.context = _LegacyContext()
        self.context.update_scratchpad(hypothesis=f"Investigating: {issue}")

        while self.n_calls < self.config.step_limit and self.cost < self.config.cost_limit:
            self.n_calls += 1
            self.cost += 0.05

            if self.state in (State.EXPLORING, State.EDITING):
                self._run_tool_loop(issue)

            elif self.state == State.TESTING:
                self._test()
            # Check immediately after testing to avoid loop termination false negatives
            if self.state == State.DONE:
                return self._report("resolved")
            elif self.state == State.ESCALATE:
                return self._report("blocked")

        # Check one last time before declaring blocked_step_cap
        if self.state == State.DONE:
            return self._report("resolved")

        # Ran out of attempts without resolving or explicitly escalating
        self.state = State.ESCALATE
        return self._report("blocked_step_cap")

    # -- state handlers ----------------------------------------------------

    def _run_tool_loop(self, issue: str):
        last_obs = self.context.get_scratchpad().attempt_history[-1] if self.context.get_scratchpad().attempt_history else "No observation yet."
        hint = self.recovery_manager.last_error_signature if self.state == State.EDITING else None
        
        prompt = self.prompt_builder.build_turn_prompt(
            issue=issue,
            scratchpad_state=self.context.get_scratchpad(),
            last_observation=last_obs,
            recovery_hint=hint
        )
        try:
            decision = self.model.decide(prompt)
        except ModelAPIError as e:
            self.last_error = str(e)
            self.state = State.ESCALATE
            return
        
        if isinstance(decision, ModelCompletion):
            if self.state == State.EXPLORING:
                self.state = State.EDITING
            else:
                self.state = State.TESTING
        else:
            result: ToolResult = self.tool_engine.execute(decision)
            self.context.update_scratchpad(attempt=f"{self.state.name} tool {decision.tool_name.value} output: {result.output[:200]}")

    def _test(self):
        verification: VerificationResult = self.verifier.verify()

        if verification.passed:
            self.state = State.DONE
            self.recovery_manager.reset()
            return

        advice = self.recovery_manager.analyze_failure(
            verification.failing_tests, verification.stderr
        )

        last_observation = verification.failing_tests or verification.stderr[:100]
        self.context.update_scratchpad(
            attempt=f"test failed: {last_observation}"
        )

        if advice.decision == RecoveryDecision.FORCE_EXPLORE:
            self.context.update_scratchpad(hypothesis=advice.hint)
            self.state = State.EXPLORING
        elif advice.decision == RecoveryDecision.RETRY_EDIT:
            self.state = State.EDITING
        else:
            self.state = State.ESCALATE

    def _report(self, status: str) -> dict:
        fc = None
        err = self.last_error or self.recovery_manager.last_error_signature
        if err and ("429" in err or "rate limit" in err.lower()):
            fc = FailureClassification.RATE_LIMIT.value
        return {
            "status": status,
            "n_calls": self.n_calls,
            "cost": self.cost,
            "last_error": err,
            "scratchpad": self.context.get_scratchpad(),
            "failure_classification": fc,
        }
