"""The agent loop: build context, ask the model, run its tool call, verify, recover."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
import posixpath
import re
import time
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from ai_harness.common.types import (
    FailureClassification,
    ScratchpadState,
    TaskSpec,
    TelemetryReport,
    ToolCall,
    ToolName,
    ToolResult,
    VerificationReport,
    VerificationStatus,
)
from ai_harness.context.budget import DEFAULT_CHARS_PER_TOKEN, ContextBudgeter
from ai_harness.context.policy import AdaptiveContextPolicy
from ai_harness.context.scanner import RepositoryScanner
from ai_harness.memory.adapters import (
    attempt_from_tool_result,
    failure_from_verification_report,
    observation_from_tool_result,
    verification_from_report,
)
from ai_harness.memory.manager import MemoryManager
from ai_harness.memory.models import (
    Attempt,
    Failure,
    Observation,
    Phase,
    TaskStatus,
)
from ai_harness.orchestrator.model_adapter import (
    ModelAdapter,
    ModelAPIError,
    ModelCompletion,
    ModelParseError,
)
from ai_harness.orchestrator.recovery import RecoveryDecision, RecoveryManager
from ai_harness.tools.file_ops import truncate_output
from ai_harness.tools.registry import ToolEngine
from ai_harness.tools.schema import describe_tools
from ai_harness.verification.verifier import VerificationEngine

logger = logging.getLogger(__name__)


LOOP_WARN_TURNS = 4
LOOP_STOP_TURNS = 8
STALE_STOP_TURNS = 12


@dataclass
class Turn:
    """One executed tool call. message is the provider's own reply when it used native tool calling."""

    call: ToolCall
    result: ToolResult
    message: Optional[dict[str, Any]] = None
    stale: bool = False

    @property
    def key(self) -> str:
        return f"{self.call.tool_name.value}({json.dumps(self.call.tool_args, sort_keys=True)})"

    @property
    def text(self) -> str:
        r = self.result
        body = "\n".join(part for part in (r.error, r.output) if part)
        if self.stale:
            body = f"[You already have this from an earlier call, and nothing changed since. Use it instead of asking again.]\n{body}"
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


def adds_nothing(turn: Turn, history: list[Turn]) -> bool:
    """True when earlier calls since the last edit already returned everything this one did."""
    edits = [i for i, t in enumerate(history) if t.result.success and t.call.tool_name in (ToolName.EDIT_FILE, ToolName.WRITE_FILE)]
    known = history[edits[-1] + 1 :] if edits else history
    if any(t.key == turn.key and t.result.output == turn.result.output and t.result.error == turn.result.error for t in known):
        return True
    if turn.call.tool_name != ToolName.READ_FILE or not turn.result.success:
        return False
    path = posixpath.normpath(str(turn.call.tool_args["path"]))
    seen = {
        line
        for t in known
        if t.call.tool_name == ToolName.READ_FILE and posixpath.normpath(str(t.call.tool_args.get("path"))) == path
        for line in t.result.output.splitlines()
    }
    return seen.issuperset(turn.result.output.splitlines())


class OrchestratorConfig(BaseModel):
    step_limit: int = 8
    cost_limit: float = Field(default_factory=lambda: float(os.environ.get("HARNESS_COST_LIMIT") or 3.0))
    input_cost_per_m: float = Field(default_factory=lambda: float(os.environ.get("AI_INPUT_COST_PER_M") or 0.15))
    output_cost_per_m: float = Field(default_factory=lambda: float(os.environ.get("AI_OUTPUT_COST_PER_M") or 0.60))
    max_recoveries: int = 5


class Orchestrator:
    def __init__(
        self,
        model_adapter: Optional[ModelAdapter] = None,
        tool_engine: Optional[ToolEngine] = None,
        verifier: Optional[VerificationEngine] = None,
        memory_manager: Optional[MemoryManager] = None,
        recovery_manager: Optional[RecoveryManager] = None,
        config: Optional[OrchestratorConfig] = None,
    ):
        self.model_adapter = model_adapter or ModelAdapter()
        self.tool_engine = tool_engine or ToolEngine()
        self.verifier = verifier or VerificationEngine()
        self.memory_manager = memory_manager or MemoryManager()
        self.recovery_manager = recovery_manager or RecoveryManager()
        self.config = config or OrchestratorConfig()
        self.context_policy = AdaptiveContextPolicy()
        self.context_budgeter = ContextBudgeter()
        self.n_calls = 0
        self.cost = 0.0
        self.last_error: Optional[str] = None

    def run(self, task: Union[TaskSpec, str]) -> dict:
        """Drive the agent loop for a task. Returns a report dict."""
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
        self.memory_manager.set_phase(Phase.PLAN)

        scanner = RepositoryScanner()
        repo_index = scanner.scan(task_spec.workspace_dir)
        if hasattr(self.verifier, "begin"):
            self.verifier.begin(task_spec.workspace_dir, task_spec.test_command)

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

        def finish(status: str, **details: Any) -> dict:
            return self._make_report(
                status=status,
                step_count=step_count,
                task_spec=task_spec,
                start_time=start_time,
                tool_call_counts=tool_call_counts,
                files_inspected=files_inspected,
                files_modified=files_modified,
                prompt_tokens=prompt_tokens_accum,
                completion_tokens=completion_tokens_accum,
                recovery_attempts=recovery_count,
                **details,
            )

        def stop_early(status: str, reason: str, classification: Optional[FailureClassification] = None) -> dict:
            """The work may already be correct, so check it before giving up."""
            report = latest_verification_report
            if isinstance(self.verifier, VerificationEngine) and task_spec.test_command:
                report = self.verifier.verify(workspace_dir=task_spec.workspace_dir, test_command=task_spec.test_command)
                self.memory_manager.set_verification(verification_from_report(report))
            verified = bool(report and report.is_verified)
            self.memory_manager.set_status(TaskStatus.DONE if verified else TaskStatus.FAILED if status == "error" else TaskStatus.BLOCKED)
            return finish(
                "completed" if verified else status,
                completion_message=f"{reason}, but the changes pass verification." if verified else None,
                last_error=reason,
                verified=verified,
                verification_report=report,
                verification_error=latest_verification_error,
                failure_classification=None if verified else classification,
            )

        while step_count < max_steps:
            if self.cost >= self.config.cost_limit:
                return stop_early("blocked_cost_cap", f"Reached cost limit (${self.config.cost_limit:.2f})")
            if repeating_turns(signatures, LOOP_STOP_TURNS):
                reason = f"Stopped after {LOOP_STOP_TURNS} turns repeating the same actions with the same results"
                return stop_early("failed", reason, FailureClassification.LOOP_DETECTED)
            if len(history) >= STALE_STOP_TURNS and all(t.stale for t in history[-STALE_STOP_TURNS:]):
                reason = f"Stopped after {STALE_STOP_TURNS} turns that only asked for known information"
                return stop_early("failed", reason, FailureClassification.LOOP_DETECTED)
            step_count += 1
            self.n_calls = step_count
            self.memory_manager.increment_iteration()

            # 1. Build context from MemoryManager and accumulated interaction state
            profile = self.context_policy.evaluate(self.memory_manager, repo_index=repo_index)
            context_config = profile.to_context_config()
            if history:  # the conversation already shows these
                context_config.max_observations = 0
                context_config.include_successful_attempts = False
                context_config.include_telemetry = False
            budget_result = self.context_budgeter.fit(
                state=self.memory_manager,
                config=context_config,
                repository_index=repo_index,
            )
            messages = self._build_messages(
                task_spec=task_spec,
                context_text=budget_result.text,
                history=history,
                max_history_chars=(budget_result.max_tokens - budget_result.estimated_tokens_after) * DEFAULT_CHARS_PER_TOKEN,
                verification_failure=last_verification_failure,
                invalid_reply=invalid_reply,
                looping=repeating_turns(signatures, LOOP_WARN_TURNS) or sum(t.stale for t in history[-6:]) >= 3,
                progress=f"Step {step_count} of {max_steps}. "
                + (f"Files changed so far: {', '.join(files_modified)}." if files_modified else "No file has been edited yet."),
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
                    self.memory_manager.set_current_errors([str(e)])
                    return stop_early("error", self.last_error, FailureClassification.RATE_LIMIT)

                # If mock responses are exhausted during recovery, terminate cleanly as failed
                if (
                    latest_verification_report is not None
                    and not latest_verification_report.is_verified
                    and "Mock responses exhausted" in str(e)
                ):
                    return finish(
                        status="failed",
                        last_error=self.last_error,
                        verified=False,
                        verification_report=latest_verification_report,
                        verification_error=latest_verification_error,
                    )
                self.last_error = str(e)
                self.memory_manager.record_observation(
                    Observation(
                        type="error",
                        source="model_adapter",
                        summary=f"ModelAPIError: {e}",
                    )
                )
                return stop_early("error", self.last_error)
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
                        return finish(
                            status="completed",
                            completion_message=decision.message,
                            verified=False,
                            verification_report=verification_report,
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
                    return finish(
                        status="completed",
                        completion_message=decision.message,
                        last_error=self.last_error,
                        verified=True,
                        verification_report=verification_report,
                        verification_error=verification_error,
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
                    self.memory_manager.set_status(TaskStatus.FAILED)
                    return finish(
                        status="failed",
                        completion_message=decision.message,
                        last_error=self.last_error or (
                            f"Recovery escalated: {advice.hint}"
                            if advice.decision == RecoveryDecision.ESCALATE
                            else f"Exhausted maximum recovery attempts ({max_recoveries})"
                        ),
                        verified=False,
                        verification_report=verification_report,
                        verification_error=verification_error,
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
                elif (
                    decision.tool_name in (ToolName.EDIT_FILE, ToolName.WRITE_FILE)
                    and isinstance(self.verifier, VerificationEngine)
                    and self.verifier.protects(task_spec.workspace_dir, str(decision.tool_args.get("path", "")))
                ):
                    tool_result = ToolResult(
                        decision.tool_name,
                        success=False,
                        exit_code=1,
                        error="Existing tests are protected and were not changed. Fix the source code, and put new tests in a new file.",
                    )
                else:
                    tool_result = self.tool_engine.execute(decision)
                turn = Turn(decision, tool_result, getattr(self.model_adapter, "last_message", None))
                signatures.append(f"{turn.key}{re.sub(r'[0-9]+[.][0-9]+', '', turn.text)}")
                turn.stale = adds_nothing(turn, history)
                history.append(turn)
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

        return stop_early("blocked_step_cap", f"Reached the limit of {max_steps} steps")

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
        if steps == self.memory_manager.get_state().plan:
            error = "This plan is already recorded and shown in every turn. Carry out its next step with another tool."
            return ToolResult(ToolName.SET_PLAN, success=False, exit_code=1, error=error)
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

    def _baseline_note(self) -> str:
        """What the tests said before any change, so the model does not spend a turn finding out."""
        baseline = getattr(self.verifier, "baseline_tests", None)
        if not isinstance(baseline, ToolResult):
            return ""
        if baseline.success:
            return "- That command already passes before any change, so it does not show the problem. Reproduce it yourself."
        output = truncate_output("\n".join(part for part in (baseline.error, baseline.output) if part), 2000)
        return f"- Before any change, that command failed with:\n{output}"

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
{self._baseline_note()}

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
        progress: str = "",
    ) -> list[dict[str, Any]]:
        """Stable content first (rules, past turns), then one message with the current state."""
        turns, omitted = self._history_messages(history, max_history_chars)
        if turns:
            context_text = context_text.replace(f"## TASK\n{task_spec.issue_description}\n\n", "", 1)
        state = ["# STATUS UPDATE (the task is in the first message)" if turns else "# CURRENT STATE", context_text]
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
            state.append(
                "## REPEATED ACTIONS\nYour recent calls returned nothing new. Do not read or search the same places again. "
                "Use what is in the conversation: edit the code, or run a script that tests your idea."
            )
        state.append(f"{progress}\nContinue from the last result above." if turns else f"{progress}\nWhat is your next action?")

        opening = [{"role": "user", "content": f"# TASK\n{task_spec.issue_description}"}]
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
