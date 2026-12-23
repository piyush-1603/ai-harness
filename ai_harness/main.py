import argparse
import os
import sys

from ai_harness.common.types import TaskSpec
from ai_harness.memory.manager import MemoryManager
from ai_harness.orchestrator.model_adapter import ModelAdapter
from ai_harness.orchestrator.orchestrator import Orchestrator, OrchestratorConfig
from ai_harness.tools.file_ops import truncate_output
from ai_harness.tools.registry import ToolEngine
from ai_harness.tools.sandbox import DockerSandbox
from ai_harness.verification.detect import detect_test_command
from ai_harness.verification.verifier import VerificationEngine


def main():
    parser = argparse.ArgumentParser(description="AI Coding Harness - Orchestrator")
    parser.add_argument("--issue", type=str, required=True, help="The issue description to solve.")
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=int(os.environ.get("HARNESS_MAX_STEPS", "30")),
        help="Maximum number of steps before escalating.",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=os.environ.get("HARNESS_WORKSPACE_DIR", "."),
        help="Workspace root directory to scan.",
    )
    parser.add_argument(
        "--test-command",
        type=str,
        default=os.environ.get("HARNESS_TEST_COMMAND", ""),
        help="Command to run tests for verification.",
    )
    parser.add_argument("--sandbox-image", help="Run commands and tests in this Docker image instead of on this machine.")
    parser.add_argument("--mock", action="store_true", help="Run with a mocked ModelAdapter")

    args = parser.parse_args()

    workspace_dir = os.environ.get("HARNESS_WORKSPACE_DIR") or args.workspace or "."
    max_steps = int(os.environ.get("HARNESS_MAX_STEPS") or args.max_attempts or 30)
    test_command = args.test_command or os.environ.get("HARNESS_TEST_COMMAND")

    # --- Core Subsystems Initialization ---
    sandbox = DockerSandbox.from_env(args.sandbox_image)
    if sandbox:
        sandbox.check(workspace_dir)
    elif not test_command and (test_command := detect_test_command(workspace_dir)):
        print(f"Detected test command: {test_command}")

    task_spec = TaskSpec(
        issue_id="task-1",
        issue_description=args.issue,
        workspace_dir=workspace_dir,
        test_command=test_command,
    )

    memory = MemoryManager()
    memory.initialize_task(task_id=task_spec.issue_id, task=task_spec.issue_description)

    tool_timeout = int(os.environ.get("HARNESS_TOOL_TIMEOUT", "60"))
    tool_engine = ToolEngine(workspace_dir=workspace_dir, default_timeout=tool_timeout, sandbox=sandbox)
    verifier = VerificationEngine(sandbox=sandbox)

    # --- Model Mocking Injection ---
    if args.mock:
        import json
        mock_responses = [
            json.dumps({"tool_name": "run_bash", "tool_args": {"command": "echo 'print(\"hello world\")' > script.py"}}),
            json.dumps({"action": "complete", "message": "I have fixed the issue by updating script.py."})
        ]
        model_adapter = ModelAdapter(mock_mode=True, mock_responses=mock_responses)
    else:
        model_adapter = ModelAdapter()

    config = OrchestratorConfig(step_limit=max_steps)
    orchestrator = Orchestrator(
        tool_engine=tool_engine,
        verifier=verifier,
        model_adapter=model_adapter,
        memory_manager=memory,
        config=config,
    )

    print(f"Starting orchestration for issue: {args.issue}")

    report = orchestrator.run(task_spec)

    # --- Output Generation ---
    print("\n--- Final Report ---")
    print(f"Status: {report['status']}")
    print(f"Verified: {report.get('verified', False)}")

    verification_status = report.get("verification_status")
    if verification_status:
        print(f"Verification: {verification_status}")

    failure_class = report.get("failure_classification")
    if failure_class:
        print(f"Failure Classification: {failure_class}")

    test_cmd = report.get("test_command")
    if test_cmd:
        print(f"Test Command: {test_cmd}")

    v_rep = report.get("verification_report")
    if v_rep and getattr(v_rep, "summary", None):
        print(f"Verification Summary: {v_rep.summary}")

    test_out = (report.get("test_output") or "").strip()
    if test_out:
        print("Test Output:")
        print(truncate_output(test_out, max_chars=1000))
    elif report.get("verification_error"):
        print(f"Verification Error: {report['verification_error']}")

    files_mod = report.get("files_modified")
    if files_mod:
        print(f"Files Modified: {', '.join(files_mod)}")

    git_diff = (report.get("git_diff") or "").strip()
    if git_diff:
        print("Git Diff:")
        print(truncate_output(git_diff, max_chars=2000))

    print(f"Attempts: {report.get('n_calls', 0)}")
    print(f"Recovery Attempts: {report.get('recovery_attempts', 0)}")
    print(f"Cost: ${report.get('cost', 0.0):.2f}")

    if report.get("last_error"):
        print(f"Last Error: {report['last_error']}")

    if "telemetry" in report:
        print("\n--- Telemetry Report ---")
        tel = report["telemetry"]
        print(f"Total Model Calls: {tel.total_model_calls}")
        print(f"Total Tool Calls:  {tel.total_tool_calls}")
        print(f"Prompt Tokens:     {tel.prompt_tokens}")
        print(f"Completion Tokens: {tel.completion_tokens}")
        print(f"Files Modified:    {len(tel.files_modified)}")
        print(f"Time Elapsed:      {tel.total_wall_time_sec:.2f}s")

    telemetry = report.get("telemetry")
    if telemetry and hasattr(telemetry, "to_table"):
        print("\n" + telemetry.to_table())

    if report.get("status") in ("resolved", "completed") and report.get("verified", False):
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
