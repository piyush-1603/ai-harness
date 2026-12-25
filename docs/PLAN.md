# Improvement plan

Goal: meet the hackathon problem statement (PS) with evidence, not claims.

## Gaps against the problem statement

| PS requirement | Gap today | Part |
|---|---|---|
| Correct, verified changes | Agent can gut the tests and still be "verified" | 1 |
| Correct, verified changes | Edits that existed before the run count as the agent's work | 1 |
| Evidence over claims | With no test command, any file change is "verified" | 1 |
| Manage context and memory | Tool output reaches the model for one turn, then is lost | 1 |
| Recover from failures | Malformed replies are reported by pasting the error into a shell `echo`, so a malformed reply can run commands or garble the message | 1 |
| Recover from failures | Test output containing "429" is mistaken for a provider rate limit | 1 |
| Recover from failures | One temporary API error ends the run | 1 |
| Manage resource usage | `cost_limit` is never checked; malformed replies are not counted | 1 |
| Reliability (security) | HTTPS verification disabled; API key visible to model-run commands | 1 |
| Orchestrate the model | Whole conversation is one user message; no native tool calling | 2 |
| Plan work | No planning step; no detection of repeated identical tool calls | 2 |
| Navigate the repository | Index is built once and goes stale after edits | 2 |
| Verification | Verifier timeout fixed at 60 s; test command must be supplied by hand | 2 |
| Maintainable system | No CI or packaging; legacy code path; stray files; wrong `AGENTS.md` | 3 |
| Maintainable system | `src/auth/github_auth.py` prints "Authorized" without checking access | 3 |
| Reliability (security) | Commands run directly on the host, with no sandbox | 3 |
| Evidence over claims | No run on real issues; benchmark is synthetic and uses no model | 4 |

## Parts

1. **Trustworthy core** (done): verification, memory, recovery, cost and key safety.
2. **Smarter agent** (done): message history, native tool calls, planning, loop detection, index refresh, test-command detection.
3. **Engineering quality** (done): Docker sandbox, CI, `pyproject.toml`, legacy removal, real or removed GitHub auth, upstream credit.
4. **Evaluation**: SWE-bench subset against mini-SWE-agent on the same model. Needs an API budget.
5. **Presentation** (partly done): the README has a diagram and screenshot. Results table and demo recording follow Part 4.

Part 4 depends on 1-3; running it earlier spends money measuring known bugs.

## Part 1 implementation

| # | Change | Where | Done when |
|---|---|---|---|
| 1 | Snapshot the workspace as a git tree at run start (temporary index, user's index untouched) and diff against it | `verifier.py`, `orchestrator.py` | Pre-existing edits give `NO_CHANGES`; committed agent work is still seen |
| 2 | Reject changes to existing test files, and any change to `conftest.py` / `pytest.ini`; opt out with `HARNESS_ALLOW_TEST_EDITS=1` | `verifier.py` | Gutted test gives `FAILED` / `TESTS_MODIFIED`; new test files are allowed |
| 3 | Add `UNTESTED`: the run completes but is not verified | `verifier.py`, `orchestrator.py` | No test command gives `verified=False` without recovery loops |
| 4 | Show earlier tool results, newest first, within the context budget; mark outdated file reads | `orchestrator.py` | First file is still visible after later calls; the budget holds |
| 5 | Raise parse errors and show them to the model directly instead of through the shell; state the test command and test-edit rule in the prompt | `model_adapter.py`, `orchestrator.py` | The next prompt contains the error; nothing is executed |
| 6 | Classify rate limits only from provider errors | `recovery.py`, `orchestrator.py` | Test output with "429" is recovered from normally |
| 7 | Retry 429, 5xx and connection errors with backoff, honouring `Retry-After` | `model_adapter.py` | Two failures then success gives one good reply; 401 is not retried |
| 8 | Enforce the cost limit with configurable prices, counting malformed replies | `orchestrator.py` | Run stops with `blocked_cost_cap` |
| 9 | Restore HTTPS verification; strip credentials from tool subprocesses | `main.py`, `shell_ops.py`, `run_gemini.sh` | Key is not visible to `run_bash` |

Known limits after Part 1: source code that special-cases a test is not detected (Part 4 uses hidden
tests), and stripping credentials from the environment is not isolation (Part 3 adds a sandbox).

## Part 2 implementation

Each request becomes: system rules, then past tool calls and results as real conversation turns, then one
message with the current state (plan, files, failures). The unchanging parts come first so providers can
cache them, and only the last message is rebuilt each turn.

| # | Change | Where | Done when |
|---|---|---|---|
| 1 | Send tool schemas and use native tool calls; JSON text replies still work, and `HARNESS_NATIVE_TOOLS=0` disables schemas | `tools/schema.py`, `model_adapter.py` | A real HTTP exchange returns tool results under matching call ids |
| 2 | Conversation history within the context budget, dropping the oldest turns first | `orchestrator.py` | Budget holds; the newest result is always present |
| 3 | `set_plan` tool that fills the existing, never-used plan in memory | `types.py`, `orchestrator.py` | The plan appears in later requests and in the TUI state |
| 4 | Loop detection: warn after 4 repeating turns, stop after 8 with `LOOP_DETECTED` | `orchestrator.py` | A-A and A-B-A-B loops are caught; edit-test cycles are not |
| 5 | Rescan the repository after edits and commands, re-parsing only changed files | `scanner.py`, `orchestrator.py` | New symbols appear in the next request |
| 6 | Detect the test command (pytest, npm, cargo, go, make) when none is given | `verification/detect.py`, `main.py`, `tui/app.py` | Detected only when the runner is usable |
| 7 | Separate `HARNESS_TEST_TIMEOUT` (300 s); `run_tests` defaults to the task's command | `shell_ops.py`, `registry.py`, `verifier.py` | Slow suites are not cut off at 60 s |
| 8 | Parse whole-reply JSON before looking for Markdown fences | `model_adapter.py` | Files containing fenced JSON can be written |
| 9 | Keep the end of long test output, where failures are summarised | `orchestrator.py` | The last lines reach the model |

The limit that a suite failing before the run could never verify is fixed: for pytest, failures are compared
with a test run made before the agent starts.

## Part 3 implementation

| # | Change | Done when |
|---|---|---|
| 1 | Remove `builder_patch.py`, `test_url.py`, `test_parse.py`, the broken `scratch/` submodules and the unused `minisweagent` stub | No stray files at the root |
| 2 | Remove the fake GitHub authorization with `--repo`, `--github-token` and `--require-auth` | Nothing claims an access check that does not happen |
| 3 | Remove the legacy orchestrator path (`State`, `_run_legacy`, `PromptBuilder`, `ContextAdapter`) and the unused `git_reset_hard` | One agent loop; one place builds the report |
| 4 | Rename the package from `src` to `ai_harness`; add `pyproject.toml` with `ai-harness` and `ai-harness-tui` commands | Installs from a wheel and runs outside the repository |
| 5 | Ruff checks for real errors, and GitHub Actions for lint, tests on Python 3.10-3.14, the wheel and the sandbox | Every CI command passes locally |
| 6 | Close two workspace holes: search following symlinks out, and tools writing inside `.git` | Regression tests for both |
| 7 | Optional Docker sandbox (`--sandbox-image`) for agent commands and verification: no network, no credentials, read-only `.git`, limited resources | Escape attempts fail in a real container |
| 8 | Rewrite the `AGENTS.md` overview for this project; credit mini-SWE-agent in the README | Docs match the code |

## Part 4 status

`benchmarks/live_eval.py` runs five small tasks with a real model and grades them with hidden tests. It is a
smoke test for the harness, not a benchmark to quote: the tasks are tiny and written for this project.
`benchmarks/swebench_run.py` runs the agent on a fixed random sample of SWE-bench Verified and writes patches for
the official grader. A three-issue pilot solved 0/3, as did mini-SWE-agent (`benchmarks/results/swebench_pilot.md`).
It exposed a loop of re-reading the same lines, now fixed. Still to do: a comparison on new issues with a stronger
model, more steps and the same hand-in rule for both agents.

A review before the benchmark found ten ways to make the verifier accept a wrong fix (a fake `pytest.py`, changed
pytest options, a `conftest.py` hidden by `.gitignore`, git flags that hide edits, and others). All are now rejected;
`tests/test_cheating.py` keeps them that way. Still not detected: source code that special-cases a test, and changes
inside ignored dependency folders such as `.venv`.
