# SWE-bench Verified pilot (25 December 2026)

Three issues picked by a fixed random seed, model `gemini-3.5-flash-lite` (free tier), 50 steps, no network, graded
with `swebench` 5.0.2. The grader was checked first: the reference fixes pass 3/3 on the same machine.

| Run | Resolved | Django 11790 | Django 14631 | Matplotlib 20826 |
|---|---|---|---|---|
| ai-harness, first run | 0/3 | no edit | no edit | no edit |
| ai-harness, after fixing the re-reading loop | 0/3 | wrong: `maxlength` set as text, tests expect a number | incomplete, breaks 1 test | no edit |
| mini-SWE-agent 3.1.0 | 0/3 | not submitted | not submitted | not submitted |

This is a practice set, not a benchmark result:

- The harness was changed after studying these issues, so they cannot be used for a final score.
- The comparison is not even. mini-SWE-agent normally gets 250 steps and only submits when it finishes, while
  ai-harness hands in whatever it has at the limit.
- Three issues are too few to compare two agents.
