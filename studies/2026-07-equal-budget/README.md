# Equal-Budget Prospective Comparison

This directory contains the pre-registration, runner inputs, and the
recorded artifacts for a prospective comparison of Code Scientist against a
strong best-of-N single-shot baseline. The protocol was committed and pushed
before either arm was executed.

The study is intentionally scoped as model and coding-agent evidence. Its blind
reviewers are independent Codex subagents, not humans, and the held-out tasks
are local public benchmark bundles. The final report describes those limits.

Registered files:

- `protocol.md`: hypotheses, budgets, outcomes, analysis, and stopping rules.
- `study-manifest.json`: the three research objectives supplied to Code Scientist.
- `run_baseline.py`: auditable host-agent bridge runner for the matched-call baseline.

The [final report](artifacts/final-report.md) records the overall verdict
and the limits of the coding comparison. The [artifacts](artifacts/) include
the valid trials and a separate record of excluded attempts.
