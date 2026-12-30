# Verification results — December 30, 2026

Recorded: 2026-12-30 15:57 CST (America/Chicago, local clock).
Base commit: `e1fe737d236a4e194bdefd41ee63882721c6b529`. Tests cover the working changes on branch `grok/develop-and-evidence`, before the evidence commit.

## Change

Added `--capacity`, which finds the largest batch for a given context and the longest context for a given batch that fit in modeled memory.

## Results

| Command (from repository root) | Tests | Result | Exit code |
|---|---:|---|---:|
| `python3 -m unittest discover -v` | 69 | 69 passed, 0 skipped, 0 failed | 0 |

Baseline: 65 tests. Final: 69 tests (4 added).

## Environment and limitations

- Linux; Python 3.13.5.
- Model estimates only; no hardware benchmark was run.
- No paid API calls were made.
