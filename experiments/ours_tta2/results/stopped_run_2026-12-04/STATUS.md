# Status: STOPPED (by the user)

- Updated: 2026-12-04 14:45:50 (server clock)
- Stopped by the user on 2026-12-04 at about 14:45 server time with `docker stop` (exit code 137); no restart until the user asks.
- Done: Stage 0 (all 6 checks passed, strict float32), live alarm references, latency (delays 1), clean check
  (beta (0.5, 1.0) kept; Ours 54.48 vs NoAdapt 54.95; clean false alarms 1.42% of steps, 5.8 starts/h), freeze
  (`results/frozen_config.json`).
- Not done: test group 1. Its first condition (clean) was in its first wave; no wave was saved, so no test result exists.
- Job time used: 3.75 h.
- Log: `experiments/ours_tta2/out/run.log`
