# AEGIS Autonomous IPS — Comparative Evaluation Report

## Experiment Configuration
- **Environment Backend**: `mock`
- **Red Agent**: `b_line`
- **Reward Mode**: `disruption_aware`
- **Seeds**: `[42, 43]`
- **Max Steps / Episode**: `50`
- **Smoke Auto-Train Timesteps**: `512`
- **IDS Score Bank**: `IPS\outputs\aegis_champion_score_bank.json`

## Comparative Benchmark Summary

| Agent | Mean Reward (std) | Std CAGE Reward (std) | Compromise Rate | Unnecessary Restores | Disruption Rate | Availability | Latency Mean / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_defense` | -509.930 (0.000) | -520.900 (0.000) | 0.3308 | 0.00 | 0.0000 | 0.4388 | 0.000 / 0.001 |
| `rule_based` | 40.194 (0.000) | -2.500 (0.000) | 0.0385 | 0.00 | 0.0000 | 0.9878 | 0.024 / 0.031 |
| `ppo` | -125.516 (0.000) | -152.900 (0.000) | 0.3031 | 0.00 | 0.0000 | 0.5553 | 0.337 / 0.376 |
| `ppo_ids_bridge` | -195.734 (0.000) | -98.700 (0.000) | 0.1431 | 46.00 | 0.9200 | 0.6586 | 0.380 / 0.450 |

## Notes
- All episodes are executed via `IPS.cage.run_episode.run_single_episode(..., write_outputs=False)` for identical metric and latency instrumentation.
- `Std CAGE Reward` logs the unmodified CAGE Challenge 2 reward alongside the active `disruption_aware` objective for fair cross-mode comparison.
- `ppo_ids_bridge` consumes the causal 117-dim observation vector (`52` CAGE base + `65` observable 4-tier IDS features).
