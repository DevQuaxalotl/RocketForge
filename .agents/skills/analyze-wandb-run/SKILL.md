---
name: analyze-wandb-run
description: Pull and analyze a Weights & Biases training run of a RocketForge agent. Use when asked to inspect, diagnose or review a run by id, URL or name, including its rewards, metrics or training health.
---

# Analyze a wandb run

## 1. Pull the run

If the user didn't name a run, ask which one. From the repo root:

```powershell
python tools/training/pull_wandb_run.py <ref>
```

`<ref>` is `entity/project/run_id`, a run URL, or a run's display name.
The trainer logs each agent to a project named after the agent.
A display name is searched in `example-agent` unless you pass `--project <agent>`.
A bare run id isn't a display name, so give its full path.

The run is written to `wandb/<run_id>/` as `meta.json` (config, summary, metric names) and `history.csv` (every logged step).
If the name matches several runs, show them and ask which.
If authentication fails, pass on the tool's instructions; don't work around it.

## 2. Analyze

If the goal isn't stated, ask: training health, reward breakdown, or a general summary.

Never judge a per-step metric by its final value in `meta.json`.
Many `Rewards/*` metrics are zero on most steps even when active,
so compute the nonzero share, mean, minimum and maximum from `history.csv`.

- **Health:** compare early and late trends in `Policy/Entropy`, `Policy/Loss`, `Critic/Loss`, `Rewards/Average Step Reward`,
  `Gameplay/Episode Length` and `Progress/Steps Per Second`.
  Flag NaNs, a collapse of entropy towards zero, jumps and a crashed state.
  Older runs use other names, so check `metric_keys` in `meta.json` first:

  | Current name | Older name |
  |---|---|
  | `Policy/Entropy`, `Policy/Loss` | `LossAndEntropy/Policy Entropy`, `LossAndEntropy/Policy Loss` |
  | `Critic/Loss` | `LossAndEntropy/Critic Loss` |
  | `Rewards/Average Step Reward` | `Average Step Reward` |
  | `Gameplay/Episode Length` | `Episode Length` |
  | `Progress/Steps Per Second` | `Steps Per Second/Overall` |

- **Rewards:** for each `Rewards/*` metric, find which are dead (near zero across the whole history), which dominate,
  which have the wrong sign, and whether the balance fits the training goal. A rare event reward is sparse, not dead.
- **Summary:** config, final values, reward trend, runtime and total timesteps.

A run's config is often empty; the training settings live in the agent's training plan.

## 3. Report

Lead with the findings, cite the numbers behind them, and don't claim more than the data shows.
