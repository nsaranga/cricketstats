# GPU Monte Carlo Cricket Match Simulator — Design Plan

## 1. Goal

Build a **GPU-accelerated Monte Carlo simulator** for cricket matches (T20 / ODI / Test) that:

- Reuses the historical ball-level data produced by `cricketstats.search(...).stats(...)`.
- Uses [`prob_tables.py`](prob_tables.py) as the statistical foundation (conditional probability tables already built on GPU via CuPy, with a NumPy fallback).
- Runs **thousands of independent matches in parallel** on the GPU instead of one-at-a-time Python loops.

The existing CPU simulator ([`mpmatchsim.py`](mpmatchsim.py)) does a pandas `.loc` + `value_counts()` lookup for *every ball* — this is the bottleneck we eliminate. The GPU version precomputes all conditional distributions once, then samples them in bulk per step.

---

## 2. Why the current simulator is slow

In [`mpmatchsim.py`](mpmatchsim.py), each simulated ball calls:

```python
wicketfallP = ...ballresult[["Out/NotOut"]].loc[(...)&(...)].value_counts(normalize=True)
scoreP      = ...ballresult[["Batter Score"]].loc[(...)&(...)].value_counts(...)
extrasP     = ...ballresult[["Extras"]].loc[(...)&(...)].value_counts(...)
```

That is **3 pandas filtered aggregations per ball**, each over the full historical DataFrame. For a T20 match (~120 balls) × thousands of simulations this is prohibitively slow and cannot be parallelised across matches because every call re-scans the data.

`prob_tables.py` already solves the *lookup* problem by precomputing:

| Table | Shape `(over, innings, bat, bowl, ...)` | Meaning |
|-------|------------------------------------------|---------|
| `wicketP` | `[max_over][n_innings][n_teams][n_teams] → [NotOut, Out]` | P(wicket) per ball |
| `scoreP`  | `[max_over][n_innings][n_teams][n_teams] → [0..6 runs]` | P(runs scored) per ball |
| `extrasP` | `[max_over][n_innings][n_teams] → [0..5 extras]` | P(extras) per ball |

The simulator's job is to **sample from these tensors in bulk** and track score/wickets across a batch of matches.

---

## 3. Architecture overview

```
cricketstats.search(teams=[A,B]).stats(...)          → ballresult DataFrame (CPU, pandas)
        │
        ▼
ProbTableBuilder.extract(ballresult)                 → encoded int arrays on GPU
        │
        ▼
builder.build_tables()                               → wicketP / scoreP / extrasP tensors
        │
        ▼
GPUMatchSimulator(wicketP, scoreP, extrasP).simulate(n_sims)  → results DataFrame (CPU)
```

Three new files:

| File | Responsibility |
|------|----------------|
| [`gpu_matchsim.py`](gpu_matchsim.py) | `GPUMatchSimulator` class + vectorised sampling helpers. The core engine. |
| [`run_gpu_sim.py`](run_gpu_sim.py) | CLI entry point: load data → build tables → run sim → print summary. |
| [`GPU_SIM_PLAN.md`](GPU_SIM_PLAN.md) | This document. |

---

## 4. Core GPU technique — batched vectorised sampling

### 4.1 Represent all matches as a batch

Instead of looping over simulations, we keep **N simulations alive simultaneously** as the leading axis of tensors:

```
score : (N,)   cumulative runs per match
wkts  : (N,)   cumulative wickets per match
active: (N,) bool — which matches are still in progress
```

### 4.2 Per-step gather + sample (the speedup)

At each over/ball we need the probability row for *each* simulation, but every sim may have a different batting/bowling team pairing. We use **advanced indexing** to gather all N rows at once:

```python
# bat_idx, bowl_idx : int arrays of shape (N,) — each sim's matchup id
wicketP_row = self.wicketP[over, innings, bat_idx, bowl_idx]   # → (N, 2)
scoreP_row  = self.scoreP [over, innings, bat_idx, bowl_idx]   # → (N, 7)
```

This single gather is a GPU kernel that pulls N rows in parallel — no Python loop.

### 4.3 Vectorised categorical sampling (per-row distributions)

`cp.random.choice(K, p=...)` samples one shared distribution for all draws; we need **a different distribution per row**. We use inverse-CDF sampling:

```python
def sample_categorical(probs):          # probs : (N, K), each row sums to 1
    u   = cp.random.rand(N)[:, None]    # (N, 1) uniform draws
    cdf = cp.cumsum(probs, axis=1)      # (N, K)
    idx = cp.argmax(cdf >= u, axis=1)   # first bin whose cumulative mass ≥ draw
    return idx                          # (N,) sampled category per sim
```

This is fully vectorised and handles heterogeneous rows. It works identically on NumPy or CuPy.

### 4.4 Masked termination (variable-length trajectories)

Matches end at different balls (all-out vs target reached). We keep a boolean `active` mask and only update active sims:

```python
score[active] += sampled_runs[active]
wkts [active] += is_out[active]
active &= (wkts < 10) & (target is None or score < target)
if not bool(active.any()): break
```

No branching in the hot loop — finished matches simply stop contributing.

---

## 5. Fallback handling for sparse matchups

Some `(over, innings, bat, bowl)` rows have **no historical data** → all-zero probability row (cannot sample). We precompute two fallback tables once:

- **Innings-level table**: sum counts across overs per matchup, normalise. Used when the over-specific row is empty.
- **Global / uniform table**: last resort — a flat distribution so sampling never fails.

The simulator detects zero-sum rows (`row_sum == 0`) and substitutes the fallback before sampling. This mirrors the existing `inningsfallbacks()` logic in [`mpmatchsim.py`](mpmatchsim.py) but precomputed on GPU.

---

## 6. Match flow (limited overs — T20 / ODI)

```
toss → bat_first : (N,) sampled team index per sim   # which team bats first
innings 1: simulate until all-out or overs exhausted → score1, wkts1
target  = score1 + 1
innings 2: simulate until all-out or score ≥ target  → score2, wkts2
winner  = argmax(score)   (tie if equal)
```

Test matches reuse the same innings engine with a higher over cap and a declaration heuristic (kept simple in v1; see §9 roadmap).

---

## 7. Device-agnostic design

Follows `prob_tables.py`: try CuPy, fall back to NumPy automatically. A single `cp` reference (`cupy` or `numpy`) is threaded through every helper so the same code runs on CPU-only machines for testing and on GPU for production. PyTorch can be added as an alternative backend later (same tensor API).

---

## 8. New files — responsibilities

### [`gpu_matchsim.py`](gpu_matchsim.py)
- `sample_categorical(probs)` — vectorised per-row categorical sampler.
- `GPUMatchSimulator` class:
  - `__init__(wicketP, scoreP, extrasP, team_ids, id_teams, overs_map, ...)`
  - `_build_fallbacks()` — precompute innings-level + uniform fallback tables.
  - `_simulate_innings(bat_idx, bowl_idx, target)` — vectorised over/ball loop returning `(score, wkts, overs)`.
  - `simulate(n_sims)` — toss → innings 1 → innings 2 → winner; returns a pandas DataFrame matching the existing `simresults` schema.

### [`run_gpu_sim.py`](run_gpu_sim.py)
- CLI: parse teams / match type / date range / n_sims.
- Load data via `cricketstats.search(teams=...).stats(...)`.
- Build tables with `ProbTableBuilder`, run `GPUMatchSimulator.simulate(n_sims)`.
- Print win-rate summary + save results to CSV.

---

## 9. Roadmap / future work

- **Player-level simulation on GPU** (extend tables to batter/bowler ids; see [`playersim.py`](playersim.py)).
- **Test match declaration logic** and rain interruptions.
- **PyTorch backend** for machines without CuPy/CUDA but with a GPU.
- **Super-over tiebreaker**.
- **Home advantage weighting** (already present in CPU sim — port the `batadv/bowladv` blend).

---

## 10. Usage example

```bash
python run_gpu_sim.py \
    --teams "Australia" "India" \
    --matchtype T20 \
    --from-date 2015-01-01 --to-date 2024-12-31 \
    --simulations 100000 \
    --database /path/to/cricsheet.zip
```

Output: a DataFrame with `Innings 1/2 Team/Wickets/Score/Overs` and `Winner`, plus a printed win-rate summary.
