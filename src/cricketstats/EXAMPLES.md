# cricketstats — What the package can do, with examples

`cricketstats` turns a folder (or `.zip`) of [cricsheet.org](https://cricsheet.org)
match JSON files into:

1. **Historical statistics** — filter matches by player, team, date, venue,
   format, result, toss, etc., and collect aggregate, innings-level and
   ball-level statistics into pandas DataFrames.
2. **Team-based match simulations** — Monte Carlo match simulation driven by
   team-level conditional probability tables (GPU-accelerated via CuPy, with a
   NumPy/Numba fallback).
3. **Player-based match simulations** — the same match logic, but every ball
   is conditioned on the *individual* batter on strike and the *individual*
   bowler, combined multiplicatively:
   `P(outcome) ∝ P_batter(outcome) * P_bowler(outcome)`.

All examples below assume the package is importable (e.g. `pip install .` or
running from the parent of the `cricketstats` package directory). The examples
use `database="/home/saranga/Downloads/all_json"` — a folder of cricsheet
JSON files such as `1000851.json`. Substitute your own database path, or set
it once with:

```bash
export CRICKETSTATS_DATABASE=/path/to/cricsheet_json_folder
```

The simulation entry points (`run_gpu_sim`, `run_player_sim`) fall back to
this environment variable automatically.

---

## 1. Getting historical data from cricsheet JSON files

### 1.1 Search and collect statistics

The `cricketstats.search` class filters a database of cricsheet match JSON
files. Create it, call `stats()`, and read the results:

```python
from cricketstats.cricketstats import search

s = search(players=["SM Curran", "GBS Law"], teams=["Australia", "India"])

s.stats(
    database="/home/saranga/Downloads/all_json",
    from_date=(2015, 1, 1),          # (year, month, day)
    to_date=(2024, 12, 31),
    matchtype=["T20"],               # raw cricsheet match type values
    venue=[],                        # [] = no filter; or e.g. ["Eden Gardens"]
    oppositionbatters=[],             # batters these players faced
    oppositionbowlers=[],             # bowlers these players attacked
    matchresult=[],                   # e.g. ["won", "lost", "tie"]
    toss=[],                          # e.g. ["bat", "bowl"]
    sex=None,                        # ["men"] / ["women"] / None = both
    sumstats=False,
)

# Aggregate per-player / per-team statistics (one row per player/team)
print(s.result)
# One row per innings batted
print(s.inningsresult)
# One row per delivery (this is what the simulators consume)
print(s.ballresult)
```

Key `stats()` filters (passing `[]` or `None` disables the filter):

| Filter | Meaning |
|---|---|
| `from_date`, `to_date` | `(year, month, day)` tuples; defaults 2000-01-01 → today |
| `matchtype` | list of raw cricsheet types, e.g. `["T20", "ODI"]` |
| `venue`, `event` | ground / competition name filters |
| `oppositionbatters`, `oppositionbowlers`, `oppositionteams` | restrict to matches against these |
| `matchresult`, `superover`, `toss`, `tossdecision`, `sex` | match-level conditions |
| `battingposition`, `bowlingposition`, `fielders` | player-role conditions |

### 1.2 Aggregate and derived statistics

After `stats()` you can build the usual rate statistics:

```python
# Per-player career summary (games, win%, runs, average, strike rate, ...)
s.sumstats(allgamesplayed=..., allgameswinloss=..., allgamesdrawn=..., playerindex=...)

# Derived rate columns on the collected frames
s.derivedstats()
```

### 1.3 The player index

`playerindexing.index()` builds/refreshes `playerindex.json`, mapping cricsheet
player names to ESPNcricinfo records (fetched over the network, threaded):

```python
from cricketstats.playerindexing import index

index("/path/to/players.csv")   # CSV with 'name' and 'key_cricinfo' columns
```

It only fills fields that are not already set, and writes the result next to
the package as `playerindex.json` (override with `playerindexfile=`).

---

## 2. Team-based match simulation

Team simulations build conditional probability tables from historical
ball-level data and sample matches forward. Tables are built by
`prob_tables.ProbTableBuilder` and consumed by
`gpu_matchsim.GPUMatchSimulator` (CuPy) or `gpu_matchsim.NumbaMatchSimulator`
(NumPy/Numba fallback).

### 2.1 The quick way — `run_gpu_sim.simulate()`

```python
from cricketstats.run_gpu_sim import simulate, print_summary

results = simulate(
    teams=["Australia", "India"],
    matchtype="T20",                # "T20"/"ODI"/"ODM" = 2 innings;
                                     # "Test"/"MDM" = 4 innings, 450-over budget
    n_sims=100_000,
    from_date="2010-01-01",         # or ("year", "month", "day")
    to_date="2024-12-31",
    database="/home/saranga/Downloads/all_json",
    seed=42,                        # reproducible simulations
)

print_summary(results)               # win rates + mean-score summary
# results is a pandas DataFrame: Innings 1/2 Team/Wickets/Score/Overs + Winner
```

Fix the batting order for every simulation (instead of the random toss):

```python
results = simulate(teams=["Australia", "India"], matchtype="T20",
                   inningsorder=["India", "Australia"], n_sims=10_000)
```

### 2.2 From the command line

```bash
python -m cricketstats.run_gpu_sim \
    --teams Australia India --matchtype T20 \
    --from-date 2010-01-01 --to-date 2024-12-31 \
    --database /home/saranga/Downloads/all_json \
    --simulations 100000 --seed 42 --output aus_ind_t20.csv
```

Useful flags: `--matchtype` (T20/ODI/ODM/Test/MDM), `--inningsorder`,
`--sex men women`, `--cpu` (force NumPy/Numba), `--seed`, `--output`.

### 2.3 Manual pipeline (build tables yourself)

Use `run_gpu_sim.load_ballresult` to fetch just the ball-level frame, then
drive the simulator directly:

```python
from cricketstats.run_gpu_sim import load_ballresult, make_simulator

ballresult = load_ballresult(["Australia", "India"], matchtype="T20",
                             from_date="2015-01-01", to_date="2024-12-31")

sim, device = make_simulator(ballresult, use_gpu=True, matchtype="T20")
results = sim.simulate(n_sims=100_000, matchtype="T20",
                       team_a="Australia", team_b="India", seed=1)
```

### 2.4 Match-format notes

* `"T20"` / `"ODI"` / `"ODM"` simulate 2 innings; the chase ends the match.
* `"Test"` / `"MDM"` simulate a 4-innings A-B-A-B match with a shared
  450-over whole-match budget; outcomes can be a win, a loss, a tie or a
  **draw**.
* Related formats are searched together: a T20 simulation also includes T20Is,
  and ODI/Test search both of their raw cricsheet values — see
  `run_gpu_sim.MATCHTYPE_MERGE`.

---

## 3. Player-based match simulation

Player simulations use the same match-progression logic, but the per-ball
probability lookup conditions on the individual batter on strike and the
individual bowler facing them. Each player's empirical distribution is a clean
marginal over their whole history, and the two marginals are combined
multiplicatively:

```
P(outcome | batter, bowler) ∝ P_batter(outcome) * P_bowler(outcome)
```

### 3.1 Simulate between two teams of real players

```python
from cricketstats.run_player_sim import simulate, print_summary

results = simulate(
    teams=["England", "South Africa"],   # rosters come from the data:
                                         # batting order = batters by balls faced
    matchtype="T20",
    n_sims=100_000,
    database="/home/saranga/Downloads/all_json",
)
print_summary(results)
```

### 3.2 Custom teams, with bowler weighting

Pass a *dict* of rosters to control exactly who plays, and optionally weight
how much each listed bowler's history contributes:

```python
from cricketstats.run_player_sim import simulate

teams = {
    "England": {"battingorder": ["JJ Roy", "JC Buttler", "..."],
                "bowlers": ["AU Rashid", "AD Mathews", "..."]},
    "South Africa": {"battingorder": ["Q de Kock", "..."],
                     "bowlers": ["K Rabada", "K Maharaj", "..."]},
}
weights = {   # optional; must sum to 1 per team
    "England": {"AU Rashid": 0.4, "AD Mathews": 0.2, "...": 0.4},
    "South Africa": {"K Rabada": 0.5, "K Maharaj": 0.3, "...": 0.2},
}

results = simulate(teams=teams, matchtype="T20", n_sims=10_000,
                   bowler_weights=weights,
                   database="/home/saranga/Downloads/all_json")
```

Players with little or no history fall back to their team's pooled
distribution.

### 3.3 From the command line

```bash
python -m cricketstats.run_player_sim \
    --teams England "South Africa" --matchtype T20 \
    --from-date 2010-01-01 --to-date 2024-12-31 \
    --database /home/saranga/Downloads/all_json \
    --simulations 100000 --seed 42 --output eng_rsa_t20.csv
```

Same flags as the team simulator (`--cpu` forces NumPy/Numba).

### 3.4 Manual pipeline

```python
from cricketstats.run_player_sim import make_player_simulator
from cricketstats.run_gpu_sim import load_ballresult

ballresult = load_ballresult(["England", "South Africa"], matchtype="T20",
                             from_date="2015-01-01", to_date="2024-12-31")
sim = make_player_simulator(ballresult, use_gpu=True,
                            teams=["England", "South Africa"])
results = sim.simulate(n_sims=100_000, matchtype="T20",
                       team_a="England", team_b="South Africa", seed=1)
```

---

## 4. The building blocks

| Module | Purpose |
|---|---|
| `cricketstats.cricketstats` | `search` class: filter historical matches, collect `result` / `inningsresult` / `ballresult` |
| `cricketstats.playerindexing` | build/refresh `playerindex.json` from an ESPNcricinfo players CSV |
| `cricketstats.statsprocessor` | stat helpers (ratios, first boundary, dot-ball series) |
| `cricketstats.prob_tables` | `ProbTableBuilder`: team tables (`build_team_tables`) and player tables (`build_player_tables`, `build_custom_player_tables`) |
| `cricketstats.gpu_matchsim` | `GPUMatchSimulator` (CuPy) / `NumbaMatchSimulator` team match simulation |
| `cricketstats.player_gpu_matchsim` | `PlayerGPUMatchSimulator` player-level match simulation |
| `cricketstats.run_gpu_sim` | one-call team simulation + CLI |
| `cricketstats.run_player_sim` | one-call player simulation + CLI |

Game-state conditioning (batter *balls faced* and bowler *over-of-the-innings*
bins) is applied automatically by the table builders when the tables are
built with state conditioning enabled (the default for the player simulator),
so early-innings and death-over situations are learned separately.