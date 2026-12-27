# Plan: Fix budget exhaustion with a data-calibrated declaration model

Goal: fix the "budget exhaustion" bug in both simulators (`gpu_matchsim.py`,
`player_gpu_matchsim.py`). With a shared 450-over whole-match budget and no
declaration mechanic, innings 1–2 consume ~95% of the budget, the fourth innings
gets ~20 overs, the side batting 4th can never be all out, and the side batting
1st/3rd is forced to a ~0% win rate.

Solution: a declaration model P(declare) calibrated from real innings data —
teams declare when they have a lead and enough time, which is exactly the
mechanism that frees overs for the fourth innings in real cricket.

## Design decisions (settled)

1. **All four innings positions are a table dimension.** No structural
   assumption that only the side batting 1st/3rd declares — a side batting 2nd
   can declare if it has scored enough for a big enough lead. The data decides;
   rare position-2 cells are handled by the hierarchical fallback, not by
   assumption.
2. **Observation unit = one over of one innings (per-over hazard).**
   Each over contributes the discrete state at that moment —
   (innings position, lead/own-score bin, remaining-overs bin) — and a binary
   outcome "did a declaration occur at the end of this over?" (true for exactly
   one over per declared innings). This is discrete-time survival/hazard
   modelling and uses the evolving state variables correctly. The innings-level
   behaviour emerges: P(declare somewhere in the innings) = 1 − ∏ₜ(1 − hₜ).
3. **Fixed bin grid (user-specified), identical for the build script and the
   simulator:**
   - Lead / own-score bins: 50-run bins, 0–600 → 12 bins
     ([0,50), [50,100), …, [550,600]).
   - Remaining-overs bins: 50-over bins, 450–0 → 9 bins
     ([400,450), [350,400), …, [0,50)).
   - Innings position: 1–4 → 4 levels.
   - Total table: 4 × 12 × 9 = 432 cells.
   - Out-of-grid values (negative lead while chasing, scores > 600, > 450
     remaining) are **clamped into the edge bins** (catch-all), mirroring the
     existing `ProbTableBuilder` catch-all-bin convention.
   - "Lead" semantics per position: position 1 → own score (opposition has not
     batted, so the lead dimension degenerates to a score bin); positions 2–4 →
     own aggregate − opposition aggregate at that over (clamped to ≥ 0 for
     binning). Semantics never mix across positions because position is a
     table dimension.
4. **Table is global (all teams), built once, shipped hardcoded in the repo as
   a pickle.** The simulator never builds it at runtime; it loads the pickle.
   A regeneration script is committed so the pickle is reproducible.

## Step 0 — Data audit (read-only)

Tabulate, from the full database (all teams, all years, multi-day formats):
- Declarations per (position, lead bin, remaining-overs bin) on the fixed grid.
- Coverage: exposure (over-count) per cell; identify cells below the fallback
  threshold.
- Sanity-check position-2 declaration frequency empirically (expect rare but
  non-zero; the fallback handles it either way).
- Decide the fallback threshold (default: same policy as `ProbTableBuilder`'s
  existing threshold fallback).

## Step 1 — Declaration event extraction

New extraction (in `cricketstats.py` or the build script):
- From `search.inningsresult` we already have: MatchID, innings position
  ("Innings"), final overs ("Overs"), final score ("Score"), "Declared" flag.
- Lead at each over requires ball-level data: cumulative opposition runs at
  over *t* during our innings. `ballresult` carries per-ball innings runs, so
  cumulative sums per innings give this cheaply (innings alternate, so the
  opposition aggregate is fixed during our innings).
- Output: one row per over-observation (or compressed per-innings run-length
  form): (position, lead_bin, remaining_overs_bin, declared_this_over).

## Step 2 — Build script + committed pickle

New script, e.g. `tools/build_declaration_table.py` (or
`cricketstats/build_declaration_table.py`):
- Reads the full database (all teams — not filtered by the user's
  from_date/to_date), builds the count tensor (4, 12, 9): events and exposure
  per cell.
- Computes per-cell hazard h = events / exposure, applying the hierarchical
  fallback for thin cells:
  1. cell's own rate if exposure ≥ threshold;
  2. else pool lead bins within (position, overs-bin);
  3. else pool overs-bins within position;
  4. else the global multi-day rate.
- Writes `cricketstats/data/declaration_table.pkl` containing: the bin-edge
  grid (so the simulator never hardcodes edges separately), the hazard array,
  raw event/exposure counts (transparency + future re-derivation), and metadata
  (build date, source DB, totals).
- The pickle is committed to the repo ("hardcoded" distribution). Pickle caveat:
  Python/numpy-version sensitivity — the loader must fail gracefully (see
  Step 3) and the regeneration script is the source of truth.

## Step 3 — Simulator integration (both simulators)

- `PlayerGPUMatchSimulator.__init__` (`player_gpu_matchsim.py`) and
  `GPUMatchSimulator.__init__` (`gpu_matchsim.py`) load the pickle when the
  match type is multi-day (Test/MDM) and the model is enabled. If the pickle is
  missing/corrupt: warn once and fall back to current behaviour (no
  declarations) — never crash.
- In `_simulate_innings` (both files) and the Numba kernel path
  (`gpu_matchsim.py` ~line 866): at each over boundary (where `draw_break` is
  already checked), compute the current state (position, lead/own-score bin,
  remaining-overs bin) → look up hazard h → sample Bernoulli(h) per active sim →
  if it fires, the innings ends at that over, exactly like an all-out.
- The same binning function is used by the build script and the simulator so
  training/serving grids cannot drift (single source of truth: the grid stored
  in the pickle).
- Budget carry-over needs no new machinery: existing
  `over_cap = budget − overs_before` already gives freed time to later innings.
  This is what fixes the bug — declarations in innings 1–3 stop the first sides
  from eating 360+ overs, the fourth innings gets realistic length, and the side
  batting 1st/3rd can actually bowl the opposition out.
- Winner logic unchanged (declaration only changes when innings end).

## Step 4 — Plumbing / API

- `run_player_sim.py` (`make_player_simulator`, `simulate`,
  `simulate_custom_teams`) and `run_gpu_sim.py` equivalents gain an optional
  `declare_model` flag (default: on for Test/MDM once validated; opt-in during
  validation).
- No user-facing data requirements change: the model ships with the package, so
  custom-team and full-population runs both benefit without extra arguments.

## Step 5 — Validation

1. Synthetic unit test: tiny DB with known declaration pattern → build script
   reproduces the hazard table.
2. Calibration vs. real data: simulated innings-overs distributions and
   declaration counts vs. actual (2026: 16/34 Test, 75/223 MDM matches have
   declarations); win/draw split vs. real Test baselines (~30–35% each side,
   draws ~30–35%).
3. Regression: T20/ODI paths bit-identical; fixed `inningsorder` honoured;
   toss fix intact; CPU/GPU parity.
4. Pickle round-trip: loading the committed pickle in a fresh env reproduces
   the table exactly.

## Step 6 — Docs

Docstrings, `EXAMPLES.md`, README: what the declaration model is, that the
table is global/hardcoded, how to regenerate it, and its data requirements.

## Open questions

1. Fallback threshold for thin cells (default: mirror `ProbTableBuilder`).
2. Default-on vs opt-in during the validation phase (suggested: opt-in first,
   flip default after Step 5).
3. Whether to also ship per-format tables (Test vs MDM) later — the current
   plan pools all multi-day innings into one table; position is the only
   format-adjacent dimension.