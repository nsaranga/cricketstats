"""
Entry point for the Monte Carlo cricket match simulator (GPU or Numba/CPU).

Loads historical ball-level data via ``cricketstats.search(...).stats(...)``
(the same source used by the CPU simulator), builds conditional probability
tables with ``prob_tables.ProbTableBuilder``, then runs a batched simulation
with ``gpu_matchsim.GPUMatchSimulator`` (CuPy/ROCm) or
``gpu_matchsim.NumbaMatchSimulator`` (Numba, threaded CPU).

Command line::

    python run_gpu_sim.py \
        --teams "Australia" "India" \
        --matchtype T20 \
        --from-date 2015-01-01 --to-date 2024-12-31 \
        --simulations 100000 \
        --database /path/to/cricsheet.zip

Jupyter notebook (same functions, callable directly)::

    from run_gpu_sim import simulate
    results = simulate(teams=["Australia", "India"], matchtype="T20",
                      n_sims=100_000, database="/path/to/all_json")

    # or step by step:
    from run_gpu_sim import load_ballresult, make_simulator
    ballresult = load_ballresult(["Australia", "India"], database="...")
    sim, device = make_simulator(ballresult, use_gpu=False)   # Numba engine
    results = sim.simulate(n_sims=100_000, matchtype="T20",
                           team_a="Australia", team_b="India")

Match types T20/ODI/ODM simulate 2 innings; ``"Test"``/``"MDM"`` simulate 4
innings with a shared 450-over whole-match budget (draws possible).
``simulate(..., inningsorder=[...])`` fixes the batting order for every
simulation instead of using the per-simulation random toss.

Output: a results DataFrame (printed summary + optional CSV export).
"""

import argparse
import os
import sys
from datetime import date

# Make sibling modules (prob_tables, gpu_matchsim, player_gpu_matchsim) importable
# when this module is imported from anywhere (script, notebook, other cwd).
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from prob_tables import ProbTableBuilder        # noqa: E402
from gpu_matchsim import (GPUMatchSimulator,    # noqa: E402
                          NumbaMatchSimulator)

# Environment variable consulted when no database path is given explicitly
# (handy in notebooks: export CRICKETSTATS_DATABASE=/path/to/all_json).
DATABASE_ENV_VAR = "CRICKETSTATS_DATABASE"


def load_cricketstats():
    """Return the ``cricketstats.cricketstats`` module (which has ``.search``).

    The package directory and its main module share the name ``cricketstats``,
    so a plain import can collide when run from inside the source tree, and the
    internal ``from cricketstats import statsprocessor`` then hits a circular
    import. We register a synthetic *package* (with ``__path__``) so all sibling
    imports resolve through normal import machinery.
    """
    # Fast path: already available as a proper package.
    try:
        import cricketstats.cricketstats as cs_mod
        return cs_mod
    except Exception:
        pass

    # Fallback: register a synthetic package pointing at this directory.
    print("Loading cricketstats has fallen back to registering synthetic package.")
    import types
    pkg = sys.modules.get("cricketstats")
    if pkg is None or not hasattr(pkg, "__path__"):
        sys.modules.pop("cricketstats", None)   # drop any partially-initialised entry
        pkg = types.ModuleType("cricketstats")
        pkg.__path__ = [_HERE]
        sys.modules["cricketstats"] = pkg

    import cricketstats.cricketstats as cs_mod
    return cs_mod


# Backwards-compatible private alias.
_load_cricketstats = load_cricketstats


def parse_date(value):
    """Parse a date into the (year, month, day) tuple used by cricketstats.

    Accepts either a ``"YYYY-MM-DD"`` string or an already-split
    ``(year, month, day)`` tuple/list.
    """
    if isinstance(value, (tuple, list)):
        y, m, d = value
        return int(y), int(m), int(d)
    y, m, d = str(value).split("-")
    return int(y), int(m), int(d)


_SEX_MAP = {"men": "male", "women": "female", "male": "male", "female": "female"}

# User-facing match types map onto the raw "Match Type" index keys: T20 sims
# also search T20Is (cricsheet indexes these under "IT20"), and ODI/ODM and
# Test/MDM each search both raw values together (see ``load_ballresult``).
MATCHTYPE_MERGE = {
    "T20": ["T20", "IT20"],
    "ODI": ["ODI", "ODM"],
    "ODM": ["ODI", "ODM"],
    "Test": ["Test", "MDM"],
    "MDM": ["Test", "MDM"],
}


def normalize_sex(sex):
    """Map friendly names (men/women) to the raw gender values in the data."""
    return [_SEX_MAP.get(s, s) for s in sex]


def _resolve_database(database):
    """Resolve the cricsheet database path (argument, else environment variable)."""
    if database is not None:
        return database
    env = os.environ.get(DATABASE_ENV_VAR)
    if env:
        return env
    raise ValueError(
        f"No cricsheet database given. Pass database=<path> (a .zip or folder) "
        f"or set the {DATABASE_ENV_VAR} environment variable."
    )


def load_ballresult(teams, matchtype="T20", from_date=None, to_date=None,
                    database=None, sex=("men",), matchindexfile=None,
                    playerindexfile=None):
    """Load historical ball-level data for two teams via ``cricketstats``.

    Parameters
    ----------
    teams : list of str
        The two team names to filter on, e.g. ``["Australia", "India"]``.
    matchtype : str
        ``"T20"``, ``"ODI"``, ``"ODM"``, ``"Test"`` or ``"MDM"``.
        Related formats are merged via ``MATCHTYPE_MERGE``: T20 sims also
        include T20Is; ODI/ODM and Test/MDM each search both raw values.
    from_date, to_date : str or tuple, optional
        ``"YYYY-MM-DD"`` strings or ``(year, month, day)`` tuples. Default to
        2000-01-01 through today.
    database : str, optional
        Path to the cricsheet .zip or folder. Falls back to the
        ``CRICKETSTATS_DATABASE`` environment variable.
    sex : list of str
        ``"men"``/``"women"`` (or raw ``"male"``/``"female"``).
    matchindexfile : str, optional
        Directory holding ``matchindex.json`` (default: the package directory).
        Passed through to ``cricketstats.search().stats()``.
    playerindexfile : str, optional
        Path to ``playerindex.json`` (default: the package directory).
        Passed through to ``cricketstats.search().stats()``.

    Returns
    -------
    pandas.DataFrame or None
        The ``search.ballresult`` frame (None if no matches matched).
    """
    teams = list(teams)
    if len(teams) != 2:
        raise ValueError(f"Exactly two teams are required, got {teams}")
    if from_date is None:
        from_date = (2000, 1, 1)
    if to_date is None:
        to_date = (date.today().year, date.today().month, date.today().day)

    cs = load_cricketstats()
    search = cs.search(teams=teams)
    search.stats(
        database=_resolve_database(database),
        from_date=parse_date(from_date),
        to_date=parse_date(to_date),
        matchtype=MATCHTYPE_MERGE.get(matchtype, [matchtype]),
        betweenovers=[], innings=[], sex=normalize_sex(sex),
        playersteams=[], oppositionbatters=[], oppositionbowlers=[],
        oppositionteams=[], venue=[], event=[], matchresult=[], superover=None,
        battingposition=[], bowlingposition=[], fielders=[], sumstats=False,
        playerindexfile=playerindexfile, matchindexfile=matchindexfile,
    )
    return search.ballresult


def _gpu_cleanup():
    """Explicitly release GPU resources before exit.

    Synchronises the device and frees CuPy's memory pool so ROCm does not
    report unreleased HSA signals (``Resource leak detected by
    SharedSignalPool``) at process teardown. Safe to call even if it is a no-op.
    """
    try:
        import cupy as cp
        cp.cuda.Device.synchronize()
        pool = cp.get_default_memory_pool()
        if pool is not None:
            pool.free_all_blocks()
    except Exception:
        pass


def make_simulator(ballresult, use_gpu=True, matchtype=None,
                   declare_model=None):
    """Build conditional probability tables and instantiate the chosen engine.

    Parameters
    ----------
    ballresult : pandas.DataFrame
        Ball-level data (from ``load_ballresult``).
    use_gpu : bool
        True for the CuPy/ROCm GPU engine, False for the Numba CPU engine.
    matchtype : str, optional
        ``"Test"``/``"MDM"`` floor the table over-axis at 200 overs (Test
        matches play ~200 overs per side); other types build as usual.
    declare_model : bool or None
        Enable the data-calibrated declaration model for multi-day formats
        (see ``declaration_model``). None (default) enables it automatically
        for Test/MDM; pass ``declare_model=False`` to disable.

    Returns
    -------
    (simulator, device_label) : tuple
        ``sim`` has a ``.simulate(n_sims, matchtype, team_a, team_b, seed,
        inningsorder)`` method returning the results DataFrame.
    """
    if declare_model is None:
        declare_model = matchtype in ("Test", "MDM")
    builder = ProbTableBuilder(use_gpu=use_gpu)
    builder.extract(ballresult)
    builder.build_tables(matchtype=matchtype)
    if use_gpu:
        builder.summary()

    # Pick the engine: GPU (CuPy/ROCm) or CPU (Numba). Both consume the same tables.
    if use_gpu:
        sim = GPUMatchSimulator(
            builder.wicketP, builder.scoreP, builder.extrasP,
            team_ids=builder.team_ids, id_teams=builder.id_teams, use_gpu=True,
            innings_values=builder.innings_values,
            declare_model=declare_model,
        )
        device = "GPU"
    else:
        sim = NumbaMatchSimulator(
            builder.wicketP, builder.scoreP, builder.extrasP,
            team_ids=builder.team_ids, id_teams=builder.id_teams,
            innings_values=builder.innings_values,
            declare_model=declare_model,
        )
        device = "CPU (Numba)"

    _active = getattr(sim, "_use_declare", 1) == 1 \
        and getattr(sim, "declare_H", None) is not None
    if declare_model and not _active:
        print("[run_gpu_sim] WARNING: declaration model requested but the "
              "table pickle is unavailable; multi-day matches will not declare.")

    return sim, device


def simulate(ballresult=None, teams=None, matchtype="T20", n_sims=10_000,
             seed=None, use_gpu=True, from_date=None, to_date=None,
             database=None, sex=("men",), inningsorder=None,
             declare_model=None):
    """Run the Monte Carlo simulation end-to-end. Notebook-friendly one-call API.

    If ``ballresult`` is not supplied it is loaded first (``teams`` is then
    required). Falls back to the Numba/CPU engine automatically if the GPU
    engine fails to build or run.

    ``matchtype`` ``"Test"``/``"MDM"`` simulate a 4-innings multi-day game
    (shared 450-over budget; draws possible). ``inningsorder`` fixes the
    batting order for every simulation.

    ``declare_model``: None (default) enables the data-calibrated declaration
    model automatically for the multi-day formats (Test/MDM) — this is what
    frees overs for the fourth innings (see ``declaration_model`` and
    ``BUDGET_FIX_PLAN.md``); pass ``declare_model=False`` to disable it.

    Returns a pandas DataFrame matching the ``simresults`` schema:
    Innings 1/2 Team/Wickets/Score/Overs plus Winner (Innings 3/4 columns are
    added for Test/MDM).
    """
    if ballresult is None:
        if teams is None:
            raise ValueError("Provide either ballresult or teams.")
        print(f"[run_gpu_sim] Loading stats for {list(teams)} ({matchtype}) ...")
        ballresult = load_ballresult(
            teams, matchtype=matchtype, from_date=from_date, to_date=to_date,
            database=database, sex=sex,
        )
        if ballresult is None or len(ballresult) == 0:
            raise ValueError("No ball-level data found. Check teams/dates/database.")

    team_a, team_b = (list(teams) if teams is not None else
                      (list(dict.fromkeys(
                          list(ballresult["Batting Team"].unique()) +
                          list(ballresult["Bowling Team"].unique())))[:2]))

    try:
        sim, device = make_simulator(ballresult, use_gpu=use_gpu,
                                     matchtype=matchtype,
                                     declare_model=declare_model)
    except Exception as e:
        if use_gpu:
            print(f"\n[run_gpu_sim] GPU build/sim failed ({type(e).__name__}: {str(e)[:200]}).")
            print("[run_gpu_sim] Falling back to NumPy (CPU) ...")
            sim, device = make_simulator(ballresult, use_gpu=False,
                                         matchtype=matchtype,
                                         declare_model=declare_model)
        else:
            raise

    print(f"[run_gpu_sim] Simulating {n_sims} matches on {device} ...")
    return sim.simulate(n_sims=n_sims, matchtype=matchtype,
                        team_a=team_a, team_b=team_b, seed=seed,
                        inningsorder=inningsorder)


def print_summary(results, teams=None):
    """Print the win-rate and mean-score summary for a results DataFrame."""
    print("\n=== Win-rate summary ===")
    wins = results["Winner"].value_counts()
    total = len(results)
    if teams is None:
        teams = [t for t in wins.index if t not in ("Tie", "Draw")]
    for team in teams:
        if team in wins.index:
            print(f"  {team}: {wins[team]} ({100 * wins[team] / total:.2f}%)")
    if "Tie" in wins.index:
        print(f"  Tie:   {wins['Tie']} ({100 * wins['Tie'] / total:.2f}%)")
    if "Draw" in wins.index:
        print(f"  Draw:  {wins['Draw']} ({100 * wins['Draw'] / total:.2f}%)")

    score_cols = [c for c in results.columns if c.endswith(" Score")]
    avg = results.groupby("Winner")[score_cols].mean().round()
    print("\n=== Mean scores by winner ===")
    print(avg.to_string())


def main():
    parser = argparse.ArgumentParser(description="GPU Monte Carlo cricket match simulator.")
    parser.add_argument("--teams", nargs=2, required=True, metavar=("TEAM_A", "TEAM_B"))
    parser.add_argument("--matchtype", default="T20",
                        choices=["T20", "ODI", "ODM", "Test", "MDM"])
    parser.add_argument("--inningsorder", nargs=2, default=None,
                        metavar=("TEAM_A", "TEAM_B"),
                        help="Fix the batting order for every match (e.g. "
                             "--inningsorder Australia India); 2-team orders "
                             "are expanded to 4 for Test/MDM.")
    parser.add_argument("--from-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--to-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--database", required=True, help="Path to cricsheet .zip or folder.")
    parser.add_argument("--simulations", type=int, default=10_000)
    parser.add_argument("--sex", nargs="+", default=["men"],
                        choices=["men", "women", "male", "female"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-declare-model", action="store_true",
                        help="Disable the data-calibrated declaration model "
                             "(multi-day formats use it by default).")
    parser.add_argument("--cpu", action="store_true",
                        help="Force NumPy (CPU) instead of CuPy/ROCm GPU.")
    parser.add_argument("--output", default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    teams = list(args.teams)

    # 1. Load historical ball-level data for the two teams.
    print(f"[run_gpu_sim] Loading stats for {teams} ({args.matchtype}) ...")
    ballresult = load_ballresult(
        teams, matchtype=args.matchtype, from_date=args.from_date,
        to_date=args.to_date, database=args.database, sex=args.sex,
    )

    if ballresult is None or len(ballresult) == 0:
        print("[run_gpu_sim] No ball-level data found. Check teams/dates/database.")
        return

    # 2-3. Build tables + simulate; auto-fall back to CPU if GPU fails.
    results = simulate(
        ballresult=ballresult, teams=teams, matchtype=args.matchtype,
        n_sims=args.simulations, seed=args.seed, use_gpu=not args.cpu,
        inningsorder=args.inningsorder,
    )

    # 4. Summary + optional export.
    print_summary(results, teams=teams)

    if args.output:
        results.to_csv(args.output, index=False)
        print(f"\n[run_gpu_sim] Results written to {args.output}")

    # Release GPU resources cleanly before exit (avoids ROCm signal-leak warning).
    # Always called: it is a safe no-op when CuPy is unavailable, and it also
    # frees any GPU memory allocated before a mid-run failure forced the CPU
    # fallback (which is exactly the leak case this cleanup exists to prevent).
    _gpu_cleanup()


if __name__ == "__main__":
    main()