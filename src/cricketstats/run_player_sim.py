"""
Entry point for the **player-based** Monte Carlo cricket match simulator.

Same data pipeline and CLI as ``run_gpu_sim.py``, but builds per-*player*
probability tables via ``prob_tables.ProbTableBuilder.build_player_tables``
and simulates with ``player_gpu_matchsim.PlayerGPUMatchSimulator`` (GPU or
vectorised NumPy) or, for ``use_gpu=False``, the Numba-compiled
``player_gpu_matchsim.NumbaPlayerMatchSimulator`` (~20-75x the NumPy path,
distributionally equivalent; RNG streams differ per engine). Every ball
outcome is conditioned on the individual batter on strike and the individual
bowler facing them (their empirical distributions combined multiplicatively,
i.e. P(outcome) ∝ P_batter(outcome) * P_bowler(outcome)).

Command line::

    export ROCM_HOME=/opt/rocm   # only needed for GPU
    python run_player_sim.py \
        --teams "Australia" "India" --matchtype T20 \
        --from-date 2015-01-01 --to-date 2024-12-31 \
        --simulations 100000 \
        --database /home/saranga/Downloads/all_json

Jupyter notebook (same functions, callable directly)::

    import sys
    sys.path.insert(0, "/home/saranga/gitrepos/cricketstats/src/cricketstats")
    from run_player_sim import simulate
    results = simulate(teams=["Australia", "India"], matchtype="T20",
                      n_sims=100_000,
                      database="/home/saranga/Downloads/all_json")

Custom teams: pass a *dict* of team rosters instead of a list
of two team names, and optionally per-team ``bowler_weights`` summing to 1::

    teams = {
        "England": {"battingorder": ["JJ Roy", "JC Buttler", ...],
                    "bowlers": ["AU Rashid", "DJ Willey", ...]},
        "South Africa": {"battingorder": ["Q de Kock", ...],
                         "bowlers": ["K Rabada", ...]},
    }
    # optional weighting of how much each bowler's historical record
    # contributes to the over outcome (must sum to 1 per team):
    weights = {"England": {"AU Rashid": 0.4, "DJ Willey": 0.2, ...}, ...}
    results = simulate(teams=teams, matchtype="T20", n_sims=10_000,
                      bowler_weights=weights,
                      database="/home/saranga/Downloads/all_json")

The probability tables are then constructed from exactly the players listed
in ``teams``: each team's batting order is used verbatim, and the bowler
marginals/usage are restricted to the listed bowlers (players with no or
thin history fall back to their team's pooled distribution).

Match types T20/ODI/ODM simulate 2 innings; ``"Test"``/``"MDM"`` simulate 4
innings with a shared 450-over whole-match budget (draws possible). Related
formats are searched together (T20 sims also search T20Is; ODI/ODM and
Test/MDM search each other — see ``run_gpu_sim.MATCHTYPE_MERGE``). The
match-progression logic (targets, over caps, run-rate break heuristic,
innings order, winner rules) is identical to the team simulator; only the
per-ball probability lookup differs.
"""

import argparse
import os
import sys

# Make sibling modules importable when this module is imported from anywhere.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
for _p in (_HERE, _PARENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prob_tables import ProbTableBuilder                      # noqa: E402
from player_gpu_matchsim import (PlayerGPUMatchSimulator,      # noqa: E402
                                 NumbaPlayerMatchSimulator)
# Reuse the data-loading / summary / CLI plumbing from the team runner.
from run_gpu_sim import (load_ballresult, print_summary,         # noqa: E402
                         _gpu_cleanup)


def make_player_simulator(ballresult, use_gpu=True, teams=None,
                          bowler_weights=None, declare_model=False):
    """Extract ball data and build the player-based tables + simulator.

    Parameters
    ----------
    teams : list or dict, optional
        ``None``/list of two team names builds the full-population player
        tables; a *dict* of custom team rosters (``{team: {"battingorder":
        [...], "bowlers": [...]}}``) builds tables restricted to those players
        via ``ProbTableBuilder.build_custom_player_tables``.
    bowler_weights : dict, optional
        ``{team -> {bowler: weight}}`` (or list per team) summing to 1; defines
        how much each listed bowler's historical record contributes to the
        bowling side's over-outcome distribution (custom teams only).
    declare_model : bool
        Enable the data-calibrated declaration model for multi-day formats
        (see ``declaration_model``); defaults to off here — the ``simulate``
        entry point turns it on automatically for Test/MDM.

    Returns ``(simulator, device_label)`` where ``simulator.simulate(...)``
    has the same signature as ``GPUMatchSimulator.simulate``.
    """
    builder = ProbTableBuilder(use_gpu=use_gpu)
    builder.extract(ballresult)
    if isinstance(teams, dict):
        tables = builder.build_custom_player_tables(teams,
                                                   bowler_weights=bowler_weights)
    else:
        tables = builder.build_player_tables()

    if use_gpu:
        sim = PlayerGPUMatchSimulator(
            tables,
            team_ids=builder.team_ids,
            id_teams=builder.id_teams,
            use_gpu=True,
            declare_model=declare_model,
        )
    else:
        # CPU: numba-compiled per-match kernels (prange over simulations),
        # distributionally equivalent to the numpy path but ~20-75x faster;
        # the RNG stream differs per engine, so seeds are only reproducible
        # within an engine.
        sim = NumbaPlayerMatchSimulator(
            tables,
            team_ids=builder.team_ids,
            id_teams=builder.id_teams,
            declare_model=declare_model,
        )
    if declare_model and sim.declare_H is None:
        print("[run_player_sim] WARNING: declaration model requested but the "
              "table pickle is unavailable; multi-day matches will not declare.")
    device = "GPU" if use_gpu else "CPU (Numba)"
    print(f"[run_player_sim] Batter table: {tables['wicketBatterP'].shape} "
          f"| Bowler wicket table: {tables['wicketBowlerP'].shape}")
    return sim, device


def simulate(ballresult=None, teams=None, matchtype="T20", n_sims=10_000,
             seed=None, use_gpu=True, from_date=None, to_date=None,
             database=None, sex=("men",), inningsorder=None,
             bowler_weights=None, declare_model=None):
    """Run the player-based Monte Carlo simulation end-to-end.

    ``teams`` may be a list of two team names (full-population player tables)
    or a **dict of custom team rosters** (tables built from exactly the
    listed players; see ``simulate_custom_teams``). If ``ballresult`` is not
    supplied it is loaded first (``teams`` is then required). Falls back to
    the NumPy/CPU engine automatically if the GPU engine fails to build or
    run.

    ``declare_model``: None (default) enables the data-calibrated declaration
    model automatically for the multi-day formats (Test/MDM) — this is what
    frees overs for the fourth innings (see ``declaration_model`` and
    ``BUDGET_FIX_PLAN.md``); pass ``declare_model=False`` to disable it.
    """
    if declare_model is None:
        declare_model = matchtype in ("Test", "MDM")
    custom_teams = teams if isinstance(teams, dict) else None
    load_teams = teams
    if custom_teams is not None:
        if len(custom_teams) != 2:
            raise ValueError(
                "Custom-teams simulation needs exactly two teams in the "
                f"teams dict; got {list(custom_teams)}"
            )
        if ballresult is None:
            load_teams = list(custom_teams.keys())

    if ballresult is None:
        if load_teams is None:
            raise ValueError("Provide either ballresult or teams.")
        print(f"[run_player_sim] Loading stats for {list(load_teams)} ({matchtype}) ...")
        ballresult = load_ballresult(
            load_teams, matchtype=matchtype, from_date=from_date, to_date=to_date,
            database=database, sex=sex,
        )
        if ballresult is None or len(ballresult) == 0:
            raise ValueError("No ball-level data found. Check teams/dates/database.")

    team_a, team_b = (list(custom_teams.keys()) if custom_teams is not None else
                      (list(teams) if teams is not None else
                       (list(dict.fromkeys(
                           list(ballresult["Batting Team"].unique()) +
                           list(ballresult["Bowling Team"].unique())))[:2])))

    try:
        sim, device = make_player_simulator(ballresult, use_gpu=use_gpu,
                                            teams=teams,
                                            bowler_weights=bowler_weights,
                                            declare_model=declare_model)
    except Exception as e:
        if use_gpu:
            print(f"\n[run_player_sim] GPU build/sim failed ({type(e).__name__}: "
                  f"{str(e)[:200]}).")
            print("[run_player_sim] Falling back to NumPy (CPU) ...")
            sim, device = make_player_simulator(ballresult, use_gpu=False,
                                                declare_model=declare_model)
        else:
            raise

    print(f"[run_player_sim] Simulating {n_sims} matches on {device} ...")
    return sim.simulate(n_sims=n_sims, matchtype=matchtype,
                        team_a=team_a, team_b=team_b, seed=seed,
                        inningsorder=inningsorder)


def simulate_custom_teams(teams, matchtype="T20", n_sims=10_000,
                         bowler_weights=None, seed=None, use_gpu=True,
                         from_date=None, to_date=None, database=None,
                         sex=("men",), inningsorder=None,
                         declare_model=None):
    """Simulate a match between two *custom* team rosters (notebook-friendly).

    Parameters
    ----------
    teams : dict
        ``{team_name: {"battingorder": [...], "bowlers": [...]}}`` with
        exactly two teams. Each team's batting order is used verbatim and the
        probability tables are constructed from exactly these players' historical
        records. Each team may also carry a ``"bowler_weights"`` key.
    bowler_weights : dict, optional
        ``{team_name: {bowler_name: weight}}`` (or a list aligned with the
        team's ``bowlers``); weights must sum to 1 per team and define how much
        each bowler's historical record contributes to the over outcome.
    """
    return simulate(ballresult=None, teams=teams, matchtype=matchtype,
                    n_sims=n_sims, seed=seed, use_gpu=use_gpu,
                    from_date=from_date, to_date=to_date, database=database,
                    sex=sex, inningsorder=inningsorder,
                    bowler_weights=bowler_weights, declare_model=declare_model)


def main():
    parser = argparse.ArgumentParser(
        description="Player-based Monte Carlo cricket match simulator.")
    parser.add_argument("--teams", nargs=2, required=True,
                        metavar=("TEAM_A", "TEAM_B"))
    parser.add_argument("--matchtype", default="T20",
                        choices=["T20", "ODI", "ODM", "Test", "MDM"])
    parser.add_argument("--inningsorder", nargs=2, default=None,
                        metavar=("TEAM_A", "TEAM_B"),
                        help="Fix the batting order for every match "
                             "(2-team orders are expanded to 4 for Test/MDM).")
    parser.add_argument("--from-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--to-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--database", required=True,
                        help="Path to cricsheet .zip or folder.")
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

    print(f"[run_player_sim] Loading stats for {teams} ({args.matchtype}) ...")
    ballresult = load_ballresult(
        teams, matchtype=args.matchtype, from_date=args.from_date,
        to_date=args.to_date, database=args.database, sex=args.sex,
    )

    if ballresult is None or len(ballresult) == 0:
        print("[run_player_sim] No ball-level data found. Check teams/dates/database.")
        return

    results = simulate(
        ballresult=ballresult, teams=teams, matchtype=args.matchtype,
        n_sims=args.simulations, seed=args.seed, use_gpu=not args.cpu,
        inningsorder=args.inningsorder,
        declare_model=False if args.no_declare_model else None,
    )

    print_summary(results, teams=teams)

    if args.output:
        results.to_csv(args.output, index=False)
        print(f"\n[run_player_sim] Results written to {args.output}")

    _gpu_cleanup()


if __name__ == "__main__":
    main()