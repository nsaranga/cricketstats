"""
CLI entry point for the GPU Monte Carlo cricket match simulator.

Loads historical ball-level data via ``cricketstats.search(...).stats(...)``
(the same source used by the CPU simulator), builds conditional probability
tables with ``prob_tables.ProbTableBuilder``, then runs a batched GPU
simulation with ``gpu_matchsim.GPUMatchSimulator``.

Example::

    python run_gpu_sim.py \
        --teams "Australia" "India" \
        --matchtype T20 \
        --from-date 2015-01-01 --to-date 2024-12-31 \
        --simulations 100000 \
        --database /path/to/cricsheet.zip

Output: a results DataFrame (printed summary + optional CSV export).
"""

import argparse
import importlib.util
import os
import sys

# Make sibling modules (prob_tables, gpu_matchsim) importable when run as a script.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from prob_tables import ProbTableBuilder        # noqa: E402
from gpu_matchsim import GPUMatchSimulator      # noqa: E402


def _load_cricketstats():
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


def parse_date(s):
    """Parse YYYY-MM-DD into a (year, month, day) tuple used by cricketstats."""
    y, m, d = s.split("-")
    return int(y), int(m), int(d)


_SEX_MAP = {"men": "male", "women": "female", "male": "male", "female": "female"}


def normalize_sex(sex):
    """Map friendly names (men/women) to the raw gender values in the data."""
    return [_SEX_MAP.get(s, s) for s in sex]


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


def _build_and_simulate(ballresult, args, use_gpu=True):
    """Build conditional probability tables and run the Monte Carlo simulation.

    Returns a results DataFrame. Raises on failure so the caller can fall back.
    """
    builder = ProbTableBuilder(use_gpu=use_gpu)
    builder.extract(ballresult)
    wicketP, scoreP, extrasP = builder.build_tables()
    if use_gpu:
        builder.summary()

    # Pick the engine: GPU (CuPy/ROCm) or CPU (Numba). Both consume the same tables.
    if use_gpu:
        sim = GPUMatchSimulator(
            wicketP, scoreP, extrasP,
            team_ids=builder.team_ids, id_teams=builder.id_teams, use_gpu=True,
            innings_values=builder.innings_values,
        )
        device = "GPU"
    else:
        from numba_matchsim import NumbaMatchSimulator   # lazy: only needed on CPU
        sim = NumbaMatchSimulator(
            wicketP, scoreP, extrasP,
            team_ids=builder.team_ids, id_teams=builder.id_teams,
            innings_values=builder.innings_values,
        )
        device = "CPU (Numba)"

    print(f"[run_gpu_sim] Simulating {args.simulations} matches on {device} ...")
    return sim.simulate(
        n_sims=args.simulations, matchtype=args.matchtype,
        team_a=args.teams[0], team_b=args.teams[1], seed=args.seed,
    )


def main():
    parser = argparse.ArgumentParser(description="GPU Monte Carlo cricket match simulator.")
    parser.add_argument("--teams", nargs=2, required=True, metavar=("TEAM_A", "TEAM_B"))
    parser.add_argument("--matchtype", default="T20", choices=["T20", "ODI", "ODM"])
    parser.add_argument("--from-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--to-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--database", required=True, help="Path to cricsheet .zip or folder.")
    parser.add_argument("--simulations", type=int, default=10_000)
    parser.add_argument("--sex", nargs="+", default=["men"],
                        choices=["men", "women", "male", "female"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cpu", action="store_true",
                        help="Force NumPy (CPU) instead of CuPy/ROCm GPU.")
    parser.add_argument("--output", default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    # 1. Load historical ball-level data for the two teams.
    print(f"[run_gpu_sim] Loading stats for {args.teams} ({args.matchtype}) ...")
    cs = _load_cricketstats()
    search = cs.search(teams=args.teams)
    search.stats(
        database=args.database,
        from_date=parse_date(args.from_date),
        to_date=parse_date(args.to_date),
        matchtype=[args.matchtype],
        betweenovers=[], innings=[], sex=normalize_sex(args.sex),
        playersteams=[], oppositionbatters=[], oppositionbowlers=[],
        oppositionteams=[], venue=[], event=[], matchresult=[], superover=None,
        battingposition=[], bowlingposition=[], fielders=[], sumstats=False,
    )

    ballresult = search.ballresult
    if ballresult is None or len(ballresult) == 0:
        print("[run_gpu_sim] No ball-level data found. Check teams/dates/database.")
        return

    # 2-3. Build tables + simulate; auto-fall back to CPU if GPU fails.
    use_gpu = not args.cpu
    final_use_gpu = False
    try:
        results = _build_and_simulate(ballresult, args, use_gpu=use_gpu)
        final_use_gpu = use_gpu
    except Exception as e:
        if use_gpu:
            print(f"\n[run_gpu_sim] GPU build/sim failed ({type(e).__name__}: {str(e)[:200]}).")
            print("[run_gpu_sim] Falling back to NumPy (CPU) ...")
            results = _build_and_simulate(ballresult, args, use_gpu=False)
        else:
            raise

    # 4. Summary + optional export.
    print("\n=== Win-rate summary ===")
    wins = results["Winner"].value_counts()
    total = len(results)
    for team in args.teams:
        if team in wins.index:
            print(f"  {team}: {wins[team]} ({100 * wins[team] / total:.2f}%)")
    if "Tie" in wins.index:
        print(f"  Tie:   {wins['Tie']} ({100 * wins['Tie'] / total:.2f}%)")

    avg = results.groupby("Winner")[["Innings 1 Score", "Innings 2 Score"]].mean().round()
    print("\n=== Mean scores by winner ===")
    print(avg.to_string())

    if args.output:
        results.to_csv(args.output, index=False)
        print(f"\n[run_gpu_sim] Results written to {args.output}")

    # Release GPU resources cleanly before exit (avoids ROCm signal-leak warning).
    if final_use_gpu:
        _gpu_cleanup()


if __name__ == "__main__":
    main()
