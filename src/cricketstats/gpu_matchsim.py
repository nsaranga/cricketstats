"""
Team-based Monte Carlo cricket match simulator (GPU/CuPy + Numba/CPU engines).

This module is the single core of the purely team-based match simulator and
contains two interchangeable engines that consume the *same* conditional
probability tables produced by ``prob_tables.ProbTableBuilder``:

* ``GPUMatchSimulator`` — batches all N simulations simultaneously as the
  leading axis of CuPy tensors and samples per-step probability rows with
  vectorised ops. Requires CuPy; there is no NumPy fallback.
* ``NumbaMatchSimulator`` — parallelises across simulations instead: a
  single ``@njit(parallel=True)`` function runs every match in its own
  thread via ``prange``, each executing a tight scalar ball-by-ball loop.
  Random numbers come from a self-contained 64-bit LCG (Knuth MMIX
  constants) whose state is threaded explicitly through the kernels, seeded
  per-simulation via a splitmix64 finalizer, so results are deterministic
  and independent of thread scheduling.

Key ideas (vectorised engine)
-----------------------------
* All N simulations are kept alive simultaneously as the leading axis of
  tensors.
* Per-step probability rows are gathered for every simulation at once via
  advanced indexing, then sampled with a vectorised inverse-CDF categorical
  sampler.
* An ``active`` boolean mask freezes finished matches so variable-length
  innings terminate without branching in the hot loop.

Match types
-----------
``simulate(matchtype=...)`` supports:

* ``"T20"`` / ``"ODI"`` / ``"ODM"`` — 2-innings limited-overs game (overs
  per innings from ``overs_map``; chase ends the match).
* ``"Test"`` / ``"MDM"`` — 4-innings multi-day game: innings order
  A-B-A-B from the toss, a shared
  whole-match over budget (450 overs by default), the third-innings run-rate
  break heuristic ``(I3 + I1 - I2) / (450 - matchover) > 4``, a
  fourth-innings chase target ``I1 + I3 - I2``, and "Draw" as an outcome.

``simulate`` also accepts ``inningsorder`` (a list of team names): the given
batting order is used for every simulation instead of the random toss. For
multi-day formats a 2-team order is expanded to ``[t0, t1, t0, t1]`` and a
4-team order is used as given. Both engines accept the same tables and
return the same result schema.

Usage::

    from prob_tables import ProbTableBuilder
    from gpu_matchsim import GPUMatchSimulator

    builder = ProbTableBuilder()
    builder.extract(ballresult_df)          # needs Batter + Bowler columns
    wicketP, scoreP, extrasP = builder.build_tables()

    sim = GPUMatchSimulator(wicketP, scoreP, extrasP,
                            team_ids=builder.team_ids, id_teams=builder.id_teams,
                            innings_values=builder.innings_values)
    results = sim.simulate(n_sims=100_000, matchtype="Test",
                           team_a="Australia", team_b="India")
"""

import os
import sys

import numpy as np
import pandas as pd

# Make sibling modules (prob_tables, player_gpu_matchsim, run_gpu_sim, ...)
# importable when this file is imported directly from a Jupyter notebook or
# script, regardless of the current working directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from declaration_model import (LEAD_BIN_WIDTH, OVERS_BIN_WIDTH,
                               TABLE_SHAPE as _DECL_TABLE_SHAPE,
                               load_hazard)


def _require_cupy():
    """Import and return CuPy, raising a clear error if it is unavailable.

    There is deliberately no NumPy fallback: ``GPUMatchSimulator`` is the
    GPU (CuPy) engine. For CPU simulation use ``NumbaMatchSimulator``.
    """
    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError(
            "GPUMatchSimulator requires CuPy (GPU). Install a CuPy build "
            "matching your CUDA/ROCm setup (e.g. `pip install cupy-cuda12x`), "
            "or construct NumbaMatchSimulator instead to run on the CPU with "
            "Numba."
        ) from exc
    return cp


# Numba is optional: the vectorised engine works without it. Only
# ``NumbaMatchSimulator`` needs it, and that class raises a clear ImportError
# on construction when numba is missing.
try:
    from numba import njit, prange
    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

    def njit(*dargs, **dkw):
        """No-op stand-in so the kernel definitions below still import."""
        def _deco(f):
            return f
        return _deco

    prange = range

def _resolve_innings_order(inningsorder, n_positions, team_a, team_b):
    """Normalise a user-supplied ``inningsorder`` to ``n_positions`` team names.

    A two-team order is accepted for multi-day formats and expanded to
    ``[t0, t1, t0, t1]``; a four-team order is used as given. Every entry
    must be one of the two simulated teams, and both teams must appear (the
    bowling team is the other one, so an order missing a team would be
    undefined).
    """
    order = [str(t) for t in inningsorder]
    if len(order) == 2 and n_positions == 4:
        order = order + order
    if len(order) != n_positions:
        raise ValueError(
            f"inningsorder must contain {n_positions} team names "
            f"(or 2 for a multi-day format, which is expanded to 4); "
            f"got {len(order)}: {list(inningsorder)}"
        )
    for name in order:
        if name not in (str(team_a), str(team_b)):
            raise ValueError(
                f"inningsorder entries must be the two simulated teams "
                f"({team_a!r}, {team_b!r}); got {name!r}"
            )
    if len(set(order)) != 2:
        raise ValueError(
            f"inningsorder must contain both teams at least once; got {order}"
        )
    return order


def _check_multiday_tables(innings_values, innings_axis_size, matchtype):
    """Validate that the probability tables can address 4 innings.

    Multi-day formats need four innings labels to index the tables' innings
    axis. The tables are only addressable for the innings present in the
    historical data they were built from, so simulating a Test with tables
    built from T20 data (2 innings) must fail with a clear message instead
    of a deep numpy IndexError.
    """
    labels = list(innings_values[:4])
    if len(labels) < 4 or max(labels) >= innings_axis_size:
        raise ValueError(
            f"matchtype={matchtype!r} needs 4 innings in the historical data, "
            f"but the probability tables only address {innings_axis_size} "
            f"innings-axis positions (innings values: "
            f"{sorted(set(innings_values))}). Load ball data for "
            f"matchtype={matchtype!r} and rebuild the tables."
        )

# =========================================================================
# Engine 1: vectorised GPU/NumPy simulator (GPUMatchSimulator)
# =========================================================================

class GPUMatchSimulator:
    """Vectorised Monte Carlo match simulator over precomputed probability tables.

    Parameters
    ----------
    wicketP, scoreP, extrasP : array-like
        Tensors from ``ProbTableBuilder.build_tables()`` with shapes::

            wicketP : (max_over, n_innings, n_teams, n_teams, 2)   # [NotOut, Out]
            scoreP  : (max_over, n_innings, n_teams, n_teams, K)   # runs per ball
            extrasP : (max_over, n_innings, n_teams, K)           # extras per ball

    team_ids : dict
        Mapping ``team name -> integer id`` from the builder.
    id_teams : list
        List of team names indexed by their id.
    overs_map : dict, optional
        ``matchtype -> overs``. For limited-overs types (T20/ODI/ODM) the value
        is the per-innings over cap; for multi-day types (Test/MDM) it is the
        whole-match over budget shared by all four innings (default 450).
    use_gpu : bool
        Must be True: this class is the GPU (CuPy) engine and requires CuPy
        (a clear ImportError is raised if it is unavailable). For CPU
        simulation construct ``NumbaMatchSimulator`` instead.
    innings_values : list of int, optional
        Raw 1-based innings labels used by the data (e.g. ``[1, 2]`` for
        limited-overs, ``[1, 2, 3, 4]`` for Test/MDM). Pass
        ``builder.innings_values`` so the engine indexes the correct table rows.
        If omitted, the engine derives labels ``1..len(innings_values)`` from
        the table's innings axis.
    declare_model : bool
        Enable the data-calibrated declaration model for multi-day formats
        (``declaration_model.py``): each over boundary of a multi-day innings
        samples Bernoulli(h) from the shipped hazard table, so sides declare
        when they have a lead and enough time left. This is what frees overs
        for the fourth innings (fixes the budget-exhaustion bug). Defaults to
        off; the ``run_gpu_sim`` entry points enable it automatically for
        Test/MDM when the table pickle is available.

    Notes
    -----
    The probability tables may be NumPy or CuPy arrays: they are moved to
    the GPU on construction, so the same tables can drive either this engine
    or ``NumbaMatchSimulator`` (in this module).
    """

    def __init__(self, wicketP, scoreP, extrasP, team_ids, id_teams,
                 overs_map=None, use_gpu=True, innings_values=None,
                 declare_model=False):
        if not use_gpu:
            raise ValueError(
                "GPUMatchSimulator is the GPU (CuPy) engine. For CPU "
                "simulation use NumbaMatchSimulator instead."
            )
        self.cp = _require_cupy()
        # Move tables onto the GPU so the engine works whether the tables
        # were built with NumPy or CuPy (notebook users mix and match).
        self.wicketP = self._to_device(wicketP)
        self.scoreP = self._to_device(scoreP)
        self.extrasP = self._to_device(extrasP)
        self.team_ids = team_ids
        self.id_teams = id_teams
        self.n_teams = len(id_teams)

        # Table rows are indexed by the raw innings labels present in the data.
        # The cricsheet format is 1-based ([1, 2], ...; Test/MDM adds [3, 4]),
        # so derive 1-based labels covering the table's innings axis unless the
        # caller supplies builder.innings_values explicitly.
        n_inn_axis = self.wicketP.shape[1]
        if innings_values is None:
            self.innings_values = list(range(1, n_inn_axis + 1))
        else:
            self.innings_values = list(innings_values)

        self.overs_map = overs_map or {"T20": 20, "ODI": 50, "ODM": 50,
                                        "Test": 450, "MDM": 450}

        # ---- Data-calibrated declaration model (multi-day formats) --------
        # (4, 12, 9) per-over declaration hazard on the fixed grid (see
        # ``declaration_model``). None = model disabled; multi-day matches
        # then behave as before (no declarations).
        self.declare_H = None
        self._lead_w = LEAD_BIN_WIDTH
        self._overs_w = OVERS_BIN_WIDTH
        if declare_model:
            h = load_hazard()
            if h is not None:
                self.declare_H = self._to_device(h)

        # Precompute fallback tables for sparse/empty matchup rows.
        self._build_fallbacks()

    # ------------------------------------------------------------------
    # Device handling
    # ------------------------------------------------------------------
    def _to_device(self, t):
        """Return ``t`` as a CuPy array on the GPU.

        Accepts NumPy or CuPy arrays transparently: NumPy tables are uploaded
        with ``cp.asarray``, and CuPy tables pass through copy-free.
        """
        return self.cp.asarray(t)          # no-op copy-free pass-through for CuPy

    # ------------------------------------------------------------------
    # Fallback tables (for matchups with no historical data)
    # ------------------------------------------------------------------
    def _normalise(self, t):
        cp = self.cp
        sums = cp.sum(t, axis=-1, keepdims=True)
        safe = cp.where(sums > 0, sums, 1.0)
        return t / safe

    def _build_fallbacks(self):
        """Aggregate tables across the over axis to make innings-level fallbacks."""
        # wicketP/scoreP: (max_over, n_innings, n_teams, n_teams, K) -> sum over overs
        self.wicketP_fb = self._normalise(self.wicketP.sum(axis=0))  # (n_innings, n_teams, n_teams, K)
        self.scoreP_fb = self._normalise(self.scoreP.sum(axis=0))    # (n_innings, n_teams, n_teams, K)
        # extrasP: (max_over, n_innings, n_teams, K) -> sum over overs
        self.extrasP_fb = self._normalise(self.extrasP.sum(axis=0))  # (n_innings, n_teams, K)

    # ------------------------------------------------------------------
    # Vectorised categorical sampling
    # ------------------------------------------------------------------
    @staticmethod
    def sample_categorical(probs, cp):
        """Sample one category per row from heterogeneous distributions.

        Parameters
        ----------
        probs : array of shape (N, K), each row sums to 1.
        cp : cupy or numpy module.

        Returns
        -------
        array of shape (N,) with the sampled index for each row.
        """
        N = probs.shape[0]
        u = cp.random.rand(N)[:, None]          # (N, 1) uniform draws
        cdf = cp.cumsum(probs, axis=1)           # (N, K) cumulative mass
        idx = cp.argmax(cdf >= u, axis=1)         # first bin whose mass >= draw
        return idx

    def _gather_with_fallback(self, table, fb_table, over, innings, bat_idx, bowl_idx):
        """Gather probability rows for all sims at (over, innings); substitute a
        fallback distribution where the specific row is empty (all zeros)."""
        cp = self.cp

        # Advanced indexing gathers one row per simulation in parallel.
        if table.ndim == 5:                       # wicketP / scoreP indexed by [bat][bowl]
            rows = table[over, innings, bat_idx, bowl_idx]   # (N, K)
        else:                                    # extrasP indexed by [bowl] only
            rows = table[over, innings, bowl_idx]            # (N, K)

        row_sum = cp.sum(rows, axis=1)            # (N,)
        empty = row_sum == 0

        if not bool(cp.any(empty)):
            return rows

        # Gather the innings-level fallback rows for the same matchups.
        if fb_table.ndim == 4:                     # (n_innings, n_teams, n_teams, K)
            fb_rows = fb_table[innings, bat_idx, bowl_idx]
        else:                                      # (n_innings, n_teams, K)
            fb_rows = fb_table[innings, bowl_idx]

        fb_sum = cp.sum(fb_rows, axis=1)
        still_empty = empty & (fb_sum == 0)

        # Substitute fallback where the over-row is empty but a valid fallback exists.
        sub_mask = empty & ~still_empty
        if bool(cp.any(sub_mask)):
            rows[sub_mask] = fb_rows[sub_mask]

        # Uniform distribution as last resort so sampling never fails.
        if bool(cp.any(still_empty)):
            K = rows.shape[1]
            uni_row = cp.full((K,), 1.0 / K, dtype=cp.float32)
            rows[still_empty] = uni_row

        return rows

    # ------------------------------------------------------------------
    # Innings simulation (vectorised over all sims)
    # ------------------------------------------------------------------
    def _simulate_innings(self, n_sims, bat_idx, bowl_idx, innings, max_overs, target,
                          chase_target=None, draw_break=None, budget=450, overs_before=None,
                          over_cap=None, declare_ctx=None):
        """Simulate one innings for every active match in parallel.

        Parameters
        ----------
        target : float or None
            Scalar chase target: the innings ends (per ball) once ``score >= target``.
        chase_target : array (N,) or None
            Per-simulation chase target (multi-day fourth innings): the innings
            ends once ``score > chase_target`` (checked per ball).
        draw_break : array (N,) or None
            Per-simulation value added to the running score for the third-innings
            run-rate break: the innings ends at an over boundary once
            ``(score + draw_break) / (budget - matchover) > 4``.
        budget : int
            Whole-match over budget shared across innings (multi-day formats).
        overs_before : array (N,) or None
            Overs already bowled in earlier innings of the same match (used with
            ``budget`` for the run-rate denominator).
        over_cap : array (N,) or None
            Per-simulation maximum overs available for this innings, i.e.
            ``budget - overs used in earlier innings``. Enforces the shared
            whole-match budget (``while matchover < 450`` in ``tm.testmatch``).
        declare_ctx : tuple (position, own_prior, opp_prior) or None
            Enables the data-calibrated declaration model for this innings
            (see ``declaration_model``): at each over boundary the state
            ``(innings position, lead bin, remaining-overs bin)`` selects a
            per-over declaration hazard, and each active sim samples
            Bernoulli(h); a fire ends the innings like an all-out would.

        Returns ``(score, wkts, overs)`` arrays of shape (N,).
        """
        cp = self.cp
        score = cp.zeros(n_sims, dtype=cp.float32)
        wkts = cp.zeros(n_sims, dtype=cp.int32)
        balls = cp.zeros(n_sims, dtype=cp.int32)   # legal deliveries bowled
        active = cp.ones(n_sims, dtype=bool)
        if overs_before is None:
            overs_before = cp.zeros(n_sims, dtype=cp.int32)

        # The probability tables' over axis may be shorter than ``max_overs``
        # (e.g. a 450-over multi-day budget against a 200-over table axis).
        # Clamp table lookups to the last over present in the data.
        n_over_axis = self.wicketP.shape[0]

        for over in range(max_overs):
            if not bool(cp.any(active)):
                break

            # Shared whole-match budget: sims that have used up their over cap
            # stop before this over is bowled (mirrors `while matchover < 450`).
            if over_cap is not None:
                active &= over < over_cap
                if not bool(cp.any(active)):
                    break

            # Over-boundary break condition (multi-day formats): mirror the
            # check tm.testmatch performs before each over is bowled. The
            # fourth-innings chase is checked per ball instead (see below),
            # so the innings ends on the winning run.
            if draw_break is not None:
                remaining = budget - overs_before - over
                if bool(cp.any(active & remaining > 0)):
                    rr = (score + draw_break) / cp.where(remaining > 0, remaining, 1)
                    active &= ~(active & (rr > 4.0))

            over_idx = over if over < n_over_axis else n_over_axis - 1
            wicketP_row = self._gather_with_fallback(
                self.wicketP, self.wicketP_fb, over_idx, innings, bat_idx, bowl_idx)
            scoreP_row = self._gather_with_fallback(
                self.scoreP, self.scoreP_fb, over_idx, innings, bat_idx, bowl_idx)
            extrasP_row = self._gather_with_fallback(
                self.extrasP, self.extrasP_fb, over_idx, innings, bat_idx, bowl_idx)

            for _ball in range(6):
                if not bool(cp.any(active)):
                    break

                # Count the delivery for every active sim.
                balls[active] += 1

                # Wicket outcome: index 0 = NotOut, 1 = Out.
                out_sample = self.sample_categorical(wicketP_row, cp)   # (N,)
                is_out = (out_sample == 1) & active
                if bool(cp.any(is_out)):
                    wkts[is_out] += 1

                # Runs + extras for balls that did not end in a wicket.
                not_out = (~is_out) & active
                if bool(cp.any(not_out)):
                    runs_sample = self.sample_categorical(scoreP_row, cp)[not_out]
                    extras_sample = self.sample_categorical(extrasP_row, cp)[not_out]
                    score[not_out] += (runs_sample + extras_sample).astype(cp.float32)

                # Termination: all out, or target/chase passed on this ball.
                active &= (wkts < 10)
                if target is not None:
                    active &= (score < target)
                if chase_target is not None:
                    active &= ~(score > chase_target)

            # ---- Data-calibrated declaration check (multi-day) ------------
            # Over boundary after this over: ``over + 1`` overs have been bowled
            # in this innings. Each active sim samples Bernoulli(h) for its state
            # (innings position, lead bin, remaining-overs bin) from the shipped
            # hazard table; a fire ends the innings here.
            if self.declare_H is not None and declare_ctx is not None:
                pos, own_prior, opp_prior = declare_ctx
                H = self.declare_H
                n_lb, n_ob = H.shape[1], H.shape[2]
                lead = own_prior + score - opp_prior
                lb = cp.minimum(
                    cp.maximum(cp.floor(lead / self._lead_w), 0),
                    n_lb - 1).astype(cp.int32)
                rem = budget - overs_before - (over + 1)
                ob = cp.minimum(
                    cp.maximum(cp.floor(rem / self._overs_w), 0),
                    n_ob - 1).astype(cp.int32)
                h = H[pos][lb, ob]
                # Guard: a trailing side (negative lead) never declares. The
                # table bins negative leads into lead-bin 0 (the 0-49-lead
                # bin) at build time, and the training data contains no real
                # trailing declarations, so bin 0's small-lead hazard must
                # not fire for trailing sims.
                h = cp.where(lead < 0, 0.0, h)
                fire = active & (cp.random.rand(n_sims) < h)
                if bool(cp.any(fire)):
                    active &= ~fire

        overs = balls / 6.0
        return score, wkts, overs

    # ------------------------------------------------------------------

    def _innings_order_arrays(self, n_sims, n_positions, team_a, team_b, inningsorder):
        """Return a list of ``(bat_ids, bowl_ids, names)`` tuples, one per innings position.

        ``inningsorder=None`` -> a per-simulation random toss decides the order
        (even positions are the side batting first, odd positions the other
        side). An explicit ``inningsorder`` fixes the batting order for
        every simulation.

        ``bat_ids``/``bowl_ids`` are integer arrays on the GPU;
        ``names`` is a NumPy array of team names.
        """
        id_a = int(self.team_ids[team_a])
        id_b = int(self.team_ids[team_b])
        out = []

        if inningsorder is not None:
            order = _resolve_innings_order(inningsorder, n_positions, team_a, team_b)
            for k in range(n_positions):
                id_k = id_a if str(order[k]) == str(team_a) else id_b
                bat_ids = self.cp.full((n_sims,), id_k, dtype=self.cp.int32)
                bowl_ids = self.cp.full((n_sims,), id_a + id_b - id_k,
                                        dtype=self.cp.int32)
                names = np.full((n_sims,), order[k], dtype=object)
                out.append((bat_ids, bowl_ids, names))
            return out

        # Random toss per simulation: the team batting first also bats every
        # even-numbered innings slot (A-B-A-B pattern).
        # NOTE: must compare against 0.5 -- ``rand(...).astype(bool)`` would
        # make every draw truthy, silently always sending team A in first.
        toss = self._to_numpy(self.cp.random.rand(n_sims)) < 0.5
        first_ids = np.where(toss, id_a, id_b).astype(np.int32)
        second_ids = np.where(toss, id_b, id_a).astype(np.int32)
        first_names = np.where(toss, team_a, team_b)
        second_names = np.where(toss, team_b, team_a)
        for k in range(n_positions):
            if k % 2 == 0:
                out.append((self._to_device(first_ids),
                            self._to_device(id_a + id_b - first_ids),
                            first_names))
            else:
                out.append((self._to_device(second_ids),
                            self._to_device(id_a + id_b - second_ids),
                            second_names))
        return out

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def simulate(self, n_sims, matchtype="T20", team_a=None, team_b=None, seed=None,
                 inningsorder=None):
        """Run ``n_sims`` matches between ``team_a`` and ``team_b``.

        Parameters
        ----------
        inningsorder : list of str, optional
            Fixed batting order applied to every simulation. For limited-overs
            formats give ``[team_batting_first, team_batting_second]``; for
            multi-day formats a 2-team order is expanded to ``[t0, t1, t0, t1]``
            and a 4-team order is used as given. ``None`` (default) keeps the
            current random-toss behaviour.

        Returns a pandas DataFrame with the ``simresults`` schema for the
        requested match type:

        * Limited-overs (``T20``/``ODI``/``ODM``): Innings 1/2
          Team/Wickets/Score/Overs + Winner (9 columns).
        * Multi-day (``Test``/``MDM``): Innings 1-4 Team/Wickets/Score/Overs
          + Winner (17 columns). Winner is a team name, "Draw" or "Tie".
        """
        cp = self.cp
        if seed is not None:
            cp.random.seed(seed)

        if matchtype in ("Test", "MDM"):
            return self._simulate_multiday(n_sims, team_a, team_b, matchtype,
                                          inningsorder=inningsorder)

        max_overs = self.overs_map.get(matchtype, 50)

        # Batting order for the two innings slots: per-sim random toss by
        # default, or the fixed order given by ``inningsorder``.
        (bat_idx, bowl_idx, team1_name), (bat_idx2, bowl_idx2, team2_name) = \
            self._innings_order_arrays(n_sims, 2, team_a, team_b, inningsorder)

        # Innings 1: set.
        score1, wkts1, overs1 = self._simulate_innings(
            n_sims, bat_idx, bowl_idx,
            innings=self.innings_values[0], max_overs=max_overs, target=None)

        # Innings 2: chase (swap batting/bowling teams).
        target = score1 + 1.0
        score2, wkts2, overs2 = self._simulate_innings(
            n_sims, bat_idx2, bowl_idx2,
            innings=self.innings_values[1], max_overs=max_overs, target=target)

        # Build results on CPU.
        team1_name = np.asarray(team1_name)
        team2_name = np.asarray(team2_name)

        s1 = self._to_numpy(score1).astype(int)
        w1 = self._to_numpy(wkts1).astype(int)
        o1 = self._to_numpy(overs1)
        s2 = self._to_numpy(score2).astype(int)
        w2 = self._to_numpy(wkts2).astype(int)
        o2 = self._to_numpy(overs2)

        winner = np.where(s1 > s2, team1_name,
                          np.where(s2 > s1, team2_name, "Tie"))

        return pd.DataFrame({
            "Innings 1 Team": team1_name.tolist(),
            "Innings 1 Wickets": w1.tolist(),
            "Innings 1 Score": s1.tolist(),
            "Innings 1 Overs": o1.tolist(),
            "Innings 2 Team": team2_name.tolist(),
            "Innings 2 Wickets": w2.tolist(),
            "Innings 2 Score": s2.tolist(),
            "Innings 2 Overs": o2.tolist(),
            "Winner": winner.tolist(),
        })

    def _simulate_multiday(self, n_sims, team_a, team_b, matchtype,
                           inningsorder=None):
        """Simulate a 4-innings multi-day match (Test/MDM), vectorised over sims.

        * Innings order A-B-A-B decided by a per-simulation toss; the team that
          bats first also bats third. ``inningsorder`` fixes the batting order
          for every simulation (a 2-team order is expanded to ``[t0, t1, t0,
          t1]``, a 4-team order is used as given).
        * A whole-match over budget (``overs_map[matchtype]``, default 450) is
          shared across all four innings.
        * Third innings breaks early on the run-rate heuristic
          ``(I3 + I1 - I2) / (450 - matchover) > 4`` (drifting towards a draw).
        * Fourth-innings chase ends when ``score > I1 + I3 - I2``. If that
          target is negative (``I1 + I3 < I2``, the chasing side already leads
          after three innings) there is nothing to chase: the fourth innings is
          recorded as not bowled and the match ends as a chasing-side win.
        * Winner: chasing side higher total -> chasing side wins; first-innings
          side higher total and fourth innings not all out -> "Draw"; higher
          total and fourth innings all out -> side batting first wins; equal ->
          "Tie".
        """
        cp = self.cp
        _check_multiday_tables(self.innings_values, self.wicketP.shape[1],
                               matchtype)
        budget = int(self.overs_map.get(matchtype, 450))

        # Batting order for the four innings slots. Default: per-sim random
        # toss (A-B-A-B pattern); ``inningsorder`` fixes the order for every
        # simulation.
        positions = self._innings_order_arrays(n_sims, 4, team_a, team_b,
                                               inningsorder)
        (bat1, bowl1, team1_name) = positions[0]
        (bat2, bowl2, team2_name) = positions[1]
        (bat3, bowl3, team3_name) = positions[2]
        (bat4, bowl4, team4_name) = positions[3]

        # Declaration-model contexts (None unless the model is enabled): lead
        # semantics per innings position (see ``declaration_model``).
        if self.declare_H is not None:
            zero = self._to_device(cp.zeros(n_sims, dtype=cp.float32))
            ctx1 = (0, zero, zero)          # position 1: lead = own score
        else:
            ctx1 = None

        # Raw 1-based innings labels for table indexing (data is 1-based).
        lab = self.innings_values
        def label(k):
            return lab[k] if k < len(lab) else k + 1

        # Innings 1 (first-batting side): set, no target.
        score1, wkts1, overs1 = self._simulate_innings(
            n_sims, bat1, bowl1, innings=label(0),
            max_overs=budget, target=None, declare_ctx=ctx1)

        if self.declare_H is not None:
            ctx2 = (1, zero, score1)        # position 2: lead = own - I1
        else:
            ctx2 = None

        # Overs bowled before innings 2 (the match clock the declaration
        # hazard is calibrated on: remaining = budget - match overs so far).
        overs_before_2 = self._to_numpy(overs1).astype(np.int64)

        # Innings 2 (second-batting side): set, no target (multi-day: no chase
        # in innings 2). Shared budget: only the overs left after innings 1 are
        # available.
        score2, wkts2, overs2 = self._simulate_innings(
            n_sims, bat2, bowl2, innings=label(1),
            max_overs=budget, target=None,
            overs_before=self._to_device(cp.asarray(overs_before_2)),
            over_cap=self._to_device(cp.asarray(budget - overs_before_2)),
            declare_ctx=ctx2)

        # Overs bowled so far (per sim) for the run-rate denominator.
        overs_before_3 = self._to_numpy(overs1).astype(np.int64) + \
            self._to_numpy(overs2).astype(np.int64)

        # Innings 3 (first-batting side again): run-rate break heuristic — the
        # innings ends at an over boundary once (I3 + I1 - I2) / (450 - matchover) > 4.
        draw_break = (self._to_numpy(score1).astype(np.float64)
                      - self._to_numpy(score2).astype(np.float64))
        if self.declare_H is not None:
            ctx3 = (2, score1, score2)      # position 3: lead = I1 + own - I2
        else:
            ctx3 = None
        score3, wkts3, overs3 = self._simulate_innings(
            n_sims, bat3, bowl3, innings=label(2),
            max_overs=budget, target=None,
            draw_break=self._to_device(cp.asarray(draw_break)),
            budget=budget,
            overs_before=self._to_device(cp.asarray(overs_before_3)),
            over_cap=self._to_device(cp.asarray(budget - overs_before_3)),
            declare_ctx=ctx3)

        # Innings 4 (team B): chase target I1 + I3 - I2; ends when score > target.
        s1_np = self._to_numpy(score1).astype(np.float64)
        s2_np = self._to_numpy(score2).astype(np.float64)
        s3_np = self._to_numpy(score3).astype(np.float64)
        chase_target = s1_np + s3_np - s2_np
        overs_before_4 = (self._to_numpy(overs1).astype(np.int64) +
                          self._to_numpy(overs2).astype(np.int64) +
                          self._to_numpy(overs3).astype(np.int64))
        if self.declare_H is not None:
            ctx4 = (3, score2,
                    self._to_device(cp.asarray(
                        self._to_numpy(score1) + self._to_numpy(score3))))
        else:
            ctx4 = None
        score4, wkts4, overs4 = self._simulate_innings(
            n_sims, bat4, bowl4, innings=label(3),
            max_overs=budget, target=None,
            chase_target=self._to_device(cp.asarray(chase_target)),
            budget=budget,
            overs_before=self._to_device(cp.asarray(overs_before_4)),
            over_cap=self._to_device(cp.asarray(budget - overs_before_4)),
            declare_ctx=ctx4)

        # ---- Winner determination (mirrors tm.testmatch) ----
        S1 = self._to_numpy(score1).astype(np.int64)
        S2 = self._to_numpy(score2).astype(np.int64)
        S3 = self._to_numpy(score3).astype(np.int64)
        S4 = self._to_numpy(score4).astype(np.int64)
        W4 = self._to_numpy(wkts4).astype(np.int64)

        # Negative chase target: the chasing side already leads on aggregate
        # after three innings (I1 + I3 < I2), so there is nothing to chase and
        # the match is already decided. Record the fourth innings as not bowled
        # (score/wickets/overs = 0) so every engine agrees on the outcome.
        nothing_to_chase = chase_target < 0
        if bool(np.any(nothing_to_chase)):
            S4[nothing_to_chase] = 0
            W4[nothing_to_chase] = 0

        first_total = S1 + S3
        second_total = S2 + S4
        winner = np.where(
            second_total > first_total, team2_name,
            np.where(
                (first_total > second_total) & (W4 < 10), "Draw",
                np.where(first_total > second_total, team1_name, "Tie")))

        O1 = self._to_numpy(overs1)
        O2 = self._to_numpy(overs2)
        O3 = self._to_numpy(overs3)
        O4 = self._to_numpy(overs4)
        if bool(np.any(nothing_to_chase)):
            O4[nothing_to_chase] = 0.0
        W1 = self._to_numpy(wkts1).astype(np.int64)
        W2 = self._to_numpy(wkts2).astype(np.int64)
        W3 = self._to_numpy(wkts3).astype(np.int64)

        return pd.DataFrame({
            "Innings 1 Team": team1_name.tolist(),
            "Innings 1 Wickets": W1.tolist(),
            "Innings 1 Score": S1.tolist(),
            "Innings 1 Overs": O1.tolist(),
            "Innings 2 Team": team2_name.tolist(),
            "Innings 2 Wickets": W2.tolist(),
            "Innings 2 Score": S2.tolist(),
            "Innings 2 Overs": O2.tolist(),
            "Innings 3 Team": team3_name.tolist(),
            "Innings 3 Wickets": W3.tolist(),
            "Innings 3 Score": S3.tolist(),
            "Innings 3 Overs": O3.tolist(),
            "Innings 4 Team": team4_name.tolist(),
            "Innings 4 Wickets": W4.tolist(),
            "Innings 4 Score": S4.tolist(),
            "Innings 4 Overs": O4.tolist(),
            "Winner": winner.tolist(),
        })

    def _to_numpy(self, t):
        """Return a NumPy array from a CuPy or NumPy tensor."""
        if hasattr(t, "get"):
            return t.get()
        return np.asarray(t)

# =========================================================================
# Engine 2: Numba parallel-CPU simulator (NumbaMatchSimulator)
# =========================================================================

# ---------------------------------------------------------------------------
# Self-contained PRNG (thread-safe per-sim state, version-independent)
# ---------------------------------------------------------------------------
_LCG_MULT = np.uint64(6364136223846793005)   # Knuth MMIX multiplier
_LCG_INC = np.uint64(1442695040888963407)    # Knuth MMIX increment


@njit(cache=True, inline="always")
def _lcg_next(s):
    """Advance a 64-bit LCG. Returns ``(uniform float in [0,1), new_state)``."""
    s = s * _LCG_MULT + _LCG_INC            # wraps mod 2**64 (unsigned)
    val = float(s >> np.uint64(11)) / 9007199254740992.0   # top 53 bits / 2**53
    return val, s


@njit(cache=True, inline="always")
def _init_state(base, i):
    """Mix the base seed and sim index into a well-spread uint64 (splitmix64)."""
    s = base + np.uint64(0x9E3779B97F4A7C15) * (np.uint64(i) + np.uint64(1))
    s = (s ^ (s >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    s = (s ^ (s >> 27)) * np.uint64(0x94D049BB133111EB)
    return s ^ (s >> 31)


# ---------------------------------------------------------------------------
# Numba-compiled kernels
# ---------------------------------------------------------------------------
@njit(cache=True, inline="always")
def _sample(state, row):
    """Sample one category index from a 1-D probability ``row`` (length K).

    Handles empty rows (sum <= 0) with a uniform draw so sampling never fails.
    The returned index is the bin number, which for these tables equals the run/
    extra count directly (bins are 0..K-1). Returns ``(index, new_state)``.
    """
    K = row.shape[0]
    ssum = 0.0
    for k in range(K):
        ssum += row[k]

    u, state = _lcg_next(state)
    if ssum <= 0:                            # uniform fallback over all bins
        return int(u * K), state

    target = u * ssum                        # scale by actual mass (robust to ~1)
    cdf = 0.0
    for k in range(K):
        cdf += row[k]
        if target < cdf:
            return k, state
    return K - 1, state


@njit(cache=True)
def _sim_innings(wicketP, scoreP, extrasP, wicketP_fb, scoreP_fb, extrasP_fb,
                 bat, bowl, innings, max_overs, target, state):
    """Simulate one innings for a single match.

    ``bat``/``bowl`` are team ids, ``innings`` is the raw table index (1-based in
    cricsheet data), and ``target`` is the score required to win (a negative value
    means "no chase", i.e. innings 1). Returns ``(score, wkts, balls, state)``.
    """
    score = 0.0
    wkts = 0
    balls = 0
    n_over = wicketP.shape[0]          # table over-axis extent (for clamping)

    for over in range(max_overs):
        if wkts >= 10:
            break
        if target >= 0 and score >= target:      # chase already won -> stop innings
            break

        # The table's over axis may be shorter than ``max_overs`` (e.g. a custom
        # overs_map); clamp lookups to the last over present in the data.
        o_idx = over if over < n_over else n_over - 1

        # Gather this over's rows once (they are constant within the over).
        wr = wicketP[o_idx, innings, bat, bowl]
        ws = wr[0] + wr[1]
        if ws <= 0:                                   # empty -> innings fallback
            wr = wicketP_fb[innings, bat, bowl]

        sr = scoreP[o_idx, innings, bat, bowl]
        ss = 0.0
        for k in range(sr.shape[0]):
            ss += sr[k]
        if ss <= 0:
            sr = scoreP_fb[innings, bat, bowl]

        er = extrasP[o_idx, innings, bowl]
        es = 0.0
        for k in range(er.shape[0]):
            es += er[k]
        if es <= 0:
            er = extrasP_fb[innings, bowl]

        for _ball in range(6):
            if wkts >= 10:
                break
            balls += 1                                # count the delivery

            out, state = _sample(state, wr)           # index 1 == Out
            if out == 1:
                wkts += 1
            else:
                r, state = _sample(state, sr)
                e, state = _sample(state, er)
                score += float(r) + float(e)

            if target >= 0 and score >= target:       # chased the target
                break

    return score, wkts, balls, state


@njit(parallel=True, cache=True)
def _simulate_all(wicketP, scoreP, extrasP, wicketP_fb, scoreP_fb, extrasP_fb,
                  id_a, id_b, innings1, innings2, max_overs, n_sims, seed,
                  order_ids, use_order):
    """Run ``n_sims`` limited-overs matches between ``id_a`` and ``id_b``.

    ``order_ids``/``use_order`` implement ``inningsorder``: when ``use_order``
    is 1 the batting order is fixed to ``order_ids`` for every simulation;
    otherwise a per-simulation toss decides it. ``a_bats_first`` records which team batted
    first in each simulation either way, so the caller can label the innings.
    """
    s1 = np.zeros(n_sims)
    w1 = np.zeros(n_sims)
    o1 = np.zeros(n_sims)
    s2 = np.zeros(n_sims)
    w2 = np.zeros(n_sims)
    o2 = np.zeros(n_sims)
    a_bats_first = np.empty(n_sims, dtype=np.bool_)

    base = np.uint64(seed)
    for i in prange(n_sims):
        state = _init_state(base, i)                 # per-sim deterministic RNG

        if use_order:
            # Fixed inningsorder: innings 1 is batted by order_ids[0], innings 2
            # by the other team (validated upstream to contain both teams).
            bat1 = order_ids[0]
            bowl1 = id_a + id_b - bat1
        else:
            u, state = _lcg_next(state)              # toss: does team A bat first?
            bat1 = id_a if u < 0.5 else id_b
            bowl1 = id_b if u < 0.5 else id_a
        a_bats_first[i] = (bat1 == id_a)

        sc1, wk1, bl1, state = _sim_innings(
            wicketP, scoreP, extrasP, wicketP_fb, scoreP_fb, extrasP_fb,
            bat1, bowl1, innings1, max_overs, -1.0, state)
        s1[i] = sc1
        w1[i] = wk1
        o1[i] = bl1 / 6.0

        # Innings 2: chase (swap batting/bowling teams).
        target = sc1 + 1.0
        bat2 = id_a + id_b - bat1
        bowl2 = id_a + id_b - bowl1
        sc2, wk2, bl2, state = _sim_innings(
            wicketP, scoreP, extrasP, wicketP_fb, scoreP_fb, extrasP_fb,
            bat2, bowl2, innings2, max_overs, target, state)
        s2[i] = sc2
        w2[i] = wk2
        o2[i] = bl2 / 6.0

    return s1, w1, o1, s2, w2, o2, a_bats_first


@njit(cache=True, inline="always")
def _sim_innings_md(wicketP, scoreP, extrasP, wicketP_fb, scoreP_fb, extrasP_fb,
                    bat, bowl, innings, max_overs, over_cap, budget, overs_before,
                    chase_target, rr_add, has_rr,
                    H, use_declare, decl_pos, own_prior, opp_prior,
                    lead_w, overs_w, state):
    """Simulate one innings of a multi-day match for a single match.

    Multi-day variant of ``_sim_innings`` implementing the shared whole-match
    over budget and the end-of-innings heuristics. The ``over_cap`` and
    run-rate break conditions are checked at over boundaries, before the over
    is bowled (mirroring the GPU engine); the fourth-innings chase is checked
    per ball, so the innings ends the instant the winning run is scored:

    * ``over_cap``: maximum overs available for this innings
      (``budget - overs used in earlier innings``); -1 means unlimited.
    * ``has_rr``/``rr_add``/``budget``/``overs_before``: third-innings
      run-rate break — the innings ends once
      ``(score + rr_add) / (budget - overs_before - over) > 4``.
    * ``chase_target``: fourth-innings chase — the innings ends on the ball
      where ``score > chase_target``; -1 means no chase.
    * ``H`` / ``use_declare`` / ``decl_pos`` / ``own_prior`` /
      ``opp_prior`` / ``lead_w`` / ``overs_w``: data-calibrated declaration
      model (``declaration_model``) — at each over boundary the state
      ``(decl_pos, lead bin, remaining-overs bin)`` selects a per-over
      declaration hazard ``H[decl_pos, lb, ob]``; a Bernoulli hit ends the
      innings. ``use_declare`` = 0 disables the model entirely (no RNG draws).

    The probability tables' over axis may be shorter than ``max_overs`` (e.g. a
    450-over budget against a ~200-over axis); lookups are clamped to the last
    over present in the data.

    Returns ``(score, wkts, balls, state)``.
    """
    score = 0.0
    wkts = 0
    balls = 0
    n_over = wicketP.shape[0]          # table over-axis extent (for clamping)

    for over in range(max_overs):
        if wkts >= 10:
            break
        if over_cap >= 0 and over >= over_cap:        # shared match budget
            break
        if has_rr:                                    # run-rate break
            remaining = budget - overs_before - over
            if remaining > 0 and (score + rr_add) / remaining > 4.0:
                break
        # Over-boundary chase check: exits the over loop once the per-ball
        # check below has ended the chase mid-over (mirrors _sim_innings).
        if chase_target >= 0 and score > chase_target:  # chase already won
            break

        o_idx = over if over < n_over else n_over - 1

        wr = wicketP[o_idx, innings, bat, bowl]
        ws = wr[0] + wr[1]
        if ws <= 0:                                   # empty -> innings fallback
            wr = wicketP_fb[innings, bat, bowl]

        sr = scoreP[o_idx, innings, bat, bowl]
        ss = 0.0
        for k in range(sr.shape[0]):
            ss += sr[k]
        if ss <= 0:
            sr = scoreP_fb[innings, bat, bowl]

        er = extrasP[o_idx, innings, bowl]
        es = 0.0
        for k in range(er.shape[0]):
            es += er[k]
        if es <= 0:
            er = extrasP_fb[innings, bowl]

        for _ball in range(6):
            if wkts >= 10:
                break
            balls += 1                                # count the delivery

            out, state = _sample(state, wr)           # index 1 == Out
            if out == 1:
                wkts += 1
            else:
                r, state = _sample(state, sr)
                e, state = _sample(state, er)
                score += float(r) + float(e)

            if chase_target >= 0 and score > chase_target:  # chase won on this ball
                break

        # ---- Data-calibrated declaration check (over boundary) ------------
        # After this over, ``over + 1`` overs have been bowled in this innings;
        # sample Bernoulli(h) for the state (position, lead bin, overs bin).
        if use_declare == 1:
            lead = own_prior + score - opp_prior
            trailing = lead < 0.0
            if trailing:
                lead = 0.0
            lb = int(lead / lead_w)
            n_lb = H.shape[1]
            if lb >= n_lb:
                lb = n_lb - 1
            rem = budget - overs_before - (over + 1)
            if rem < 0:
                rem = 0
            ob = int(rem / overs_w)
            n_ob = H.shape[2]
            if ob >= n_ob:
                ob = n_ob - 1
            u, state = _lcg_next(state)
            # Guard: a trailing side (negative lead) never declares; the bin
            # clamp above only keeps the table lookup in range. The training
            # data contains no real trailing declarations.
            if not trailing and u < H[decl_pos, lb, ob]:
                break

    return score, wkts, balls, state


@njit(parallel=True, cache=True)
def _simulate_all_multiday(wicketP, scoreP, extrasP, wicketP_fb, scoreP_fb,
                           extrasP_fb, id_a, id_b, innings_values, budget,
                           n_sims, seed, order_ids, use_order,
                           H, use_declare, lead_w, overs_w):
    """Run ``n_sims`` multi-day matches (4 innings, shared over budget).

    ``innings_values`` holds the four raw (1-based) innings table labels.
    ``order_ids``/``use_order`` implement ``inningsorder``: when ``use_order``
    is 1 the batting order is fixed to ``order_ids`` (one entry per innings,
    used as given); otherwise a per-simulation toss decides it. ``BAT`` (n_sims x 4) records the batting
    team id of each innings so the caller can label the innings.
    ``H``/``use_declare``/``lead_w``/``overs_w`` thread the declaration model
    through to ``_sim_innings_md`` (``use_declare`` = 0 disables it).
    """
    S1 = np.zeros(n_sims)
    W1 = np.zeros(n_sims)
    O1 = np.zeros(n_sims)
    S2 = np.zeros(n_sims)
    W2 = np.zeros(n_sims)
    O2 = np.zeros(n_sims)
    S3 = np.zeros(n_sims)
    W3 = np.zeros(n_sims)
    O3 = np.zeros(n_sims)
    S4 = np.zeros(n_sims)
    W4 = np.zeros(n_sims)
    O4 = np.zeros(n_sims)
    BAT = np.empty((n_sims, 4), dtype=np.int64)

    base = np.uint64(seed)
    for i in prange(n_sims):
        state = _init_state(base, i)                     # per-sim deterministic RNG

        # Innings order: fixed (one order_ids entry per innings) or a
        # per-sim toss producing the [t0, t1, t0, t1] pattern.
        if use_order:
            b1 = order_ids[0]
            b2 = order_ids[1]
            b3 = order_ids[2]
            b4 = order_ids[3]
        else:
            u, state = _lcg_next(state)                   # does team A bat first?
            b1 = id_a if u < 0.5 else id_b
            b2 = id_a + id_b - b1
            b3 = b1
            b4 = b2
        BAT[i, 0] = b1
        BAT[i, 1] = b2
        BAT[i, 2] = b3
        BAT[i, 3] = b4

        # Innings 1 (first-batting side): set, no over cap beyond the loop.
        # Declaration position 1: lead = own score (own_prior = opp_prior = 0).
        sc1, wk1, bl1, state = _sim_innings_md(
            wicketP, scoreP, extrasP, wicketP_fb, scoreP_fb, extrasP_fb,
            b1, id_a + id_b - b1, innings_values[0], budget,
            -1, budget, 0, -1.0, 0.0, 0,
            H, use_declare, 0, 0.0, 0.0, lead_w, overs_w, state)
        S1[i] = sc1
        W1[i] = wk1
        O1[i] = bl1 / 6.0

        # Innings 2 (second-batting side): set, capped by the shared budget.
        c1 = bl1 // 6                                      # completed overs
        # Declaration position 2: lead = own - I1 (own_prior = 0, opp_prior = S1).
        sc2, wk2, bl2, state = _sim_innings_md(
            wicketP, scoreP, extrasP, wicketP_fb, scoreP_fb, extrasP_fb,
            b2, id_a + id_b - b2, innings_values[1], budget,
            budget - c1, budget, c1, -1.0, 0.0, 0,
            H, use_declare, 1, 0.0, sc1, lead_w, overs_w, state)
        S2[i] = sc2
        W2[i] = wk2
        O2[i] = bl2 / 6.0

        # Innings 3 (first-batting side again): run-rate break heuristic.
        c2 = bl2 // 6
        before3 = c1 + c2
        # Declaration position 3: lead = I1 + own - I2.
        sc3, wk3, bl3, state = _sim_innings_md(
            wicketP, scoreP, extrasP, wicketP_fb, scoreP_fb, extrasP_fb,
            b3, id_a + id_b - b3, innings_values[2], budget,
            budget - before3, budget, before3,
            -1.0, sc1 - sc2, 1,
            H, use_declare, 2, sc1, sc2, lead_w, overs_w, state)
        S3[i] = sc3
        W3[i] = wk3
        O3[i] = bl3 / 6.0

        # Innings 4 (second-batting side): chase target I1 + I3 - I2.
        c3 = bl3 // 6
        before4 = before3 + c3
        ct4 = sc1 + sc3 - sc2
        if ct4 < 0:
            # Nothing to chase: the chasing side already leads on aggregate
            # after three innings, so the match is decided — the fourth innings
            # is not bowled (mirrors the GPU and player engines).
            S4[i] = 0.0
            W4[i] = 0
            O4[i] = 0.0
        else:
            # Declaration position 4: lead = I2 + own - (I1 + I3). (In the
            # training data position 4 never declares: the fourth innings is
            # always a chase, so its hazard rows are all zero.)
            sc4, wk4, bl4, state = _sim_innings_md(
                wicketP, scoreP, extrasP, wicketP_fb, scoreP_fb, extrasP_fb,
                b4, id_a + id_b - b4, innings_values[3], budget,
                budget - before4, budget, before4,
                ct4, 0.0, 0,
                H, use_declare, 3, sc2, sc1 + sc3, lead_w, overs_w,
                state)
            S4[i] = sc4
            W4[i] = wk4
            O4[i] = bl4 / 6.0

    return S1, W1, O1, S2, W2, O2, S3, W3, O3, S4, W4, O4, BAT




# ---------------------------------------------------------------------------
# Public API (mirrors GPUMatchSimulator)
# ---------------------------------------------------------------------------
class NumbaMatchSimulator:
    """CPU Monte Carlo simulator using the same tables as the GPU engine.

    Parameters mirror ``GPUMatchSimulator`` except for ``use_gpu`` (always CPU).
    """

    def __init__(self, wicketP, scoreP, extrasP, team_ids, id_teams,
                 overs_map=None, innings_values=None, declare_model=False):
        if not _HAS_NUMBA:
            raise ImportError(
                "NumbaMatchSimulator requires Numba. Install it with "
                "`pip install numba`."
            )
        # Ensure C-contiguous float arrays so Numba sees a single concrete type.
        # Tables may come from a NumPy or CuPy builder; CuPy arrays are pulled
        # back to the host so the same tables can drive either engine.
        self.wicketP = self._to_numpy(wicketP)
        self.scoreP = self._to_numpy(scoreP)
        self.extrasP = self._to_numpy(extrasP)

        self.team_ids = team_ids
        self.id_teams = id_teams
        # Raw 1-based innings labels for table indexing. Default: one entry per
        # value on the table's innings axis (mirrors GPUMatchSimulator), so a
        # Test build (4 innings) drives 4-innings matches automatically.
        n_inn_axis = self.wicketP.shape[1]
        if innings_values is None:
            self.innings_values = list(range(1, n_inn_axis + 1))
        else:
            self.innings_values = list(innings_values)

        self.overs_map = overs_map or {"T20": 20, "ODI": 50, "ODM": 50,
                                        "Test": 450, "MDM": 450}

        # Innings-level fallback tables (summed across the over axis), matching
        # the GPU engine's ``_build_fallbacks``.
        self.wicketP_fb = self._normalise(self.wicketP.sum(axis=0))   # (n_innings, n_teams, n_teams, K)
        self.scoreP_fb = self._normalise(self.scoreP.sum(axis=0))     # (n_innings, n_teams, n_teams, K)
        self.extrasP_fb = self._normalise(self.extrasP.sum(axis=0))   # (n_innings, n_teams, K)

        # ---- Data-calibrated declaration model (multi-day formats) --------
        # (4, 12, 9) per-over declaration hazard on the fixed grid (see
        # ``declaration_model``). ``_use_declare`` = 0 disables the model
        # entirely (the kernels then behave exactly as before).
        self.declare_H = np.zeros(_DECL_TABLE_SHAPE, dtype=np.float64)
        self._use_declare = 0
        self._lead_w = float(LEAD_BIN_WIDTH)
        self._overs_w = float(OVERS_BIN_WIDTH)
        if declare_model:
            h = load_hazard()
            if h is not None:
                self.declare_H = np.ascontiguousarray(h, dtype=np.float64)
                self._use_declare = 1

    @staticmethod
    def _to_numpy(t):
        """Return ``t`` as a C-contiguous float32 NumPy array.

        Accepts NumPy or CuPy arrays (CuPy arrays are fetched with ``.get()``),
        so tables built on the GPU can drive this CPU engine directly.
        """
        if hasattr(t, "get"):              # CuPy array
            t = t.get()
        return np.ascontiguousarray(t, dtype=np.float32)

    @staticmethod
    def _normalise(t):
        sums = t.sum(axis=-1, keepdims=True)
        safe = np.where(sums > 0, sums, 1.0)
        return (t / safe).astype(np.float32)

    def simulate(self, n_sims, matchtype="T20", team_a=None, team_b=None, seed=None,
                 inningsorder=None):
        """Run ``n_sims`` matches between ``team_a`` and ``team_b``.

        Parameters
        ----------
        inningsorder : list of str, optional
            Fixed batting order applied to every simulation: a 2-team order is
            expanded to ``[t0, t1, t0, t1]`` for multi-day formats and used as
            given for limited overs; a 4-team order is used as-is for multi-day
            formats. ``None`` keeps the per-simulation random toss.

        Returns
        -------
        pd.DataFrame
            Same schema as ``GPUMatchSimulator.simulate``.
        """
        if seed is None:
            # Non-deterministic default so repeated calls give different results
            # (mirrors the GPU engine, which only seeds when a seed is passed).
            seed = int(np.random.default_rng().integers(0, 2**63))

        if matchtype in ("Test", "MDM"):
            return self._simulate_multiday(n_sims, team_a, team_b, matchtype,
                                          seed=seed, inningsorder=inningsorder)

        max_overs = self.overs_map.get(matchtype, 50)
        id_a = int(self.team_ids[team_a])
        id_b = int(self.team_ids[team_b])

        # Batting order for the two innings slots: per-sim random toss by
        # default, or the fixed order given by ``inningsorder``.
        if inningsorder is not None:
            order = _resolve_innings_order(inningsorder, 2, team_a, team_b)
            order_ids = np.array(
                [id_a if t == str(team_a) else id_b for t in order],
                dtype=np.int64)
            use_order = 1
        else:
            order_ids = np.zeros(2, dtype=np.int64)
            use_order = 0

        s1, w1, o1, s2, w2, o2, a_bf = _simulate_all(
            self.wicketP, self.scoreP, self.extrasP,
            self.wicketP_fb, self.scoreP_fb, self.extrasP_fb,
            id_a, id_b,
            int(self.innings_values[0]), int(self.innings_values[1]),
            max_overs, n_sims, seed, order_ids, use_order,
        )

        # Map batting-first flag to team names (vectorised).
        team1_name = np.where(a_bf, team_a, team_b)
        team2_name = np.where(a_bf, team_b, team_a)

        s1i = s1.astype(int)
        w1i = w1.astype(int)
        s2i = s2.astype(int)
        w2i = w2.astype(int)

        winner = np.where(s1 > s2, team1_name,
                          np.where(s2 > s1, team2_name, "Tie"))

        return pd.DataFrame({
            "Innings 1 Team": team1_name.tolist(),
            "Innings 1 Wickets": w1i.tolist(),
            "Innings 1 Score": s1i.tolist(),
            "Innings 1 Overs": o1.tolist(),
            "Innings 2 Team": team2_name.tolist(),
            "Innings 2 Wickets": w2i.tolist(),
            "Innings 2 Score": s2i.tolist(),
            "Innings 2 Overs": o2.tolist(),
            "Winner": winner.tolist(),
        })

    def _simulate_multiday(self, n_sims, team_a, team_b, matchtype, seed,
                           inningsorder=None):
        """Simulate a 4-innings multi-day match (Test/MDM), threaded over sims.

        Mirrors ``GPUMatchSimulator._simulate_multiday``: A-B-A-B innings
        order (random toss by default, or
        the fixed ``inningsorder`` applied to every simulation), a shared
        whole-match over budget (``overs_map[matchtype]``, default 450), the
        third-innings run-rate break heuristic
        ``(I3 + I1 - I2) / (450 - matchover) > 4``, the fourth-innings chase
        ``I1 + I3 - I2`` (a negative target means there is nothing to chase —
        the fourth innings is recorded as not bowled and the chasing side wins),
        and "Draw"/"Tie" outcomes.
        """
        budget = int(self.overs_map.get(matchtype, 450))
        id_a = int(self.team_ids[team_a])
        id_b = int(self.team_ids[team_b])

        # Batting order for the four innings slots: per-sim random toss by
        # default, or the fixed order given by ``inningsorder``.
        if inningsorder is not None:
            order = _resolve_innings_order(inningsorder, 4, team_a, team_b)
            order_ids = np.array(
                [id_a if t == str(team_a) else id_b for t in order],
                dtype=np.int64)
            use_order = 1
        else:
            order_ids = np.zeros(4, dtype=np.int64)
            use_order = 0

        _check_multiday_tables(self.innings_values, self.wicketP.shape[1],
                               matchtype)
        innings_labels = np.array(self.innings_values[:4], dtype=np.int64)

        S1, W1, O1, S2, W2, O2, S3, W3, O3, S4, W4, O4, BAT = _simulate_all_multiday(
            self.wicketP, self.scoreP, self.extrasP,
            self.wicketP_fb, self.scoreP_fb, self.extrasP_fb,
            id_a, id_b, innings_labels, budget, n_sims, seed,
            order_ids, use_order,
            self.declare_H, self._use_declare,
            self._lead_w, self._overs_w,
        )

        # Map each innings' batting team id to its name (vectorised).
        team1_name = np.where(BAT[:, 0] == id_a, team_a, team_b)
        team2_name = np.where(BAT[:, 1] == id_a, team_a, team_b)
        team3_name = np.where(BAT[:, 2] == id_a, team_a, team_b)
        team4_name = np.where(BAT[:, 3] == id_a, team_a, team_b)

        S1i = S1.astype(int)
        W1i = W1.astype(int)
        S2i = S2.astype(int)
        W2i = W2.astype(int)
        S3i = S3.astype(int)
        W3i = W3.astype(int)
        S4i = S4.astype(int)
        W4i = W4.astype(int)

        # tm.testmatch winner logic: first-innings side totals I1+I3 vs the
        # chasing side's I2+I4; if the first side is ahead but the fourth
        # innings is not all out, the match is drawn.
        first_total = S1i + S3i
        second_total = S2i + S4i
        winner = np.where(
            second_total > first_total, team2_name,
            np.where((first_total > second_total) & (W4i < 10), "Draw",
                     np.where(first_total > second_total, team1_name, "Tie")))

        return pd.DataFrame({
            "Innings 1 Team": team1_name.tolist(),
            "Innings 1 Wickets": W1i.tolist(),
            "Innings 1 Score": S1i.tolist(),
            "Innings 1 Overs": O1.tolist(),
            "Innings 2 Team": team2_name.tolist(),
            "Innings 2 Wickets": W2i.tolist(),
            "Innings 2 Score": S2i.tolist(),
            "Innings 2 Overs": O2.tolist(),
            "Innings 3 Team": team3_name.tolist(),
            "Innings 3 Wickets": W3i.tolist(),
            "Innings 3 Score": S3i.tolist(),
            "Innings 3 Overs": O3.tolist(),
            "Innings 4 Team": team4_name.tolist(),
            "Innings 4 Wickets": W4i.tolist(),
            "Innings 4 Score": S4i.tolist(),
            "Innings 4 Overs": O4.tolist(),
            "Winner": winner.tolist(),
        })
