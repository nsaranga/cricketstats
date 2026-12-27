"""
Player-based GPU Monte Carlo cricket match simulator.

This is the player-level counterpart of ``gpu_matchsim.GPUMatchSimulator``.
It keeps the *identical match-progression logic* — 2-innings limited-overs
games (T20/ODI/ODM) where the chase ends the match, and 4-innings multi-day
games (Test/MDM) with a shared whole-match over budget (450 overs by
default), the third-innings run-rate break heuristic
``(I3 + I1 - I2) / (450 - matchover) > 4``, a fourth-innings chase target
``I1 + I3 - I2`` and "Draw" as a possible outcome — but replaces the
team-level probability lookup with player-level conditioning:

* Every ball is sampled from a distribution that depends on **both** the
  individual batter on strike and the individual bowler facing them:

      P(outcome | batter, bowler)  ∝  P_batter(outcome) * P_bowler(outcome)

  The two marginals come from ``prob_tables.ProbTableBuilder.build_player_tables``
  (combined multiplicatively rather than as an additive mixture).

* Composition mode (``composition=`` kwarg of the simulator):

  * ``"lift"`` (default): ``P ∝ P_batter * P_bowler / P_base`` — the naive-
    Bayes composition of two independent pieces of evidence about the same
    outcome. Average batter-vs-bowler matchups reproduce the historical base
    rate, while extreme matchups sharpen multiplicatively. A *raw* normalised
    product (``"product"``) shrinks rare outcomes quadratically (0.04*0.04 →
    ~0.2%), which starves wickets and collapses innings totals; the base-rate
    correction is what makes the multiplicative idea behave.
  * ``"product"``: the literal normalised product ``P ∝ P_batter * P_bowler``.

* A bowler is drawn once per over per simulation from the bowling side's
  empirical per-bowler usage distribution, so the bowler identity (and
  therefore the ball outcome) varies through the innings.

* Strike is tracked explicitly: the striker faces the ball, odd-scoring balls
  and the end of an over rotate the strike, and a wicket brings in the next
  batter from the team's historical batting order (batters ranked by balls
  faced in the data).

Game-state conditioning: when the tables are built
with ``condition_state=True``, batter tables are indexed additionally by the
striker's *balls faced* bin (edges ``BATTER_BF_EDGES``) and bowler tables by
the *over of the innings* bin (edges ``BOWLER_OVER_EDGES``). The simulator
tracks both counters per simulation and looks up the state-appropriate rows
for every ball, so each ball's outcome depends on *who* is on strike, *how
long they have been in*, *who* is bowling and *what stage* the innings is at.

Usage::

    from prob_tables import ProbTableBuilder
    from player_gpu_matchsim import PlayerGPUMatchSimulator

    builder = ProbTableBuilder()
    builder.extract(ballresult_df)          # needs Batter + Bowler columns
    tables = builder.build_player_tables()

    sim = PlayerGPUMatchSimulator(tables, team_ids=builder.team_ids,
                                  id_teams=builder.id_teams)
    results = sim.simulate(n_sims=100_000, matchtype="T20",
                           team_a="Australia", team_b="India")
"""

import os
import sys

import numpy as np
import pandas as pd

# Make the sibling modules (prob_tables, gpu_matchsim, run_player_sim, ...) importable
# when this file is imported directly from a Jupyter notebook or script,
# regardless of the current working directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
for _p in (_HERE, _PARENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prob_tables import BATTER_BF_EDGES, BOWLER_OVER_EDGES
from declaration_model import (LEAD_BIN_WIDTH, OVERS_BIN_WIDTH,
                               TABLE_SHAPE as _DECL_TABLE_SHAPE,
                               load_hazard)

# Numba is optional: the vectorised engine works without it. Only
# ``NumbaPlayerMatchSimulator`` needs it, and that class raises a clear
# ImportError on construction when numba is missing (mirrors gpu_matchsim).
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


def _require_cupy():
    """Import and return CuPy, raising a clear error if it is unavailable.

    There is deliberately no NumPy fallback: ``PlayerGPUMatchSimulator`` is
    the GPU (CuPy) engine. For CPU simulation use
    ``NumbaPlayerMatchSimulator``.
    """
    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError(
            "PlayerGPUMatchSimulator requires CuPy (GPU). Install a CuPy "
            "build matching your CUDA/ROCm setup (e.g. `pip install "
            "cupy-cuda12x`), or construct NumbaPlayerMatchSimulator instead "
            "to run on the CPU with Numba."
        ) from exc
    return cp


class PlayerGPUMatchSimulator:
    """Vectorised Monte Carlo match simulator over per-player marginals.

    Parameters
    ----------
    player_tables : dict
        The dict returned by ``ProbTableBuilder.build_player_tables()``:
        ``wicketBatterP``, ``wicketBowlerP``, ``scoreBatterP``,
        ``scoreBowlerP``, ``extrasBowlerP``, ``team_batters``,
        ``team_bowlers``.
    team_ids : dict
        ``team name -> integer id`` mapping from the builder (indexes the
        ``team_batters`` / ``team_bowlers`` entries and the team axis used
        here).
    id_teams : list
        List of team names indexed by their id.
    overs_map : dict, optional
        ``matchtype -> overs``, same meaning as in ``GPUMatchSimulator``.
    use_gpu : bool
        Must be True: this class is the GPU (CuPy) engine and requires CuPy
        (a clear ImportError is raised if it is unavailable). For CPU
        simulation construct ``NumbaPlayerMatchSimulator`` instead.
    declare_model : bool
        Enable the data-calibrated declaration model for multi-day formats
        (``declaration_model.py``): each over boundary of a multi-day innings
        samples Bernoulli(h) from the shipped hazard table, so sides declare
        when they have a lead and enough time left. This is what frees overs
        for the fourth innings (fixes the budget-exhaustion bug). Defaults to
        off; the ``run_player_sim`` entry points enable it automatically for
        Test/MDM when the table pickle is available.
    """

    def __init__(self, player_tables, team_ids, id_teams,
                 overs_map=None, use_gpu=True, composition="lift",
                 declare_model=False):
        if not use_gpu:
            raise ValueError(
                "PlayerGPUMatchSimulator is the GPU (CuPy) engine. For CPU "
                "simulation use NumbaPlayerMatchSimulator instead."
            )
        self.cp = _require_cupy()
        self.team_ids = team_ids
        self.id_teams = list(id_teams)
        self.n_teams = len(self.id_teams)

        # Move the marginal tables onto the GPU.
        self.wicketBatterP = self._to_device(player_tables["wicketBatterP"])
        self.wicketBowlerP = self._to_device(player_tables["wicketBowlerP"])
        self.scoreBatterP = self._to_device(player_tables["scoreBatterP"])
        self.scoreBowlerP = self._to_device(player_tables["scoreBowlerP"])
        self.extrasBowlerP = self._to_device(player_tables["extrasBowlerP"])

        self.overs_map = overs_map or {"T20": 20, "ODI": 50, "ODM": 50,
                                        "Test": 450, "MDM": 450}

        # Composition of the batter/bowler marginals at sampling time:
        #   "lift"    -> P ∝ P_batter * P_bowler / P_base  (default;
        #                preserves the population base rate for average
        #                matchups, sharpens multiplicatively for extreme ones)
        #   "product" -> P ∝ P_batter * P_bowler           (literal product;
        #                shrinks rare outcomes quadratically — see module notes)
        self.composition = composition
        # Fallback bases (uniform) if a caller passes tables without them.
        _default_w = np.array([0.5, 0.5])
        _default_s = np.full(self.scoreBatterP.shape[-1], 1.0 /
                             self.scoreBatterP.shape[-1])
        self.base_wicketP = self._to_device(
            player_tables.get("base_wicketP", _default_w))
        self.base_scoreP = self._to_device(
            player_tables.get("base_scoreP", _default_s))

        # ---- Game-state conditioning --------------------------------
        # When the tables were built with ``condition_state=True`` the batter
        # tables are (n_batters, n_bf, K) — indexed by the striker's balls-
        # faced bin — and the bowler tables are (n_bowlers, n_ob, K) —
        # indexed by the over bin of the innings. The simulator tracks both
        # state counters per simulation (see ``_simulate_innings``).
        # ``wicketBatterP`` may already live on the GPU (cupy), which rejects
        # implicit conversion — inspect the shape attribute directly.
        self.cond_state = bool(player_tables.get(
            "condition_state", len(getattr(self.wicketBatterP, "shape", ())) == 3))
        if self.cond_state:
            self._bf_edges_np = np.asarray(
                player_tables.get("batter_state_edges") or BATTER_BF_EDGES,
                dtype=np.int64)
            self._ob_edges_np = np.asarray(
                player_tables.get("bowler_state_edges") or BOWLER_OVER_EDGES,
                dtype=np.int64)
            self._bf_edges_dev = self._to_device(self._bf_edges_np)
        else:
            self._bf_edges_np = self._ob_edges_np = None

        # ---- Dense per-team structures indexed by team id ----------------
        # bat_order: (n_teams, 11) int32 — batting order, batters ranked by
        # balls faced in the data; padded by repetition for thin teams.
        # bowl_usage: (n_teams, n_bowlers) float32 — bowler usage probs.
        n_b = self.wicketBatterP.shape[0]
        n_w = self.wicketBowlerP.shape[0]
        bat_order = np.zeros((self.n_teams, 11), dtype=np.int64)
        bowl_usage = np.zeros((self.n_teams, n_w), dtype=np.float64)
        for ti, team in enumerate(self.id_teams):
            order = np.asarray(self._to_numpy(player_tables["team_batters"][team]),
                               dtype=np.int64)
            if order.size < 11:
                order = np.concatenate([order, np.full(11 - order.size,
                                                       order[-1] if order.size else 0)])
            bat_order[ti] = order[:11]
            usage = np.asarray(self._to_numpy(player_tables["team_bowlers"][team]),
                               dtype=np.float64)
            bowl_usage[ti] = usage

        self.bat_order = self._to_device(self.cp.asarray(bat_order))
        self.bowl_usage = self._to_device(self.cp.asarray(bowl_usage))

        # ---- Optional user-defined bowler weighting ------------
        # When the tables carry per-team weighted mixtures of the listed
        # bowlers' marginal rows (``bowler_mix_*``, built by
        # ``ProbTableBuilder.build_custom_player_tables`` with a
        # ``bowler_weights`` spec), the bowling side's per-over outcome
        # distribution is the weighted mixture ``sum_i w_i * P_bowler_i``
        # instead of a single sampled bowler's row. Rows are (n_teams, K);
        # a team is "mixed" where its mixture row sums to > 0.
        self.mix_flag = None
        mix_w = player_tables.get("bowler_mix_wicket")
        mix_s = player_tables.get("bowler_mix_score")
        mix_e = player_tables.get("bowler_mix_extras")
        if mix_w is not None:
            self.mix_wicketP = self._to_device(mix_w)
            self.mix_scoreP = self._to_device(mix_s)
            self.mix_extrasP = self._to_device(mix_e)
            # Per-team "has a weighted mix" flag: a team counts as mixed if
            # any of its mixture rows (possibly over-state-sliced) is positive.
            _mw = np.asarray(self._to_numpy(self.mix_wicketP), dtype=float)
            flag = _mw.reshape(_mw.shape[0], -1).sum(axis=1) > 0
            self.mix_flag = self._to_device(np.asarray(flag, dtype=bool))
        else:
            self.mix_wicketP = self.mix_scoreP = self.mix_extrasP = None

        # ---- Innings conditioning (optional) ------------------------------
        # When the tables were built with ``condition_innings=True`` every
        # outcome table carries an innings axis: shape (n_player, n_innings,
        # [n_state], outcome), indexed by the raw 1-based innings label of
        # the match innings being simulated (limited-overs: 1-2; multi-day:
        # 1-4).  ``_simulate_innings`` gathers the current innings' slice.
        self.cond_innings = bool(player_tables.get("condition_innings", False))
        self.n_inn_axis = (int(self.wicketBatterP.shape[1])
                           if self.cond_innings else 1)
        if not self.cond_state:
            # With state conditioning off the builder emits a dummy state axis
            # of length 1; drop it so the tables are (n_player, K) or, with
            # innings conditioning, (n_player, n_innings, K).
            self.wicketBatterP = self._drop_state_axis(self.wicketBatterP)
            self.wicketBowlerP = self._drop_state_axis(self.wicketBowlerP)
            self.scoreBatterP = self._drop_state_axis(self.scoreBatterP)
            self.scoreBowlerP = self._drop_state_axis(self.scoreBowlerP)
            self.extrasBowlerP = self._drop_state_axis(self.extrasBowlerP)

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

    # ------------------------------------------------------------------
    # Device handling
    # ------------------------------------------------------------------
    def _to_device(self, t):
        """Return ``t`` as a CuPy array on the GPU."""
        return self.cp.asarray(t)

    def _to_numpy(self, t):
        """Return a NumPy array from a CuPy or NumPy tensor."""
        if hasattr(t, "get"):
            return t.get()
        return np.asarray(t)

    def _drop_state_axis(self, t):
        """Squeeze a trailing dummy state axis of length 1 from (..., 1, K)."""
        a = self._to_numpy(t)
        if a.ndim >= 2 and a.shape[-2] == 1:
            a = a.reshape(*a.shape[:-2], a.shape[-1])
        return self._to_device(a)

    # ------------------------------------------------------------------
    # Vectorised categorical sampling
    # ------------------------------------------------------------------
    @staticmethod
    def sample_categorical(probs, cp):
        """Sample one category per row from heterogeneous distributions.

        Rows need not sum exactly to 1: the cumulative sum is compared against
        a uniform draw and the *first* bin whose cumulative mass reaches the
        draw is returned, so any positive rows sample correctly after
        normalisation. Rows that are all-zero return index 0.
        """
        N = probs.shape[0]
        sums = cp.sum(probs, axis=1, keepdims=True)
        safe = cp.where(sums > 0, sums, 1.0)
        p = probs / safe
        u = cp.random.rand(N)[:, None]
        cdf = cp.cumsum(p, axis=1)
        return cp.argmax(cdf >= u, axis=1)

    def _compose(self, rows_a, rows_b, base=None):
        """Sample one category per simulation from the multiplicative
        composition of two already-gathered distribution rows.

        ``rows_a`` and ``rows_b`` are (N, K) rows of the batter's and the
        bowling side's distributions. With ``composition="product"`` the
        combination is the literal normalised product ``P ∝ P_a * P_b``;
        with the default ``composition="lift"`` the population base rate is
        divided out, ``P ∝ P_a * P_b / P_base``, which keeps average
        player-vs-player matchups at the historical base rate while still
        sharpening multiplicatively for favourable/unfavourable ones.
        """
        cp = self.cp
        prod = rows_a * rows_b                  # (N, K)
        if self.composition == "lift" and base is not None:
            b = base.astype(prod.dtype)
            prod = prod / cp.where(b > 0, b, cp.asarray(b.dtype.type(1.0)))
        return self.sample_categorical(prod, cp)

    def _combine_sample(self, table_a, idx_a, table_b, idx_b, base=None):
        """Gather two tables at per-sim indices and compose (see ``_compose``)."""
        return self._compose(table_a[idx_a], table_b[idx_b], base=base)

    # ------------------------------------------------------------------
    # Innings simulation (vectorised over all sims)
    # ------------------------------------------------------------------
    def _simulate_innings(self, n_sims, bat_team_ids, bowl_team_ids, max_overs,
                          target, chase_target=None, draw_break=None,
                          budget=450, overs_before=None, over_cap=None,
                          declare_ctx=None, innings_label=1):
        """Simulate one innings for every active match in parallel.

        The progression/termination parameters (``target``, ``chase_target``,
        ``draw_break``, ``budget``, ``overs_before``, ``over_cap``) mean
        exactly the same thing as in ``gpu_matchsim.GPUMatchSimulator
        ._simulate_innings``: the match-progression logic is identical; only
        the per-ball probability lookup differs (player marginals combined
        multiplicatively, with explicit strike tracking and per-over bowler
        selection).

        ``bat_team_ids`` / ``bowl_team_ids`` are (n_sims,) int arrays giving
        the batting and bowling team (id) for every simulation.

        ``declare_ctx`` is a ``(position, own_prior, opp_prior)`` tuple enabling
        the data-calibrated declaration model for this innings (see
        ``declaration_model``): at each over boundary the state
        ``(innings position, lead bin, remaining-overs bin)`` selects a
        per-over declaration hazard, and each active sim samples
        Bernoulli(h); a fire ends the innings like an all-out would.
        ``own_prior`` / ``opp_prior`` are (n_sims,) arrays such that the lead
        is ``own_prior + score - opp_prior`` (position 1 uses own score,
        later positions the aggregate lead over the opposition).

        ``innings_label`` is the raw 1-based innings label of this innings of
        the match (1 for the first, ... 4 for the fourth).  When the tables
        are innings-conditioned it selects the innings slice of every player
        table; it is clamped into the table's innings axis.

        Returns ``(score, wkts, overs)`` arrays of shape (N,).
        """
        cp = self.cp
        score = cp.zeros(n_sims, dtype=cp.float32)
        wkts = cp.zeros(n_sims, dtype=cp.int32)
        balls = cp.zeros(n_sims, dtype=cp.int32)   # legal deliveries bowled
        active = cp.ones(n_sims, dtype=bool)
        if overs_before is None:
            overs_before = cp.zeros(n_sims, dtype=cp.int32)

        # Per-sim batting order rows and bowling-side bowler usage rows.
        orders = self.bat_order[bat_team_ids]           # (N, 11)
        usage = self.bowl_usage[bowl_team_ids]          # (N, n_bowlers)

        # Innings-table axis slot for this innings (0-based; tables are
        # indexed by the raw 1-based innings label, so slot 0 is unused).
        if self.cond_innings:
            inn = int(min(max(int(innings_label), 0), self.n_inn_axis - 1))
        else:
            inn = 0

        # Per-sim user-weighted bowler mixtures (constant through the innings;
        # only teams with a ``bowler_weights`` spec have a positive mix flag).
        if self.mix_flag is not None:
            mixed = self.mix_flag[bowl_team_ids]                # (N,) bool
            if self.cond_state:
                # Gathered per over inside the loop (state + innings axes).
                mix_w_rows = mix_s_rows = mix_e_rows = None
            elif self.cond_innings:
                mix_w_rows = self.mix_wicketP[bowl_team_ids, inn]
                mix_s_rows = self.mix_scoreP[bowl_team_ids, inn]
                mix_e_rows = self.mix_extrasP[bowl_team_ids, inn]
            else:
                mix_w_rows = self.mix_wicketP[bowl_team_ids]     # (N, 2)
                mix_s_rows = self.mix_scoreP[bowl_team_ids]       # (N, K)
                mix_e_rows = self.mix_extrasP[bowl_team_ids]      # (N, K)
        else:
            mixed = None

        # Openers: first two batters in the historical batting order.
        striker = orders[:, 0].copy()
        nonstriker = orders[:, 1].copy()

        # Balls faced *before* the current ball, per batter role (striker /
        # non-striker). Only used when the tables are state-conditioned.
        if self.cond_state:
            bfA = cp.zeros(n_sims, dtype=cp.int64)
            bfB = cp.zeros(n_sims, dtype=cp.int64)

        arange = cp.arange(n_sims)

        for over in range(max_overs):
            if not bool(cp.any(active)):
                break

            # Shared whole-match budget: sims that have used up their over cap
            # stop before this over is bowled.
            if over_cap is not None:
                active &= over < over_cap
                if not bool(cp.any(active)):
                    break

            # Over-boundary break condition (multi-day formats). The
            # fourth-innings chase is checked per ball instead (see below),
            # so the innings ends on the winning run.
            if draw_break is not None:
                remaining = budget - overs_before - over
                if bool(cp.any(active & remaining > 0)):
                    rr = (score + draw_break) / cp.where(remaining > 0, remaining, 1)
                    active &= ~(active & (rr > 4.0))

            # One bowler per over per simulation, drawn from the bowling
            # side's empirical bowler-usage distribution.
            bowler = self.sample_categorical(usage, cp)

            if self.cond_state:
                # Over-bin for this over: selects the bowler tables' state
                # slice (and the matching base-rate row).
                # Clamp into the last (catch-all) over-bin: tables have
                # len(edges) state rows, so searchsorted's len(edges) result
                # must map back to the final row.
                ob = min(int(np.searchsorted(self._ob_edges_np, over,
                                             side="right")),
                         len(self._ob_edges_np) - 1)
                if self.cond_innings:
                    rows_wB = self.wicketBowlerP[:, inn, ob]
                    rows_sB = self.scoreBowlerP[:, inn, ob]
                    rows_eB = self.extrasBowlerP[:, inn, ob]
                    if mixed is not None:
                        mix_w_rows = self.mix_wicketP[bowl_team_ids, inn, ob]
                        mix_s_rows = self.mix_scoreP[bowl_team_ids, inn, ob]
                        mix_e_rows = self.mix_extrasP[bowl_team_ids, inn, ob]
                else:
                    rows_wB = self.wicketBowlerP[:, ob]
                    rows_sB = self.scoreBowlerP[:, ob]
                    rows_eB = self.extrasBowlerP[:, ob]
                    if mixed is not None:
                        mix_w_rows = self.mix_wicketP[bowl_team_ids, ob]
                        mix_s_rows = self.mix_scoreP[bowl_team_ids, ob]
                        mix_e_rows = self.mix_extrasP[bowl_team_ids, ob]
                base_w = self.base_wicketP[ob]
                base_s = self.base_scoreP[ob]

            for _ball in range(6):
                if not bool(cp.any(active)):
                    break

                # Count the delivery for every active sim.
                balls[active] += 1

                # ---- Wicket outcome: composition of batter & bowler tables ----
                if self.cond_state:
                    # Striker's balls-faced bin *before* this delivery,
                    # clamped into the final catch-all bin (tables carry
                    # len(edges) rows, not len(edges)+1).
                    fb = cp.minimum(
                        cp.searchsorted(self._bf_edges_dev, bfA, side="right"),
                        len(self._bf_edges_dev) - 1)
                else:
                    fb = None
                if self.cond_state:
                    rows_wq = rows_wB[bowler]
                elif self.cond_innings:
                    rows_wq = self.wicketBowlerP[bowler, inn]
                else:
                    rows_wq = self.wicketBowlerP[bowler]
                if mixed is not None:
                    # User-weighted teams use the weighted mixture of the
                    # listed bowlers' rows instead of the sampled bowler's.
                    rows_wq = cp.where(mixed[:, None], mix_w_rows, rows_wq)
                if self.cond_state:
                    batter_w_rows = (self.wicketBatterP[striker, inn, fb]
                                     if self.cond_innings
                                     else self.wicketBatterP[striker, fb])
                    base_w_use = base_w
                elif self.cond_innings:
                    batter_w_rows = self.wicketBatterP[striker, inn]
                    base_w_use = self.base_wicketP
                else:
                    batter_w_rows = self.wicketBatterP[striker]
                    base_w_use = self.base_wicketP
                out_sample = self._compose(batter_w_rows, rows_wq,
                                           base=base_w_use)
                is_out = (out_sample == 1) & active
                if bool(cp.any(is_out)):
                    wkts[is_out] += 1
                    # The dismissed striker is replaced by the next batter in
                    # the team's batting order: the openers occupy order[0:2],
                    # so after the k-th wicket falls, order[k+1] comes in.
                    new_idx = cp.minimum(wkts + 1, 10)
                    new_batter = orders[arange, new_idx]
                    striker[is_out] = new_batter[is_out]

                # ---- Runs + extras for non-wicket balls ----
                not_out = (~is_out) & active
                if bool(cp.any(not_out)):
                    if self.cond_state:
                        rows_sq = rows_sB[bowler[not_out]]
                        rows_e = rows_eB[bowler[not_out]]
                    elif self.cond_innings:
                        rows_sq = self.scoreBowlerP[bowler[not_out], inn]
                        rows_e = self.extrasBowlerP[bowler[not_out], inn]
                    else:
                        rows_sq = self.scoreBowlerP[bowler[not_out]]
                        rows_e = self.extrasBowlerP[bowler[not_out]]
                    if mixed is not None:
                        m = mixed[not_out]
                        rows_sq = cp.where(m[:, None], mix_s_rows[not_out],
                                           rows_sq)
                        rows_e = cp.where(m[:, None], mix_e_rows[not_out],
                                          rows_e)
                    if self.cond_state:
                        batter_s_rows = (
                            self.scoreBatterP[striker[not_out], inn,
                                              fb[not_out]]
                            if self.cond_innings
                            else self.scoreBatterP[
                                striker[not_out], fb[not_out]])
                        base_s_use = base_s
                    elif self.cond_innings:
                        batter_s_rows = self.scoreBatterP[
                            striker[not_out], inn]
                        base_s_use = self.base_scoreP
                    else:
                        batter_s_rows = self.scoreBatterP[striker[not_out]]
                        base_s_use = self.base_scoreP
                    runs_sample = self._compose(batter_s_rows,
                                                rows_sq, base=base_s_use)
                    extras_sample = self.sample_categorical(rows_e, cp)
                    total = (runs_sample + extras_sample).astype(cp.float32)
                    score[not_out] += total

                    # Strike rotation: odd aggregate (runs + extras) swaps the
                    # batters; a wicket ball has already replaced the striker.
                    odd = (total.astype(cp.int32) % 2) == 1
                    if bool(cp.any(odd)):
                        # Build a full-size boolean mask. Chained fancy
                        # indexing like ``striker[not_out][odd] = ...``
                        # writes into a temporary copy and silently no-ops.
                        flip = cp.zeros(n_sims, dtype=bool)
                        flip[not_out] = odd
                        s = striker[flip]
                        striker[flip] = nonstriker[flip]
                        nonstriker[flip] = s
                        if self.cond_state:
                            b = bfA[flip]
                            bfA[flip] = bfB[flip]
                            bfB[flip] = b

                # ---- State bookkeeping: the striker has faced one more ball ----
                if self.cond_state:
                    bfA[active] += 1
                    if bool(cp.any(is_out)):
                        # Dismissed striker replaced by a new batter on 0.
                        bfA[is_out] = 0

                # ---- Termination: all out, or target/chase passed on this ball ----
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
                # trailing declarations (0/877 third-innings declarations),
                # so bin 0's small-lead hazard must not fire for trailing sims.
                h = cp.where(lead < 0, 0.0, h)
                fire = active & (cp.random.rand(n_sims) < h)
                if bool(cp.any(fire)):
                    active &= ~fire

            # End of over: rotate the strike (all sims; finished ones are idle).
            s, n = striker, nonstriker
            striker, nonstriker = n.copy(), s.copy()
            if self.cond_state:
                ba, bb = bfA, bfB
                bfA, bfB = bb.copy(), ba.copy()

        overs = balls / 6.0
        return score, wkts, overs

    # ------------------------------------------------------------------
    # Innings order (toss / user-specified inningsorder)
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_innings_order(inningsorder, n_positions, team_a, team_b):
        """Normalise a user-supplied ``inningsorder`` (same rules as
        ``GPUMatchSimulator._resolve_innings_order``)."""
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

    def _innings_order_arrays(self, n_sims, n_positions, team_a, team_b,
                               inningsorder):
        """Return a list of ``(bat_ids, bowl_ids, names)`` tuples, one per
        innings position (identical semantics to the team simulator)."""
        id_a = int(self.team_ids[team_a])
        id_b = int(self.team_ids[team_b])
        out = []

        if inningsorder is not None:
            order = self._resolve_innings_order(inningsorder, n_positions,
                                                team_a, team_b)
            for k in range(n_positions):
                id_k = id_a if str(order[k]) == str(team_a) else id_b
                bat_ids = self.cp.full((n_sims,), id_k, dtype=self.cp.int32)
                bowl_ids = self.cp.full((n_sims,), id_a + id_b - id_k,
                                        dtype=self.cp.int32)
                names = np.full((n_sims,), order[k], dtype=object)
                out.append((bat_ids, bowl_ids, names))
            return out

        # Random toss per simulation.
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
    def simulate(self, n_sims, matchtype="T20", team_a=None, team_b=None,
                 seed=None, inningsorder=None):
        """Run ``n_sims`` matches between ``team_a`` and ``team_b``.

        Same signature, options and output schema as
        ``GPUMatchSimulator.simulate``:

        * Limited-overs (``T20``/``ODI``/``ODM``): Innings 1/2
          Team/Wickets/Score/Overs + Winner (9 columns).
        * Multi-day (``Test``/``MDM``): Innings 1-4 + Winner (17 columns).
        """
        if seed is not None:
            self.cp.random.seed(seed)

        if matchtype in ("Test", "MDM"):
            return self._simulate_multiday(n_sims, team_a, team_b, matchtype,
                                           inningsorder=inningsorder)

        max_overs = self.overs_map.get(matchtype, 50)

        (bat_idx, bowl_idx, team1_name), (bat_idx2, bowl_idx2, team2_name) = \
            self._innings_order_arrays(n_sims, 2, team_a, team_b, inningsorder)

        # Innings 1: set.
        score1, wkts1, overs1 = self._simulate_innings(
            n_sims, bat_idx, bowl_idx, max_overs=max_overs, target=None,
            innings_label=1)

        # Innings 2: chase.
        target = score1 + 1.0
        score2, wkts2, overs2 = self._simulate_innings(
            n_sims, bat_idx2, bowl_idx2, max_overs=max_overs, target=target,
            innings_label=2)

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
        """Simulate a 4-innings multi-day match (Test/MDM).

        Mirrors ``gpu_matchsim.GPUMatchSimulator._simulate_multiday``:
        A-B-A-B innings order from the
        toss (or a fixed ``inningsorder``), a shared whole-match over budget
        (default 450), the third-innings run-rate break heuristic
        ``(I3 + I1 - I2) / (450 - matchover) > 4``, a fourth-innings chase
        target ``I1 + I3 - I2`` (a negative target means there is nothing to
        chase — the fourth innings is recorded as not bowled and the chasing
        side wins), and "Draw"/"Tie" outcomes.
        """
        cp = self.cp
        budget = int(self.overs_map.get(matchtype, 450))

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

        # Innings 1: set, no target.
        score1, wkts1, overs1 = self._simulate_innings(
            n_sims, bat1, bowl1, max_overs=budget, target=None,
            declare_ctx=ctx1, innings_label=1)

        if self.declare_H is not None:
            ctx2 = (1, zero, score1)        # position 2: lead = own - I1
        else:
            ctx2 = None

        # Overs bowled before innings 2 (the match clock the declaration
        # hazard is calibrated on: remaining = budget - match overs so far).
        overs_before_2 = self._to_numpy(overs1).astype(np.int64)

        # Innings 2: set, no target; shared budget.
        score2, wkts2, overs2 = self._simulate_innings(
            n_sims, bat2, bowl2, max_overs=budget, target=None,
            overs_before=self._to_device(cp.asarray(overs_before_2)),
            over_cap=self._to_device(cp.asarray(budget - overs_before_2)),
            declare_ctx=ctx2, innings_label=2)

        # Overs bowled so far for the run-rate denominator.
        overs_before_3 = (self._to_numpy(overs1).astype(np.int64) +
                          self._to_numpy(overs2).astype(np.int64))

        # Innings 3: run-rate break heuristic towards a draw.
        draw_break = (self._to_numpy(score1).astype(np.float64)
                      - self._to_numpy(score2).astype(np.float64))
        if self.declare_H is not None:
            ctx3 = (2, score1, score2)      # position 3: lead = I1 + own - I2
        else:
            ctx3 = None
        score3, wkts3, overs3 = self._simulate_innings(
            n_sims, bat3, bowl3, max_overs=budget, target=None,
            draw_break=self._to_device(cp.asarray(draw_break)),
            budget=budget,
            overs_before=self._to_device(cp.asarray(overs_before_3)),
            over_cap=self._to_device(cp.asarray(budget - overs_before_3)),
            declare_ctx=ctx3, innings_label=3)

        # Innings 4: chase target I1 + I3 - I2; ends when score > target.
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
            n_sims, bat4, bowl4, max_overs=budget, target=None,
            chase_target=self._to_device(cp.asarray(chase_target)),
            budget=budget,
            overs_before=self._to_device(cp.asarray(overs_before_4)),
            over_cap=self._to_device(cp.asarray(budget - overs_before_4)),
            declare_ctx=ctx4, innings_label=4)

        # ---- Winner determination (mirrors the team simulator / tm.testmatch) ----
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


# =========================================================================
# Engine 2: Numba parallel-CPU player-level simulator
# (NumbaPlayerMatchSimulator)
# =========================================================================
#
# A CPU port of ``PlayerGPUMatchSimulator`` with the same ball-by-ball
# semantics as the GPU engine, compiled by numba and parallelised over
# simulations with ``prange``.  The tables come from ``build_player_tables``
# (or ``build_custom_player_tables`` with ``condition_state=True``) and are
# converted to C-contiguous float32 copies by the class.
#
# Distributional-equivalence notes (not bit-equivalence -- the RNG streams
# differ per engine, so the same seed does not reproduce across engines):
#
# * All-zero (unvisited) rows return index 0, matching numpy player
#   ``sample_categorical`` (which returns ``argmax(cdf >= u) == 0`` for an
#   empty normalised cdf), NOT the team numba ``_sample`` uniform fallback.
# * State axes are binned with a linear scan that counts edges <= value
#   (numba has no ``searchsorted``); for monotone edges this equals
#   ``searchsorted(edges, value, side="right")`` clamped to the last bin.
# * Wicket sampling is a two-pass composition without a scratch buffer
#   (pass 1 accumulates the composed mass in float64, pass 2 walks the
#   cumulative), mirroring ``_compose`` + ``sample_categorical``.


# ---------------------------------------------------------------------------
# Self-contained PRNG (thread-safe per-sim state, version-independent)
# Mirrors gpu_matchsim.NumbaMatchSimulator's helpers; copied here so this
# module keeps no import dependency on the team simulator.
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
def _bin_index(edges, value):
    """Bin index for an upper-edge table.

    Counts the edges <= value (edges are monotone non-decreasing), which
    matches ``np.searchsorted(edges, value, side="right")``, then clamps to
    the last bin (``len(edges) - 1``), mirroring the builder's
    ``state_bin_index`` convention and the GPU engine's clamped
    ``searchsorted`` lookups.
    """
    n = edges.shape[0]
    k = 0
    for j in range(n):
        if edges[j] <= value:
            k = j + 1
        else:
            break
    if k > n - 1:
        k = n - 1
    return k


@njit(cache=True, inline="always")
def _sample_row(state, row):
    """Sample one category index from a 1-D probability ``row`` (length K).

    Mirrors numpy player ``sample_categorical``: normalise, then return the
    first bin whose cumulative mass reaches ``u * total`` (``cdf >= u``).
    All-zero rows (empty/unvisited entries) return index 0, matching numpy.
    Cumulative sums accumulate in float64.
    """
    K = row.shape[0]
    ssum = 0.0
    for k in range(K):
        ssum += row[k]

    u, state = _lcg_next(state)
    if ssum <= 0.0:                          # empty row -> index 0 (numpy)
        return 0, state

    target = u * ssum
    cdf = 0.0
    for k in range(K):
        cdf += row[k]
        if target <= cdf:
            return k, state
    return K - 1, state


@njit(cache=True)
def _compose_sample(state, row_a, row_b, base, lift):
    """Sample one wicket index by composing batter and bowler rows.

    ``row_a`` is the batter wicket row (length K) and ``row_b`` the bowler
    wicket row (length K); both may carry the score/extras columns for the
    "not out" branch (the caller only passes the wicket sub-rows).

    Two modes, mirroring ``_compose``:

    * ``lift == 0`` (product): composed weight ``prod = ra * rb``.
    * ``lift == 1`` (lift): composed weight ``prod = ra * rb / base``,
      where a non-positive ``base[k]`` divides by 1.0 (mirrors numpy's
      ``where(b > 0, b, 1.0)``).

    Two passes, no scratch buffer: pass 1 accumulates the total mass in
    float64; pass 2 walks the cumulative and returns the first bin where it
    reaches ``u * total``.  If the total mass is <= 0, return index 0.
    """
    K = row_a.shape[0]
    ssum = 0.0
    for k in range(K):
        ra = row_a[k]
        rb = row_b[k]
        if lift == 1:
            bk = base[k]
            if bk > 0.0:
                ssum += ra * rb / bk
            else:
                ssum += ra * rb
        else:
            ssum += ra * rb

    u, state = _lcg_next(state)
    if ssum <= 0.0:
        return 0, state

    target = u * ssum
    cdf = 0.0
    for k in range(K):
        ra = row_a[k]
        rb = row_b[k]
        w = 0.0
        if lift == 1:
            bk = base[k]
            if bk > 0.0:
                w = ra * rb / bk
            else:
                w = ra * rb
        else:
            w = ra * rb
        cdf += w
        if target <= cdf:
            return k, state
    return K - 1, state


# NOTE: deliberately *not* ``inline="always"`` — numba's inliner fails with
# "Calling a closure with *args is unsupported" for inline kernels taking
# more than ~31 arguments, and this kernel is called once per innings (not
# per ball), so inlining into the wrapper would buy nothing anyway.  The
# small per-ball helpers below keep ``inline="always"``.
@njit(cache=True)
def _sim_innings_p(state,
                   wicketBatterP, scoreBatterP,
                   wicketBowlerP, scoreBowlerP, extrasBowlerP,
                   mix_wicket, mix_score, mix_extras, mix_flag,
                   base_wicket, base_score,
                   orders, usage, bf_edges, ob_edges,
                   bat, bowl_team, innings_label, max_overs,
                   target, chase_target, over_cap, budget, overs_before,
                   draw_break, has_break,
                   declare_H, use_declare, decl_pos, own_prior, opp_prior,
                   lead_w, overs_w,
                   cond_state, cond_innings, lift):
    """Simulate one innings of a single match, ball by ball.

    Mirrors ``PlayerGPUMatchSimulator._simulate_innings`` exactly, with one
    simulation's state threaded explicitly:

    * per-over bowler drawn from the bowling side's usage distribution;
      bowler rows gathered once per over, batter rows per ball;
    * wicket outcomes are batter x bowler compositions (product or lift vs
      the population base row); runs and extras sampled from the bowler's
      "not out" rows (extras directly, runs composed);
    * an odd aggregate (runs + extras) swaps striker and non-striker; on a
      wicket the next batter (``min(wkts + 1, 10)``) takes strike with
      ``bf = 0``;
    * termination after each ball: all out, target reached, chase won; at
      over boundaries: the shared over cap and the run-rate break;
    * data-calibrated declaration check at over boundaries when
      ``use_declare == 1`` (a trailing side never declares).

    Table contract: every outcome table is 4-D
    ``(n_rows, n_inn_or_1, n_state_or_1, K)`` and every base table is 2-D;
    gathers use ``tab[p, inn_i, s_i]`` with ``inn_i``/``s_i`` zeroed when the
    corresponding conditioning flag is off.  ``mix_*`` are the per-team
    weighted bowler mixtures (gathered by the bowling team id and substituted
    wholesale for the sampled bowler's rows where ``mix_flag`` is set);
    ``orders``/``usage`` are the batting-side batting order (11,) and the
    bowling-side bowler usage row.

    Sentinels: ``target < 0`` no chase target, ``chase_target < 0`` no
    fourth-innings chase, ``over_cap < 0`` unlimited overs, ``has_break == 0``
    no run-rate break.  Returns ``(score, wkts, balls, state)``.
    """
    score = 0.0
    wkts = 0
    balls = 0

    # Innings-table slot: clamp the raw 1-based label into the table's
    # innings axis (length 1 when conditioning is off, so the slot is 0).
    n_inn_axis = wicketBatterP.shape[1]
    inn = innings_label
    if inn < 0:
        inn = 0
    if inn > n_inn_axis - 1:
        inn = n_inn_axis - 1

    striker = bat
    nonstriker = orders[1]
    bfA = 0
    bfB = 0

    n_lb = declare_H.shape[1]
    n_obd = declare_H.shape[2]

    for over in range(max_overs):
        # ---- over-boundary conditions (checked before the over is bowled) ----
        if over_cap >= 0 and over >= over_cap:
            break
        if has_break:
            remaining = budget - overs_before - over
            if remaining > 0 and (score + draw_break) / remaining > 4.0:
                break

        # ---- one bowler per over, from the bowling side's usage --------
        bowler, state = _sample_row(state, usage)

        # Over-bin selecting the bowler tables' state slice (clamped into
        # the final catch-all bin).
        if cond_state:
            ob = _bin_index(ob_edges, over)
        else:
            ob = 0

        # ---- gather this over's bowler rows (4-D contract) -------------
        # (player tables are indexed by the sampled bowler; only the mix
        # tables are per-team.)
        wr_b = wicketBowlerP[bowler, inn, ob]
        sr_b = scoreBowlerP[bowler, inn, ob]
        er_b = extrasBowlerP[bowler, inn, ob]

        # User-weighted teams: substitute the weighted mixture of the listed
        # bowlers' rows for the sampled bowler's rows (wholesale).  Mix tables
        # are indexed by the bowling TEAM id (not the sampled bowler).
        if mix_flag[bowl_team]:
            wr_b = mix_wicket[bowl_team, inn, ob]
            sr_b = mix_score[bowl_team, inn, ob]
            er_b = mix_extras[bowl_team, inn, ob]

        # Population base rows for the lift composition.
        if cond_state:
            bw = base_wicket[ob]
            bs = base_score[ob]
        else:
            bw = base_wicket[0]
            bs = base_score[0]

        for ball in range(6):
            balls += 1

            # Striker's balls-faced bin *before* this delivery.
            if cond_state:
                fb = _bin_index(bf_edges, bfA)
            else:
                fb = 0

            # ---- batter rows for this ball (4-D contract) --------------
            if cond_state:
                bwr = wicketBatterP[striker, inn, fb]
                bsr = scoreBatterP[striker, inn, fb]
            else:
                bwr = wicketBatterP[striker, inn, 0]
                bsr = scoreBatterP[striker, inn, 0]

            # ---- wicket: composition of batter x bowler rows -----------
            out_idx, state = _compose_sample(state, bwr, wr_b, bw, lift)
            is_out = (out_idx == 1)

            if is_out:
                wkts += 1
                # Dismissed striker replaced by the next batter in the
                # team's batting order (openers occupy order[0:2]).
                new_idx = wkts + 1
                if new_idx > 10:
                    new_idx = 10
                striker = orders[new_idx]
            else:
                # ---- runs + extras for the non-wicket ball -------------
                runs_idx, state = _compose_sample(state, bsr, sr_b, bs, lift)
                extras_idx, state = _sample_row(state, er_b)
                total = np.float32(runs_idx + extras_idx)
                score += total

                # Strike rotation: an odd aggregate swaps the batters.
                if (runs_idx + extras_idx) % 2 == 1:
                    striker, nonstriker = nonstriker, striker
                    if cond_state:
                        bfA, bfB = bfB, bfA

            # ---- state bookkeeping: the striker has faced one more ball -
            if cond_state:
                bfA += 1
                if is_out:
                    bfA = 0

            # ---- termination after this ball ----------------------------
            if wkts >= 10:
                return score, wkts, balls, state
            if target >= 0 and score >= target:
                return score, wkts, balls, state
            if chase_target >= 0 and score > chase_target:
                return score, wkts, balls, state

        # ---- data-calibrated declaration check (over boundary) ----------
        # ``over + 1`` overs have been bowled in this innings; sample
        # Bernoulli(h) for the state (position, lead bin, overs bin).
        if use_declare == 1:
            lead = own_prior + score - opp_prior
            trailing = lead < 0.0
            if trailing:
                lead = 0.0
            lb = int(lead / lead_w)
            if lb >= n_lb:
                lb = n_lb - 1
            rem = budget - overs_before - (over + 1)
            if rem < 0:
                rem = 0
            obd = int(rem / overs_w)
            if obd >= n_obd:
                obd = n_obd - 1
            u, state = _lcg_next(state)
            # Guard: a trailing side (negative lead) never declares.
            if not trailing and u < declare_H[decl_pos, lb, obd]:
                break

        # ---- end of over: rotate the strike (all sims; idle ones too) ---
        striker, nonstriker = nonstriker, striker
        if cond_state:
            bfA, bfB = bfB, bfA

    return score, wkts, balls, state


# ---------------------------------------------------------------------------
# Parallel wrappers: one prange iteration per simulated match
# ---------------------------------------------------------------------------
@njit(parallel=True, cache=True)
def _simulate_all_p(wicketBatterP, scoreBatterP, wicketBowlerP, scoreBowlerP,
                    extrasBowlerP, mix_wicket, mix_score, mix_extras, mix_flag,
                    base_wicket, base_score, bat_order, bowl_usage,
                    bf_edges, ob_edges, declare_H,
                    lead_w, overs_w, cond_state, cond_innings, lift,
                    id_a, id_b, innings_values, max_overs, n_sims, seed,
                    order_ids, use_order):
    """Run ``n_sims`` limited-overs matches (2 innings) between two teams.

    Player-level counterpart of ``gpu_matchsim._simulate_all``: a toss (or
    the fixed ``inningsorder``) picks the batting side of innings 1 and the
    second innings chases ``S1 + 1``. ``order_ids``/``use_order`` implement
    ``inningsorder``: when ``use_order`` is 1 the batting order is fixed to
    ``order_ids[0]`` for every simulation; otherwise a per-simulation toss
    decides it. ``a_bats_first`` records which team batted first in each
    simulation so the caller can label the innings.

    The declaration model never fires in limited-overs matches (the numpy
    engine passes no declaration context for them), so ``use_declare`` is
    forced to 0 in the kernel calls even when the class was built with
    ``declare_model=True``.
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
            # Fixed inningsorder: innings 1 is batted by order_ids[0], innings
            # 2 by the other team (validated upstream to contain both teams).
            bat1 = order_ids[0]
        else:
            u, state = _lcg_next(state)              # toss: does team A bat first?
            bat1 = id_a if u < 0.5 else id_b
        bat2 = id_a + id_b - bat1
        a_bats_first[i] = (bat1 == id_a)

        # Innings 1: set, no target, no over cap beyond the loop.
        orders1 = bat_order[bat1]
        usage1 = bowl_usage[bat2]
        sc1, wk1, bl1, state = _sim_innings_p(
            state, wicketBatterP, scoreBatterP, wicketBowlerP, scoreBowlerP,
            extrasBowlerP, mix_wicket, mix_score, mix_extras, mix_flag,
            base_wicket, base_score, orders1, usage1, bf_edges, ob_edges,
            orders1[0], bat2, innings_values[0], max_overs,
            -1.0, -1.0, -1, max_overs, 0, 0.0, 0,
            declare_H, 0, 0, 0.0, 0.0, lead_w, overs_w,
            cond_state, cond_innings, lift)
        s1[i] = sc1
        w1[i] = wk1
        o1[i] = bl1 / 6.0

        # Innings 2: chase (swap batting/bowling teams).
        orders2 = bat_order[bat2]
        usage2 = bowl_usage[bat1]
        target = sc1 + 1.0
        sc2, wk2, bl2, state = _sim_innings_p(
            state, wicketBatterP, scoreBatterP, wicketBowlerP, scoreBowlerP,
            extrasBowlerP, mix_wicket, mix_score, mix_extras, mix_flag,
            base_wicket, base_score, orders2, usage2, bf_edges, ob_edges,
            orders2[0], bat1, innings_values[1], max_overs,
            target, -1.0, -1, max_overs, 0, 0.0, 0,
            declare_H, 0, 0, 0.0, 0.0, lead_w, overs_w,
            cond_state, cond_innings, lift)
        s2[i] = sc2
        w2[i] = wk2
        o2[i] = bl2 / 6.0

    return s1, w1, o1, s2, w2, o2, a_bats_first


@njit(parallel=True, cache=True)
def _simulate_all_multiday_p(wicketBatterP, scoreBatterP, wicketBowlerP,
                             scoreBowlerP, extrasBowlerP,
                             mix_wicket, mix_score, mix_extras, mix_flag,
                             base_wicket, base_score, bat_order, bowl_usage,
                             bf_edges, ob_edges, declare_H,
                             lead_w, overs_w, cond_state, cond_innings, lift,
                             id_a, id_b, innings_values, budget, n_sims, seed,
                             order_ids, use_order, use_declare):
    """Run ``n_sims`` multi-day matches (4 innings, shared over budget).

    Player-level counterpart of ``gpu_matchsim._simulate_all_multiday``:
    an A-B-A-B innings order (a per-simulation toss, or the fixed
    ``inningsorder`` via ``order_ids``/``use_order``), a shared whole-match
    over budget, the third-innings run-rate break heuristic, the fourth-
    innings chase ``I1 + I3 - I2`` (a negative target means there is nothing
    to chase — the fourth innings is recorded as not bowled), and the
    declaration-model contexts (``use_declare`` = 0 disables it). ``BAT``
    (n_sims x 4) records the batting team id of each innings so the caller
    can label the innings.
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
        state = _init_state(base, i)                 # per-sim deterministic RNG

        # Innings order: fixed (one order_ids entry per innings) or a
        # per-sim toss producing the [t0, t1, t0, t1] pattern.
        if use_order:
            b1 = order_ids[0]
            b2 = order_ids[1]
            b3 = order_ids[2]
            b4 = order_ids[3]
        else:
            u, state = _lcg_next(state)              # does team A bat first?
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
        orders = bat_order[b1]
        usage = bowl_usage[b2]
        sc1, wk1, bl1, state = _sim_innings_p(
            state, wicketBatterP, scoreBatterP, wicketBowlerP, scoreBowlerP,
            extrasBowlerP, mix_wicket, mix_score, mix_extras, mix_flag,
            base_wicket, base_score, orders, usage, bf_edges, ob_edges,
            orders[0], b2, innings_values[0], budget,
            -1.0, -1.0, -1, budget, 0, 0.0, 0,
            declare_H, use_declare, 0, 0.0, 0.0, lead_w, overs_w,
            cond_state, cond_innings, lift)
        S1[i] = sc1
        W1[i] = wk1
        O1[i] = bl1 / 6.0

        # Innings 2 (second-batting side): set, capped by the shared budget.
        c1 = bl1 // 6                                # completed overs
        # Declaration position 2: lead = own - I1 (own_prior = 0, opp_prior = S1).
        orders = bat_order[b2]
        usage = bowl_usage[b1]
        sc2, wk2, bl2, state = _sim_innings_p(
            state, wicketBatterP, scoreBatterP, wicketBowlerP, scoreBowlerP,
            extrasBowlerP, mix_wicket, mix_score, mix_extras, mix_flag,
            base_wicket, base_score, orders, usage, bf_edges, ob_edges,
            orders[0], b1, innings_values[1], budget,
            -1.0, -1.0, budget - c1, budget, c1, 0.0, 0,
            declare_H, use_declare, 1, 0.0, sc1, lead_w, overs_w,
            cond_state, cond_innings, lift)
        S2[i] = sc2
        W2[i] = wk2
        O2[i] = bl2 / 6.0

        # Innings 3 (first-batting side again): run-rate break heuristic.
        c2 = bl2 // 6
        before3 = c1 + c2
        # Declaration position 3: lead = I1 + own - I2.
        orders = bat_order[b3]
        usage = bowl_usage[b4]
        sc3, wk3, bl3, state = _sim_innings_p(
            state, wicketBatterP, scoreBatterP, wicketBowlerP, scoreBowlerP,
            extrasBowlerP, mix_wicket, mix_score, mix_extras, mix_flag,
            base_wicket, base_score, orders, usage, bf_edges, ob_edges,
            orders[0], b4, innings_values[2], budget,
            -1.0, -1.0, budget - before3, budget, before3,
            sc1 - sc2, 1,
            declare_H, use_declare, 2, sc1, sc2, lead_w, overs_w,
            cond_state, cond_innings, lift)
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
            # is not bowled (mirrors the GPU/numpy player engines).
            S4[i] = 0.0
            W4[i] = 0
            O4[i] = 0.0
        else:
            # Declaration position 4: lead = I2 + own - (I1 + I3). (In the
            # training data position 4 never declares: the fourth innings is
            # always a chase, so its hazard rows are all zero.)
            orders = bat_order[b4]
            usage = bowl_usage[b3]
            sc4, wk4, bl4, state = _sim_innings_p(
                state, wicketBatterP, scoreBatterP, wicketBowlerP,
                scoreBowlerP, extrasBowlerP, mix_wicket, mix_score,
                mix_extras, mix_flag, base_wicket, base_score, orders, usage,
                bf_edges, ob_edges, orders[0], b3, innings_values[3], budget,
                -1.0, ct4, budget - before4, budget, before4, 0.0, 0,
                declare_H, use_declare, 3, sc2, sc1 + sc3, lead_w, overs_w,
                cond_state, cond_innings, lift)
            S4[i] = sc4
            W4[i] = wk4
            O4[i] = bl4 / 6.0

    return (S1, W1, O1, S2, W2, O2, S3, W3, O3, S4, W4, O4, BAT)


class NumbaPlayerMatchSimulator:
    """CPU (Numba) port of ``PlayerGPUMatchSimulator``.

    Same tables, options and output schema as ``PlayerGPUMatchSimulator``,
    but the whole match is simulated inside ``prange``-parallelised numba
    kernels — one iteration per simulated match.  Parameters mirror
    ``PlayerGPUMatchSimulator.__init__`` except for ``use_gpu`` (always CPU).

    Correctness target is distributional equivalence: the kernels mirror the
    GPU ball loop exactly, but the RNG streams differ per engine (a
    self-contained splitmix64-seeded LCG threaded explicitly per simulation),
    so the same seed does not reproduce results across engines — only across
    runs of this engine.
    """

    def __init__(self, player_tables, team_ids, id_teams,
                 overs_map=None, composition="lift", declare_model=False):
        if not _HAS_NUMBA:
            raise ImportError(
                "NumbaPlayerMatchSimulator requires Numba. Install it with "
                "`pip install numba`."
            )
        self.team_ids = team_ids
        self.id_teams = list(id_teams)
        self.n_teams = len(self.id_teams)

        # Composition of the batter/bowler marginals at sampling time:
        #   "lift"    -> P ∝ P_batter * P_bowler / P_base  (default)
        #   "product" -> P ∝ P_batter * P_bowler
        self.composition = composition
        self.lift = 1 if composition == "lift" else 0

        # ---- Conditioning flags (inferred from the RAW tables) -------------
        # Mirrors the GPU engine's inference: an explicit dict key wins,
        # otherwise a 3-D table means state conditioning.
        self.cond_state = bool(player_tables.get(
            "condition_state",
            len(np.asarray(player_tables["wicketBatterP"]).shape) == 3))
        self.cond_innings = bool(player_tables.get(
            "condition_innings", False))

        # ---- Outcome tables: normalised to the kernel's 4-D contract -----
        # (n_rows, n_inn_or_1, n_state_or_1, K), float32 C-contiguous, so
        # every gather is ``tab[p, inn_i, s_i]`` with the unused axes zeroed
        # per the flags (no rank branching in the kernel).
        self.wicketBatterP = self._norm4(player_tables["wicketBatterP"])
        self.wicketBowlerP = self._norm4(player_tables["wicketBowlerP"])
        self.scoreBatterP = self._norm4(player_tables["scoreBatterP"])
        self.scoreBowlerP = self._norm4(player_tables["scoreBowlerP"])
        self.extrasBowlerP = self._norm4(player_tables["extrasBowlerP"])

        self.overs_map = overs_map or {"T20": 20, "ODI": 50, "ODM": 50,
                                        "Test": 450, "MDM": 450}

        # ---- Base rows for the lift composition (2-D contract) -----------
        # cond_state -> (n_ob, K) per-over-base rows; otherwise a single
        # pooled row (K,) normalised to (1, K).
        _default_w = np.array([0.5, 0.5])
        _default_s = np.full(self.scoreBatterP.shape[-1],
                             1.0 / self.scoreBatterP.shape[-1])
        self.base_wicketP = self._norm_base(
            player_tables.get("base_wicketP", _default_w))
        self.base_scoreP = self._norm_base(
            player_tables.get("base_scoreP", _default_s))

        # ---- State-bin edges ------------------------------------------------
        if self.cond_state:
            self.bf_edges = np.ascontiguousarray(np.asarray(
                player_tables.get("batter_state_edges") or BATTER_BF_EDGES,
                dtype=np.int64))
            self.ob_edges = np.ascontiguousarray(np.asarray(
                player_tables.get("bowler_state_edges") or BOWLER_OVER_EDGES,
                dtype=np.int64))
        else:
            # The kernel never reads them with cond_state off; dummies keep
            # one stable argument type.
            self.bf_edges = np.zeros(1, dtype=np.int64)
            self.ob_edges = np.zeros(1, dtype=np.int64)

        # ---- Dense per-team structures indexed by team id ----------------
        # bat_order: (n_teams, 11) int64 — batting order, batters ranked by
        # balls faced in the data; padded by repetition for thin teams.
        # bowl_usage: (n_teams, n_bowlers) float64 — bowler usage probs.
        n_w = self.wicketBowlerP.shape[0]
        bat_order = np.zeros((self.n_teams, 11), dtype=np.int64)
        bowl_usage = np.zeros((self.n_teams, n_w), dtype=np.float64)
        for ti, team in enumerate(self.id_teams):
            order = np.asarray(self._to_host(
                player_tables["team_batters"][team]), dtype=np.int64)
            if order.size < 11:
                order = np.concatenate([order, np.full(11 - order.size,
                                                       order[-1] if order.size else 0)])
            bat_order[ti] = order[:11]
            bowl_usage[ti] = np.asarray(self._to_host(
                player_tables["team_bowlers"][team]), dtype=np.float64)
        self.bat_order = np.ascontiguousarray(bat_order)
        self.bowl_usage = np.ascontiguousarray(bowl_usage)

        # ---- Optional user-defined bowler weighting (per-team mixtures) ---
        # Mix tables are indexed by the bowling TEAM id and normalised to the
        # same 4-D contract (axis 0 = team).  A team is "mixed" where its
        # mixture rows sum to > 0; without mix tables the kernel gets dummy
        # zeros and an all-False flag, so the mix branch never fires.
        mix_w = player_tables.get("bowler_mix_wicket")
        if mix_w is not None:
            self.mix_wicketP = self._norm4(mix_w)
            self.mix_scoreP = self._norm4(player_tables["bowler_mix_score"])
            self.mix_extrasP = self._norm4(player_tables["bowler_mix_extras"])
            _mw = np.asarray(self._to_host(mix_w), dtype=float)
            flag = _mw.reshape(_mw.shape[0], -1).sum(axis=1) > 0
            self.mix_flag = np.ascontiguousarray(flag, dtype=np.bool_)
        else:
            _dummy_mix = np.zeros((1, 1, 1, 2), dtype=np.float32)
            self.mix_wicketP = self.mix_scoreP = self.mix_extrasP = _dummy_mix
            self.mix_flag = np.zeros(self.n_teams, dtype=np.bool_)

        # ---- Data-calibrated declaration model (multi-day formats) --------
        # None = model disabled; multi-day matches then behave as before (no
        # declarations).  The kernel reads ``declare_H.shape[1:3]``
        # unconditionally, so a dummy 3-D array stands in when the model is
        # off (``use_declare == 0`` means it is never indexed).
        self.declare_H = None
        self._lead_w = LEAD_BIN_WIDTH
        self._overs_w = OVERS_BIN_WIDTH
        if declare_model:
            h = load_hazard()
            if h is not None:
                self.declare_H = np.ascontiguousarray(
                    self._to_host(h), dtype=np.float32)
        self._dummy_H = np.zeros(_DECL_TABLE_SHAPE, dtype=np.float32)

    # ------------------------------------------------------------------
    # Host-side helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _to_host(t):
        """Return ``t`` as a host NumPy array (CuPy arrays are pulled back)."""
        return t.get() if hasattr(t, "get") else np.asarray(t)

    def _norm4(self, t):
        """Normalise an outcome/mix table to the kernel's 4-D contract
        ``(n_rows, n_inn_or_1, n_state_or_1, K)`` (float32, C-contiguous).

        Disambiguates the raw builder ranks by the conditioning flags:
        4-D is used as-is; a 3-D table with ``cond_state`` carries the state
        axis (a dummy innings axis is inserted at position 1); a 3-D table
        with ``cond_innings`` carries the innings axis (a dummy state axis
        is inserted at position 2); a 3-D table with neither carries the
        builder's dummy state axis (dropped); a 2-D table gets both dummy
        axes appended.  The kernel then always gathers ``tab[p, inn_i, s_i]``
        with the unused axes clamped to 0.
        """
        tab = np.ascontiguousarray(self._to_host(t), dtype=np.float32)
        if tab.ndim == 4:
            return tab
        if tab.ndim == 3:
            if self.cond_state:
                return np.ascontiguousarray(
                    tab.reshape(tab.shape[0], 1, tab.shape[1], tab.shape[2]),
                    dtype=np.float32)
            if self.cond_innings:
                return np.ascontiguousarray(
                    tab.reshape(tab.shape[0], tab.shape[1], 1, tab.shape[2]),
                    dtype=np.float32)
            # Neither flag: the middle axis is the builder's dummy state axis.
            return np.ascontiguousarray(
                tab.reshape(tab.shape[0], 1, 1, tab.shape[2]),
                dtype=np.float32)
        if tab.ndim == 2:
            return np.ascontiguousarray(
                tab.reshape(tab.shape[0], 1, 1, tab.shape[1]),
                dtype=np.float32)
        raise ValueError(
            f"player/mix table must be 2-D, 3-D or 4-D; got shape {tab.shape}")

    def _norm_base(self, t):
        """Normalise a base table to the kernel's 2-D contract ``(n_base, K)``
        (float32, C-contiguous): per-state rows with ``cond_state``, otherwise
        a single pooled row promoted to ``(1, K)`` (gathered at index 0)."""
        tab = np.ascontiguousarray(self._to_host(t), dtype=np.float32)
        if tab.ndim == 1:
            return tab.reshape(1, -1)
        if tab.ndim == 2:
            return tab
        raise ValueError(
            f"base table must be 1-D or 2-D; got shape {tab.shape}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def simulate(self, n_sims, matchtype="T20", team_a=None, team_b=None,
                 seed=None, inningsorder=None):
        """Run ``n_sims`` matches between ``team_a`` and ``team_b``.

        Same signature, options and output schema as
        ``PlayerGPUMatchSimulator.simulate``:

        * Limited-overs (``T20``/``ODI``/``ODM``): Innings 1/2
          Team/Wickets/Score/Overs + Winner (9 columns).
        * Multi-day (``Test``/``MDM``): Innings 1-4 + Winner (17 columns).

        ``seed`` is optional; when omitted a fresh non-deterministic seed is
        drawn (mirrors the GPU engine, which only seeds when given one).
        """
        if seed is None:
            # Non-deterministic default so repeated calls give different
            # results (mirrors the GPU engine).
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
            order = PlayerGPUMatchSimulator._resolve_innings_order(
                inningsorder, 2, team_a, team_b)
            order_ids = np.array(
                [id_a if t == str(team_a) else id_b for t in order],
                dtype=np.int64)
            use_order = 1
        else:
            order_ids = np.zeros(2, dtype=np.int64)
            use_order = 0

        # The kernel reads declare_H.shape[1:3] unconditionally; the dummy
        # stands in when the model is off (limited overs never declares).
        H = self.declare_H if self.declare_H is not None else self._dummy_H
        innings_values = np.array([1, 2], dtype=np.int64)

        s1, w1, o1, s2, w2, o2, a_bf = _simulate_all_p(
            self.wicketBatterP, self.scoreBatterP, self.wicketBowlerP,
            self.scoreBowlerP, self.extrasBowlerP,
            self.mix_wicketP, self.mix_scoreP, self.mix_extrasP,
            self.mix_flag,
            self.base_wicketP, self.base_scoreP,
            self.bat_order, self.bowl_usage,
            self.bf_edges, self.ob_edges, H,
            self._lead_w, self._overs_w,
            self.cond_state, self.cond_innings, self.lift,
            id_a, id_b, innings_values, max_overs, n_sims, seed,
            order_ids, use_order)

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

    def _simulate_multiday(self, n_sims, team_a, team_b, matchtype,
                           seed=None, inningsorder=None):
        """Simulate a 4-innings multi-day match (Test/MDM), threaded over
        sims with the numba kernel.

        Player-level counterpart of ``PlayerGPUMatchSimulator._simulate_multiday``:
        A-B-A-B innings order from the toss (or a fixed ``inningsorder``), a
        shared whole-match over budget (``overs_map[matchtype]``, default
        450), the third-innings run-rate break heuristic
        ``(I3 + I1 - I2) / (450 - matchover) > 4``, the fourth-innings chase
        target ``I1 + I3 - I2`` (a negative target means there is nothing to
        chase — the fourth innings is recorded as not bowled and the chasing
        side wins), and "Draw"/"Tie" outcomes.
        """
        budget = int(self.overs_map.get(matchtype, 450))
        id_a = int(self.team_ids[team_a])
        id_b = int(self.team_ids[team_b])

        # Fixed inningsorder (4 positions; a 2-entry order is expanded to
        # [t0, t1, t0, t1] by the shared resolver) or the per-sim toss.
        if inningsorder is not None:
            order = PlayerGPUMatchSimulator._resolve_innings_order(
                inningsorder, 4, team_a, team_b)
            order_ids = np.array(
                [id_a if t == str(team_a) else id_b for t in order],
                dtype=np.int64)
            use_order = 1
        else:
            order_ids = np.zeros(4, dtype=np.int64)
            use_order = 0

        # The kernel reads declare_H.shape[1:3] unconditionally; the dummy
        # stands in when the model is off (use_declare = 0 never indexes it).
        H = self.declare_H if self.declare_H is not None else self._dummy_H
        use_declare = 1 if self.declare_H is not None else 0
        innings_values = np.array([1, 2, 3, 4], dtype=np.int64)

        (S1, W1, O1, S2, W2, O2, S3, W3, O3, S4, W4, O4, BAT) = \
            _simulate_all_multiday_p(
                self.wicketBatterP, self.scoreBatterP, self.wicketBowlerP,
                self.scoreBowlerP, self.extrasBowlerP,
                self.mix_wicketP, self.mix_scoreP, self.mix_extrasP,
                self.mix_flag,
                self.base_wicketP, self.base_scoreP,
                self.bat_order, self.bowl_usage,
                self.bf_edges, self.ob_edges, H,
                self._lead_w, self._overs_w,
                self.cond_state, self.cond_innings, self.lift,
                id_a, id_b, innings_values, budget, n_sims, seed,
                order_ids, use_order, use_declare)

        # Label each innings position with the batting team's name (the
        # wrapper records the batting team id per innings, so a fixed
        # non-alternating inningsorder is handled too).
        def _names(col):
            return np.where(BAT[:, col] == id_a, team_a, team_b)

        team1_name = _names(0)
        team2_name = _names(1)
        team3_name = _names(2)
        team4_name = _names(3)

        S1 = S1.astype(np.int64)
        S2 = S2.astype(np.int64)
        S3 = S3.astype(np.int64)
        S4 = S4.astype(np.int64)
        W1 = W1.astype(np.int64)
        W2 = W2.astype(np.int64)
        W3 = W3.astype(np.int64)
        W4 = W4.astype(np.int64)
        # (The wrapper already zeroed S4/W4/O4 for simulations with a
        # negative chase target — the fourth innings not bowled.)

        # ---- Winner determination (mirrors the numpy player engine) ------
        first_total = S1 + S3
        second_total = S2 + S4
        winner = np.where(
            second_total > first_total, team2_name,
            np.where(
                (first_total > second_total) & (W4 < 10), "Draw",
                np.where(first_total > second_total, team1_name, "Tie")))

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
