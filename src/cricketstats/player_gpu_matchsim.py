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


def _get_backend(use_gpu=True):
    """Return CuPy if available (and requested), else NumPy."""
    if use_gpu:
        try:
            import cupy as cp  # noqa: F401
            return cp
        except ImportError:
            pass
    return np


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
        Use CuPy when available; otherwise fall back to NumPy.
    """

    def __init__(self, player_tables, team_ids, id_teams,
                 overs_map=None, use_gpu=True, composition="lift"):
        self.cp = _get_backend(use_gpu)
        self.team_ids = team_ids
        self.id_teams = list(id_teams)
        self.n_teams = len(self.id_teams)

        # Move the marginal tables onto the active backend.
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
        self.cond_state = len(getattr(self.wicketBatterP, "shape", ())) == 3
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
            self.mix_flag = self._to_device(
                np.asarray(flag, dtype=bool) if self.cp is np
                else self.cp.asarray(np.asarray(flag, dtype=bool)))
        else:
            self.mix_wicketP = self.mix_scoreP = self.mix_extrasP = None

    # ------------------------------------------------------------------
    # Device handling
    # ------------------------------------------------------------------
    def _to_device(self, t):
        """Return ``t`` as an array on the active backend (CuPy or NumPy)."""
        if self.cp is np:
            if hasattr(t, "get"):
                t = t.get()
            return np.asarray(t)
        return self.cp.asarray(t)

    def _to_numpy(self, t):
        """Return a NumPy array from a CuPy or NumPy tensor."""
        if hasattr(t, "get"):
            return t.get()
        return np.asarray(t)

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
            prod = prod / cp.where(b > 0, b, b.dtype.type(1.0) if cp is np
                                   else cp.asarray(b.dtype.type(1.0)))
        return self.sample_categorical(prod, cp)

    def _combine_sample(self, table_a, idx_a, table_b, idx_b, base=None):
        """Gather two tables at per-sim indices and compose (see ``_compose``)."""
        return self._compose(table_a[idx_a], table_b[idx_b], base=base)

    # ------------------------------------------------------------------
    # Innings simulation (vectorised over all sims)
    # ------------------------------------------------------------------
    def _simulate_innings(self, n_sims, bat_team_ids, bowl_team_ids, max_overs,
                          target, chase_target=None, draw_break=None,
                          budget=450, overs_before=None, over_cap=None):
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

        # Per-sim user-weighted bowler mixtures (constant through the innings;
        # only teams with a ``bowler_weights`` spec have a positive mix flag).
        if self.mix_flag is not None:
            mixed = self.mix_flag[bowl_team_ids]                # (N,) bool
            mix_w_rows = self.mix_wicketP[bowl_team_ids]         # (N, 2)
            mix_s_rows = self.mix_scoreP[bowl_team_ids]           # (N, K)
            mix_e_rows = self.mix_extrasP[bowl_team_ids]          # (N, K)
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

            # Over-boundary break conditions (multi-day formats).
            if draw_break is not None:
                remaining = budget - overs_before - over
                if bool(cp.any(active & remaining > 0)):
                    rr = (score + draw_break) / cp.where(remaining > 0, remaining, 1)
                    active &= ~(active & (rr > 4.0))
            if chase_target is not None:
                active &= ~(active & (score > chase_target))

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
                rows_wB = self.wicketBowlerP[:, ob]
                rows_sB = self.scoreBowlerP[:, ob]
                rows_eB = self.extrasBowlerP[:, ob]
                base_w = self.base_wicketP[ob]
                base_s = self.base_scoreP[ob]
                if mixed is not None:
                    mix_w_rows = self.mix_wicketP[bowl_team_ids, ob]
                    mix_s_rows = self.mix_scoreP[bowl_team_ids, ob]
                    mix_e_rows = self.mix_extrasP[bowl_team_ids, ob]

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
                else:
                    rows_wq = self.wicketBowlerP[bowler]
                if mixed is not None:
                    # User-weighted teams use the weighted mixture of the
                    # listed bowlers' rows instead of the sampled bowler's.
                    rows_wq = cp.where(mixed[:, None], mix_w_rows, rows_wq)
                if fb is None:
                    out_sample = self._compose(self.wicketBatterP[striker],
                                               rows_wq,
                                               base=self.base_wicketP)
                else:
                    out_sample = self._compose(self.wicketBatterP[striker, fb],
                                               rows_wq, base=base_w)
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
                    else:
                        rows_sq = self.scoreBowlerP[bowler[not_out]]
                        rows_e = self.extrasBowlerP[bowler[not_out]]
                    if mixed is not None:
                        m = mixed[not_out]
                        rows_sq = cp.where(m[:, None], mix_s_rows[not_out],
                                           rows_sq)
                        rows_e = cp.where(m[:, None], mix_e_rows[not_out],
                                          rows_e)
                    if fb is None:
                        runs_sample = self._compose(
                            self.scoreBatterP[striker[not_out]],
                            rows_sq, base=self.base_scoreP)
                    else:
                        runs_sample = self._compose(
                            self.scoreBatterP[striker[not_out], fb[not_out]],
                            rows_sq, base=base_s)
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

                # ---- Termination: all out, or target reached on a chase ----
                if target is not None:
                    active &= (wkts < 10) & (score < target)
                else:
                    active &= (wkts < 10)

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
            n_sims, bat_idx, bowl_idx, max_overs=max_overs, target=None)

        # Innings 2: chase.
        target = score1 + 1.0
        score2, wkts2, overs2 = self._simulate_innings(
            n_sims, bat_idx2, bowl_idx2, max_overs=max_overs, target=target)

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
        target ``I1 + I3 - I2``, and "Draw"/"Tie" outcomes.
        """
        cp = self.cp
        budget = int(self.overs_map.get(matchtype, 450))

        positions = self._innings_order_arrays(n_sims, 4, team_a, team_b,
                                               inningsorder)
        (bat1, bowl1, team1_name) = positions[0]
        (bat2, bowl2, team2_name) = positions[1]
        (bat3, bowl3, team3_name) = positions[2]
        (bat4, bowl4, team4_name) = positions[3]

        # Innings 1: set, no target.
        score1, wkts1, overs1 = self._simulate_innings(
            n_sims, bat1, bowl1, max_overs=budget, target=None)

        # Innings 2: set, no target; shared budget.
        score2, wkts2, overs2 = self._simulate_innings(
            n_sims, bat2, bowl2, max_overs=budget, target=None,
            over_cap=self._to_device(
                cp.asarray(budget - self._to_numpy(overs1).astype(np.int64))))

        # Overs bowled so far for the run-rate denominator.
        overs_before_3 = (self._to_numpy(overs1).astype(np.int64) +
                          self._to_numpy(overs2).astype(np.int64))

        # Innings 3: run-rate break heuristic towards a draw.
        draw_break = (self._to_numpy(score1).astype(np.float64)
                      - self._to_numpy(score2).astype(np.float64))
        score3, wkts3, overs3 = self._simulate_innings(
            n_sims, bat3, bowl3, max_overs=budget, target=None,
            draw_break=self._to_device(cp.asarray(draw_break)),
            budget=budget,
            overs_before=self._to_device(cp.asarray(overs_before_3)),
            over_cap=self._to_device(cp.asarray(budget - overs_before_3)))

        # Innings 4: chase target I1 + I3 - I2; ends when score > target.
        s1_np = self._to_numpy(score1).astype(np.float64)
        s2_np = self._to_numpy(score2).astype(np.float64)
        s3_np = self._to_numpy(score3).astype(np.float64)
        chase_target = s1_np + s3_np - s2_np
        overs_before_4 = (self._to_numpy(overs1).astype(np.int64) +
                          self._to_numpy(overs2).astype(np.int64) +
                          self._to_numpy(overs3).astype(np.int64))
        score4, wkts4, overs4 = self._simulate_innings(
            n_sims, bat4, bowl4, max_overs=budget, target=None,
            chase_target=self._to_device(cp.asarray(chase_target)),
            budget=budget,
            over_cap=self._to_device(cp.asarray(budget - overs_before_4)))

        # ---- Winner determination (mirrors the team simulator / tm.testmatch) ----
        S1 = self._to_numpy(score1).astype(np.int64)
        S2 = self._to_numpy(score2).astype(np.int64)
        S3 = self._to_numpy(score3).astype(np.int64)
        S4 = self._to_numpy(score4).astype(np.int64)
        W4 = self._to_numpy(wkts4).astype(np.int64)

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