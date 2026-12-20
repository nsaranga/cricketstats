"""
GPU Monte Carlo cricket match simulator.

Runs thousands of independent matches in parallel on a GPU (CuPy) or CPU
(NumPy fallback). It consumes the conditional probability tables produced by
``prob_tables.ProbTableBuilder`` and samples them in bulk per step instead of
doing one pandas lookup per ball (the bottleneck in ``mpmatchsim.py``).

Design notes: see ``GPU_SIM_PLAN.md``.

Key ideas
---------
* All N simulations are kept alive simultaneously as the leading axis of tensors.
* Per-step probability rows are gathered for every simulation at once via advanced
  indexing, then sampled with a vectorised inverse-CDF categorical sampler.
* An ``active`` boolean mask freezes finished matches so variable-length innings
  terminate without branching in the hot loop.

Usage::

    from prob_tables import ProbTableBuilder
    from gpu_matchsim import GPUMatchSimulator

    builder = ProbTableBuilder()
    builder.extract(ballresult_df)
    wicketP, scoreP, extrasP = builder.build_tables()

    sim = GPUMatchSimulator(wicketP, scoreP, extrasP,
                            team_ids=builder.team_ids, id_teams=builder.id_teams)
    results = sim.simulate(n_sims=100_000, matchtype="T20",
                           team_a="Australia", team_b="India")
"""

import os
import sys

import numpy as np
import pandas as pd

# Make sibling modules (prob_tables, numba_matchsim, run_gpu_sim) importable
# when this file is imported directly from a Jupyter notebook or script,
# regardless of the current working directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _get_backend(use_gpu=True):
    """Return CuPy if available (and requested), else NumPy."""
    if use_gpu:
        try:
            import cupy as cp  # noqa: F401
            return cp
        except ImportError:
            pass
    return np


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
        ``matchtype -> max overs`` (default T20=20, ODI/ODM=50, Test=90).
    use_gpu : bool
        Use CuPy when available; otherwise fall back to NumPy.

    Notes
    -----
    The probability tables may be NumPy or CuPy arrays: they are moved to the
    active backend (``use_gpu``) on construction, so the same tables can drive
    either this engine or ``numba_matchsim.NumbaMatchSimulator``.
    """

    def __init__(self, wicketP, scoreP, extrasP, team_ids, id_teams,
                 overs_map=None, use_gpu=True, innings_values=(1, 2)):
        self.cp = _get_backend(use_gpu)
        # Move tables onto the active backend so the engine works whether the
        # tables were built with NumPy or CuPy (notebook users mix and match).
        self.wicketP = self._to_device(wicketP)
        self.scoreP = self._to_device(scoreP)
        self.extrasP = self._to_device(extrasP)
        self.team_ids = team_ids
        self.id_teams = id_teams
        self.n_teams = len(id_teams)
        # Table rows are indexed by the raw innings values present in the data.
        # The cricsheet format is 1-based ([1, 2], ...), so the default here
        # matches that convention; pass builder.innings_values explicitly when
        # the data may use different innings labels.
        self.innings_values = list(innings_values)

        self.overs_map = overs_map or {"T20": 20, "ODI": 50, "ODM": 50, "Test": 90}

        # Precompute fallback tables for sparse/empty matchup rows.
        self._build_fallbacks()

    # ------------------------------------------------------------------
    # Device handling
    # ------------------------------------------------------------------
    def _to_device(self, t):
        """Return ``t`` as an array on the active backend (CuPy or NumPy).

        Accepts NumPy or CuPy arrays transparently: a CuPy array handed to a
        NumPy-only build is pulled back with ``.get()``, and NumPy tables are
        uploaded with ``cp.asarray`` when the CuPy backend is active.
        """
        if self.cp is np:
            if hasattr(t, "get"):          # CuPy array, NumPy backend
                t = t.get()
            return np.asarray(t)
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
    def _simulate_innings(self, n_sims, bat_idx, bowl_idx, innings, max_overs, target):
        """Simulate one innings for every active match in parallel.

        Returns ``(score, wkts, overs)`` arrays of shape (N,).
        """
        cp = self.cp
        score = cp.zeros(n_sims, dtype=cp.float32)
        wkts = cp.zeros(n_sims, dtype=cp.int32)
        balls = cp.zeros(n_sims, dtype=cp.int32)   # legal deliveries bowled
        active = cp.ones(n_sims, dtype=bool)

        for over in range(max_overs):
            if not bool(cp.any(active)):
                break

            wicketP_row = self._gather_with_fallback(
                self.wicketP, self.wicketP_fb, over, innings, bat_idx, bowl_idx)
            scoreP_row = self._gather_with_fallback(
                self.scoreP, self.scoreP_fb, over, innings, bat_idx, bowl_idx)
            extrasP_row = self._gather_with_fallback(
                self.extrasP, self.extrasP_fb, over, innings, bat_idx, bowl_idx)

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

                # Termination: all out, or target reached on a chase.
                if target is not None:
                    active &= (wkts < 10) & (score < target)
                else:
                    active &= (wkts < 10)

        overs = balls / 6.0
        return score, wkts, overs

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def simulate(self, n_sims, matchtype="T20", team_a=None, team_b=None, seed=None):
        """Run ``n_sims`` matches between ``team_a`` and ``team_b``.

        Returns a pandas DataFrame matching the existing ``simresults`` schema:
        Innings 1/2 Team/Wickets/Score/Overs plus Winner.
        """
        cp = self.cp
        if seed is not None:
            cp.random.seed(seed)

        max_overs = self.overs_map.get(matchtype, 50)

        id_a = self.team_ids[team_a]
        id_b = self.team_ids[team_b]

        # Toss: which team bats first (per simulation).
        a_bats_first = cp.random.rand(n_sims) < 0.5          # (N,) bool

        bat_idx = cp.where(a_bats_first, id_a, id_b).astype(cp.int32)
        bowl_idx = cp.where(a_bats_first, id_b, id_a).astype(cp.int32)

        # Innings 1: set.
        score1, wkts1, overs1 = self._simulate_innings(
            n_sims, bat_idx, bowl_idx,
            innings=self.innings_values[0], max_overs=max_overs, target=None)

        # Innings 2: chase (swap batting/bowling teams).
        target = score1 + 1.0
        bat_idx2 = cp.where(a_bats_first, id_b, id_a).astype(cp.int32)
        bowl_idx2 = cp.where(a_bats_first, id_a, id_b).astype(cp.int32)
        score2, wkts2, overs2 = self._simulate_innings(
            n_sims, bat_idx2, bowl_idx2,
            innings=self.innings_values[1], max_overs=max_overs, target=target)

        # Build results on CPU.
        a_bf_np = self._to_numpy(a_bats_first).astype(bool)
        team1_name = np.where(a_bf_np, team_a, team_b)
        team2_name = np.where(a_bf_np, team_b, team_a)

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

    def _to_numpy(self, t):
        """Return a NumPy array from a CuPy or NumPy tensor."""
        if hasattr(t, "get"):
            return t.get()
        return np.asarray(t)
