"""
Numba-accelerated CPU Monte Carlo cricket match simulator.

This is the fast CPU counterpart of ``gpu_matchsim.GPUMatchSimulator`` and uses
the *same* conditional probability tables (``wicketP`` / ``scoreP`` / ``extrasP``)
produced by ``prob_tables.ProbTableBuilder``. It is used as the fallback when a
GPU backend (CuPy/ROCm) is unavailable or fails to compile kernels.

Where the GPU version batches all simulations and loops over overs/balls with
vectorised tensor ops, this version parallelises across simulations instead:
a single ``@njit(parallel=True)`` function runs every match in its own thread
via ``prange``, each executing a tight scalar ball-by-ball loop.

Random numbers come from a small self-contained 64-bit LCG (Knuth MMIX constants)
whose state is threaded explicitly through the kernels as an unsigned integer.
Each simulation owns its own state, seeded from a base seed mixed with the sim
index via a splitmix64 finalizer, so results are deterministic and independent of
thread scheduling. Using plain integer arithmetic avoids relying on Numba's
``np.random.RandomState`` (whose module-attribute form is not resolved by some
Numba/NumPy combinations).

The public API mirrors ``GPUMatchSimulator``::

    sim = NumbaMatchSimulator(wicketP, scoreP, extrasP,
                              team_ids=builder.team_ids, id_teams=builder.id_teams,
                              innings_values=builder.innings_values)
    results = sim.simulate(n_sims=100_000, matchtype="T20",
                           team_a="Australia", team_b="India")
"""

import os
import sys

import numpy as np
import pandas as pd

# Make sibling modules (prob_tables, gpu_matchsim, run_gpu_sim) importable
# when this file is imported directly from a Jupyter notebook or script,
# regardless of the current working directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    from numba import njit, prange
except ImportError as _e:  # pragma: no cover - environment guard
    raise ImportError(
        "numba_matchsim requires Numba. Install it with `pip install numba`."
    ) from _e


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

    for over in range(max_overs):
        if wkts >= 10:
            break
        if target >= 0 and score >= target:      # chase already won -> stop innings
            break

        # Gather this over's rows once (they are constant within the over).
        wr = wicketP[over, innings, bat, bowl]
        ws = wr[0] + wr[1]
        if ws <= 0:                                   # empty -> innings fallback
            wr = wicketP_fb[innings, bat, bowl]

        sr = scoreP[over, innings, bat, bowl]
        ss = 0.0
        for k in range(sr.shape[0]):
            ss += sr[k]
        if ss <= 0:
            sr = scoreP_fb[innings, bat, bowl]

        er = extrasP[over, innings, bowl]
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
                  id_a, id_b, innings1, innings2, max_overs, n_sims, seed):
    """Run ``n_sims`` matches between teams ``id_a`` and ``id_b`` in parallel."""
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

        u, state = _lcg_next(state)                  # toss: does team A bat first?
        abf = (u < 0.5)
        a_bats_first[i] = abf

        bat1 = id_a if abf else id_b
        bowl1 = id_b if abf else id_a

        sc1, wk1, bl1, state = _sim_innings(
            wicketP, scoreP, extrasP, wicketP_fb, scoreP_fb, extrasP_fb,
            bat1, bowl1, innings1, max_overs, -1.0, state)
        s1[i] = sc1
        w1[i] = wk1
        o1[i] = bl1 / 6.0

        # Innings 2: chase (swap batting/bowling teams).
        target = sc1 + 1.0
        bat2 = id_b if abf else id_a
        bowl2 = id_a if abf else id_b
        sc2, wk2, bl2, state = _sim_innings(
            wicketP, scoreP, extrasP, wicketP_fb, scoreP_fb, extrasP_fb,
            bat2, bowl2, innings2, max_overs, target, state)
        s2[i] = sc2
        w2[i] = wk2
        o2[i] = bl2 / 6.0

    return s1, w1, o1, s2, w2, o2, a_bats_first


# ---------------------------------------------------------------------------
# Public API (mirrors GPUMatchSimulator)
# ---------------------------------------------------------------------------
class NumbaMatchSimulator:
    """CPU Monte Carlo simulator using the same tables as the GPU engine.

    Parameters mirror ``GPUMatchSimulator`` except for ``use_gpu`` (always CPU).
    """

    def __init__(self, wicketP, scoreP, extrasP, team_ids, id_teams,
                 overs_map=None, innings_values=(1, 2)):
        # Ensure C-contiguous float arrays so Numba sees a single concrete type.
        # Tables may come from a NumPy or CuPy builder; CuPy arrays are pulled
        # back to the host so the same tables can drive either engine.
        self.wicketP = self._to_numpy(wicketP)
        self.scoreP = self._to_numpy(scoreP)
        self.extrasP = self._to_numpy(extrasP)

        self.team_ids = team_ids
        self.id_teams = id_teams
        self.overs_map = overs_map or {"T20": 20, "ODI": 50, "ODM": 50, "Test": 90}
        self.innings_values = list(innings_values)

        # Innings-level fallback tables (summed across the over axis), matching
        # the GPU engine's ``_build_fallbacks``.
        self.wicketP_fb = self._normalise(self.wicketP.sum(axis=0))   # (n_innings, n_teams, n_teams, K)
        self.scoreP_fb = self._normalise(self.scoreP.sum(axis=0))     # (n_innings, n_teams, n_teams, K)
        self.extrasP_fb = self._normalise(self.extrasP.sum(axis=0))   # (n_innings, n_teams, K)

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

    def simulate(self, n_sims, matchtype="T20", team_a=None, team_b=None, seed=None):
        """Run ``n_sims`` matches between ``team_a`` and ``team_b``.

        Returns a pandas DataFrame with the same schema as
        ``GPUMatchSimulator.simulate``.
        """
        max_overs = self.overs_map.get(matchtype, 50)
        id_a = int(self.team_ids[team_a])
        id_b = int(self.team_ids[team_b])
        if seed is None:
            # Non-deterministic default so repeated calls give different results
            # (mirrors the GPU engine, which only seeds when a seed is passed).
            seed = int(np.random.default_rng().integers(0, 2**63))

        s1, w1, o1, s2, w2, o2, a_bf = _simulate_all(
            self.wicketP, self.scoreP, self.extrasP,
            self.wicketP_fb, self.scoreP_fb, self.extrasP_fb,
            id_a, id_b,
            int(self.innings_values[0]), int(self.innings_values[1]),
            max_overs, n_sims, seed,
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
