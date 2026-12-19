"""
GPU conditional probability table builder for cricket match simulation.

This module implements Step 2 of the GPU simulator plan: precompute all
conditional distributions (wickets, runs, extras) from historical ball-level
data once, so that per-ball sampling during simulation is a cheap tensor
gather instead of repeated pandas `.loc` + `value_counts` calls.

Tables produced (all on GPU via CuPy):
    wicketP[over][bat_team][bowl_team] -> [Out, NotOut] probabilities
    scoreP [over][bat_team][bowl_team] -> [0..6 runs] probabilities
    extrasP[over][bowl_team]          -> [0..5 extras] probabilities

Usage:
    from prob_tables import ProbTableBuilder
    builder = ProbTableBuilder()
    builder.extract(ballresult_df)
    builder.build_tables()
    wicketP, scoreP, extrasP = builder.to_cpu()   # or keep on GPU
"""

import numpy as np
import pandas as pd


class ProbTableBuilder:
    """Builds conditional probability tables from a ball-level DataFrame.

    The builder is device-agnostic at construction time; it uses CuPy when
    available and falls back to NumPy otherwise so the same code path works
    on CPU-only machines for testing.
    """

    def __init__(self, use_gpu=True):
        self.use_gpu = use_gpu
        self.cp = None
        if use_gpu:
            try:
                import cupy as cp  # noqa: F401
                self.cp = cp
            except ImportError:
                print(
                    "[prob_tables] CuPy not available; falling back to NumPy. "
                    "Install with `pip install cupy-cuda12x` (or matching CUDA)."
                )

        # Encoded arrays (populated by extract())
        self.ball = None
        self.innings = None
        self.bat_id = None
        self.bowl_id = None
        self.out_enc = None
        self.score = None
        self.extras = None

        # Team name -> integer id mapping
        self.team_ids = {}
        self.id_teams = []

        # Built tables (populated by build_tables())
        self.wicketP = None
        self.scoreP = None
        self.extrasP = None

    # ------------------------------------------------------------------
    # Data extraction & encoding
    # ------------------------------------------------------------------
    def extract(self, ballresult: pd.DataFrame):
        """Extract required columns and encode categoricals to integers.

        Parameters
        ----------
        ballresult : pandas.DataFrame
            The `simteamstats.ballresult` DataFrame produced by
            `cricketstats.search().stats(...)`. Must contain the columns:
                Batting Team, Bowling Team, Innings, Ball,
                Batter Score, Extras, Out/NotOut
        """
        required = [
            "Batting Team", "Bowling Team", "Innings", "Ball",
            "Batter Score", "Extras", "Out/NotOut",
        ]
        missing = [c for c in required if c not in ballresult.columns]
        if missing:
            raise ValueError(f"ballresult is missing columns: {missing}")

        # Team name -> id mapping (stable ordering by first appearance)
        teams = list(dict.fromkeys(
            list(ballresult["Batting Team"].unique()) +
            list(ballresult["Bowling Team"].unique())
        ))
        self.team_ids = {t: i for i, t in enumerate(teams)}
        self.id_teams = teams

        # Encode categoricals to integer arrays
        self.bat_id  = ballresult["Batting Team"].map(self.team_ids).to_numpy().astype(np.int32)
        self.bowl_id = ballresult["Bowling Team"].map(self.team_ids).to_numpy().astype(np.int32)

        # Numeric columns (cast to compact dtypes for GPU transfer efficiency)
        self.ball    = ballresult["Ball"].to_numpy().astype(np.float32)
        self.innings = ballresult["Innings"].to_numpy().astype(np.int32)
        self.score   = ballresult["Batter Score"].to_numpy().astype(np.int32)
        self.extras  = ballresult["Extras"].to_numpy().astype(np.int32)

        # Out/NotOut -> {0: NotOut, 1: Out}
        # The data uses "Not Out" (with a space) and "Out", so normalise by
        # stripping whitespace before matching to be robust to variants.
        out_map = {"Out": 1, "NotOut": 0}
        self.out_enc = (
            ballresult["Out/NotOut"]
            .map(lambda x: out_map.get(str(x).strip().replace(" ", ""), -1))
            .to_numpy().astype(np.int32)
        )

        # Record the distinct innings values present so downstream consumers can
        # index the correct table rows (the data is 1-based: [1, 2], ...).
        self.innings_values = sorted(
            {int(v) for v in ballresult["Innings"].dropna().unique()}
        )

        # Drop rows with unencodable outcomes so they don't pollute tables
        valid = self.out_enc >= 0
        if not valid.all():
            n_drop = int((~valid).sum())
            print(f"[prob_tables] Dropped {n_drop} rows with unknown Out/NotOut values.")
            self.bat_id   = self.bat_id[valid]
            self.bowl_id  = self.bowl_id[valid]
            self.ball     = self.ball[valid]
            self.innings  = self.innings[valid]
            self.score    = self.score[valid]
            self.extras   = self.extras[valid]
            self.out_enc  = self.out_enc[valid]

        # Move to GPU if available
        if self.cp is not None:
            for attr in ("ball", "innings", "bat_id", "bowl_id",
                         "out_enc", "score", "extras"):
                setattr(self, attr, self.cp.asarray(getattr(self, attr)))

    # ------------------------------------------------------------------
    # Table construction
    # ------------------------------------------------------------------
    def build_tables(
        self,
        max_over: int = 100,
        n_innings: int = 4,
        score_bins: int = 7,   # runs per ball: 0..6
        extras_bins: int = 6,  # extras per ball: 0..5 (covers typical cricket)
    ):
        """Build conditional probability tables on GPU.

        Uses a single flattened `bincount` per table type to avoid many
        masked passes over the data. The composite index encodes
        `(over, innings, bat_team, bowl_team)` into one integer so that
        all rows of the target tensor are filled in one kernel launch.

        Parameters
        ----------
        max_over : int
            Maximum over number to include (overs >= this are dropped).
        n_innings : int
            Number of innings to include (typically 2 for limited overs,
            4 for Test matches).
        score_bins : int
            Number of run bins (default 7 covers 0..6 runs per ball).
        extras_bins : int
            Number of extras bins (default 6 covers 0..5 extras per ball).

        Returns
        -------
        tuple
            (wicketP, scoreP, extrasP) — all on GPU if CuPy is available.
        """
        cp = self.cp if self.cp is not None else np

        n_teams = len(self.id_teams)
        over_i   = self.ball.astype(cp.int32)
        innings  = self.innings
        bat      = self.bat_id
        bowl     = self.bowl_id
        out_enc  = self.out_enc
        score    = self.score
        extras   = self.extras

        # Keep only rows in the requested over/innings range and with valid outcomes
        keep = (over_i < max_over) & (innings < n_innings) & (out_enc >= 0)
        if not bool(cp.all(keep)):
            over_i   = over_i[keep]
            innings  = innings[keep]
            bat      = bat[keep]
            bowl     = bowl[keep]
            out_enc  = out_enc[keep]
            score    = score[keep]
            extras   = extras[keep]

        # Composite index for wicket table: (over, innings, bat, bowl) -> outcome
        idx_w = (((((over_i * n_innings + innings) * n_teams + bat) * n_teams + bowl) * 2) + out_enc)
        counts_w = cp.bincount(idx_w, minlength=max_over * n_innings * n_teams * n_teams * 2)
        wicketP = counts_w.reshape(max_over, n_innings, n_teams, n_teams, 2).astype(cp.float32)

        # Composite index for score table: (over, innings, bat, bowl) -> run bin
        idx_s = (((((over_i * n_innings + innings) * n_teams + bat) * n_teams + bowl) * score_bins) + score)
        counts_s = cp.bincount(idx_s, minlength=max_over * n_innings * n_teams * n_teams * score_bins)
        scoreP = counts_s.reshape(max_over, n_innings, n_teams, n_teams, score_bins).astype(cp.float32)

        # Composite index for extras table: (over, innings, bowl) -> extras bin
        idx_e = (((((over_i * n_innings + innings) * n_teams + bowl) * extras_bins) + extras))
        counts_e = cp.bincount(idx_e, minlength=max_over * n_innings * n_teams * extras_bins)
        extrasP = counts_e.reshape(max_over, n_innings, n_teams, extras_bins).astype(cp.float32)

        # Normalise each row to sum to 1 (rows with zero count stay zero;
        # the simulator should fall back to innings-level tables for those).
        self._normalise_rows(wicketP)
        self._normalise_rows(scoreP)
        self._normalise_rows(extrasP)

        self.wicketP = wicketP
        self.scoreP  = scoreP
        self.extrasP = extrasP

        return wicketP, scoreP, extrasP

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _normalise_rows(self, table):
        """Normalise each row (last axis) to sum to 1. Rows that are all-zero
        remain zero so the caller can detect them and use a fallback."""
        cp = self.cp if self.cp is not None else np
        sums = cp.sum(table, axis=-1, keepdims=True)
        # Avoid divide-by-zero: where sum==0 leave row as-is (all zeros).
        safe = cp.where(sums > 0, sums, 1.0)
        table /= safe

    def redistribute(self, probs):
        """Port of `matchsim.redistributepvalues` to GPU tensors.

        Fills missing/zero bins with uniform mass so the distribution is valid
        for sampling. Mirrors the CPU logic: scale existing probabilities by
        1/(1+min_p), then distribute remaining mass uniformly across empty bins.
        """
        cp = self.cp if self.cp is not None else np
        probs = probs.astype(cp.float32)

        # Identify missing/zero entries (treat as "needs redistribution")
        missing = (probs == 0) | cp.isnan(probs)
        n_missing = int(cp.sum(missing).item()) if hasattr(cp, 'sum') else int(np.sum(missing))
        if n_missing == 0:
            return probs

        # Scale existing probabilities down slightly to free up mass
        lowest_p = float(cp.min(probs[~missing]).item()) if (~missing).any() else 0.0
        scale = 1.0 / (1.0 + max(lowest_p, 1e-8))
        probs *= scale

        # Distribute remaining mass uniformly across missing bins
        current_sum = float(cp.sum(probs).item())
        new_ps = (1.0 - current_sum) / n_missing
        probs[missing] = new_ps

        return probs

    def to_cpu(self):
        """Return NumPy copies of the tables for inspection or CPU sampling."""
        if self.cp is None:
            return self.wicketP, self.scoreP, self.extrasP
        return (self.wicketP.get(), self.scoreP.get(), self.extrasP.get())

    def summary(self):
        """Print a short summary of the built tables."""
        cp = self.cp if self.cp is not None else np
        print(f"[prob_tables] teams={len(self.id_teams)}")
        for name, t in (("wicketP", self.wicketP), ("scoreP", self.scoreP), ("extrasP", self.extrasP)):
            if t is None:
                continue
            total = int(cp.sum(t).item())
            print(f"  {name}: shape={t.shape}, sum={total:.4f}")
