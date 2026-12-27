"""
GPU conditional probability table builder for cricket match simulation.

This module precomputes all
conditional distributions (wickets, runs, extras) from historical ball-level
data once, so that per-ball sampling during simulation is a cheap tensor
gather instead of repeated pandas `.loc` + `value_counts` calls.

Tables produced (on GPU via CuPy when ``use_gpu=True``, else NumPy):

Team-level tables (``build_team_tables``):
    wicketP[over][bat_team][bowl_team] -> [NotOut, Out] probabilities
    scoreP [over][bat_team][bowl_team] -> [0..6 runs] probabilities
    extrasP[over][bowl_team]          -> [0..5 extras] probabilities
    Cells combine each team's marginal quality (all balls faced / bowled
    against ANY opponent) via a lift composition against the global rate,
    so no cell depends on sparse head-to-head history (see
    ``TEAM_PRIOR_BALLS``).

Player-level tables (``build_player_tables``):
    wicketBatterP[batter]        -> [NotOut, Out] probabilities
    wicketBowlerP[bowler]        -> [NotOut, Out] probabilities
    scoreBatterP[batter]         -> [0..6 runs] probabilities
    scoreBowlerP[bowler]         -> [0..6 runs] probabilities
    extrasBowlerP[bowler]        -> [0..5 extras] probabilities
    team_batters / team_bowlers  -> batting orders & bowler usage per team

Custom-roster player tables (``build_custom_player_tables``):
    Same table schema as ``build_player_tables`` but restricted to the
    players listed by the user in a custom teams dict, e.g.::

        teams = {"England": {"battingorder": [...11 names], "bowlers": [...]},
                 "South Africa": {"battingorder": [...], "bowlers": [...]}}

    Batting order is the user's exact list; bowler usage defaults to the
    empirical usage among the listed bowlers; and an optional per-team
    ``bowler_weights`` dict (summing to 1) controls how much each bowler's
    historical record contributes to the over's outcome distribution
    (a weighted mixture of the listed bowlers' marginal rows).

Match types
-----------
The builder is match-type agnostic: tables are indexed by the raw 1-based
innings labels present in the data (limited-overs: 1-2; Test/MDM multi-day:
1-4), and the over-axis extent is derived from the data by default, so long
multi-day innings (which routinely exceed 100 overs) are not silently dropped.
Passing ``matchtype="Test"`` (or ``"MDM"``) to ``build_tables`` additionally
floors the over-axis extent at 200 overs, so the tables cover essentially the
whole of a long multi-day innings (a Test day is ~90 overs; five days give a
450-over match budget, with individual innings routinely reaching 150-200+).

Usage:
    from prob_tables import ProbTableBuilder
    builder = ProbTableBuilder()
    builder.extract(ballresult_df)
    builder.build_team_tables()          # or builder.build_tables() (alias)
    wicketP, scoreP, extrasP = builder.to_cpu()   # or keep on GPU

    builder.build_player_tables()        # needs Batter/Bowler columns
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Game-state binning (game-state conditioning)
# ---------------------------------------------------------------------------
# Batter state = the number of legal balls that striker had faced *before* the
# delivery in his innings.  The bins are CUMULATIVE and grow in steps of 6
# balls faced: bin 0 = 0-5 balls faced, bin 1 = 0-11, bin 2 = 0-17, ...,
# bin 16 = 96-101.  The final bin doubles as the catch-all — balls faced of
# 102+ also use the last row, which (after cumulative construction) is the
# player's whole-history distribution.  The edges below are the cumulative
# cut points between bins: ``state_bin_index`` clamps at the final bin.
BATTER_BF_EDGES = tuple(range(6, 103, 6))  # (6, 12, ..., 96, 102)

# Bowler state = the 0-based over index of the innings (index 0 = the 1st
# over).  Likewise CUMULATIVE, in steps of 4 overs: bin 0 = overs 1-4, bin 1
# = 1-8, bin 2 = 1-12, ... , bin 29 = 1-120, with the final bin doubling as
# the catch-all for the 121st over onwards (i.e. the whole-history row).
# Cut points fall on multiples of 4.
BOWLER_OVER_EDGES = tuple(range(4, 121, 4))  # (4, 8, ..., 116, 120)

# ---------------------------------------------------------------------------
# Team-table smoothing prior
# ---------------------------------------------------------------------------
# Team cells are estimated from each team's *marginal* quality (all balls the
# team has faced / bowled against any opponent), combined multiplicatively --
# see ``build_team_tables``.  Each marginal is mixed with a pseudo-count prior
# of ``TEAM_PRIOR_BALLS`` virtual balls spread over the global rate for that
# (over, innings) bin, so a team with ``n`` real balls in a bin carries weight
# ``n / (n + TEAM_PRIOR_BALLS)`` on its own empirical rate and the remainder
# on the global rate.  This keeps thin bins (a team that barely batted/bowled
# in a given over) near the population average instead of letting one or two
# deliveries dominate, and -- because the prior is never zero -- guarantees
# every cell is non-empty, so the simulators' uniform last-resort never fires.
TEAM_PRIOR_BALLS = 5.0


def state_bin_index(values, edges):
    """Map raw integer state values to cumulative-bin indices.

    ``np.searchsorted(edges, v, side='right')`` counts how many cut points
    are ``<= v``; values at or above the final cut point would land one past
    the last bin, so the index is clamped to ``len(edges)-1``: the final bin
    is the catch-all for every state at/above the last cut point.  Works on
    host NumPy arrays; callers move the result to their backend of choice.
    """
    values = np.asarray(values)
    edges = np.asarray(edges, dtype=np.int64)
    idx = np.searchsorted(edges, values, side="right")
    return np.minimum(idx, len(edges) - 1).astype(np.int64)


class ProbTableBuilder:
    """Builds conditional probability tables from a ball-level DataFrame.

    ``use_gpu=True`` (default) requires CuPy and builds the tables on the
    GPU (a clear ImportError is raised if CuPy is unavailable — there is no
    silent NumPy fallback). ``use_gpu=False`` builds them with NumPy on the
    CPU, which is the path the Numba simulation engines consume.
    """

    def __init__(self, use_gpu=True):
        self.use_gpu = use_gpu
        self.cp = None
        if use_gpu:
            try:
                import cupy as cp
            except ImportError as exc:
                raise ImportError(
                    "ProbTableBuilder(use_gpu=True) requires CuPy. Install a "
                    "CuPy build matching your CUDA/ROCm setup (e.g. `pip "
                    "install cupy-cuda12x`), or pass use_gpu=False to build "
                    "the tables with NumPy instead."
                ) from exc
            self.cp = cp

        # Encoded arrays (populated by extract())
        self.over = None
        self.innings = None
        self.bat_id = None
        self.bowl_id = None
        self.out_enc = None
        self.score = None
        self.extras = None

        # Team name -> integer id mapping
        self.team_ids = {}
        self.id_teams = []

        # Player name -> integer id mappings (populated by extract() when the
        # ballresult frame carries Batter/Bowler columns)
        self.batter_ids = {}
        self.id_batters = []
        self.bowler_ids = {}
        self.id_bowlers = []
        self.batter = None
        self.bowler = None
        self.bf_state = None   # batter's balls faced *before* each delivery

        # Built tables (populated by build_team_tables())
        self.wicketP = None
        self.scoreP = None
        self.extrasP = None

        # Built player tables (populated by build_player_tables())
        self.player_tables = None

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
                Batting Team, Bowling Team, Innings, Innings Over,
                Batter Score, Extras, Out/NotOut
        """
        required = [
            "Batting Team", "Bowling Team", "Innings", "Innings Over",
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

        # Over index for each delivery. The "Innings Over" column produced by
        # cricketstats.py is 1-based (int(math.ceil(over.ball))), so shift it to
        # a 0-based over number to match the simulator's `for over in range(...)`
        # table indexing. NOTE: the raw "Ball" column is a cumulative ball count
        # within the innings, *not* an over number, and must not be used here.
        self.over    = (ballresult["Innings Over"].to_numpy().astype(np.int64) - 1).astype(np.int32)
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

        # Optional player encoding (needed by build_player_tables()).
        if "Batter" in ballresult.columns:
            batters = list(dict.fromkeys(ballresult["Batter"].dropna().unique()))
            self.batter_ids = {p: i for i, p in enumerate(batters)}
            self.id_batters = batters
            self.batter = (ballresult["Batter"]
                           .map(self.batter_ids).fillna(-1).to_numpy().astype(np.int32))

            # Batter game-state: how many balls *this batter* had faced in the
            # innings *before* the delivery.  The frame is in chronological
            # order per innings (BallID ascending), so a cumulative count of a
            # batter's rows within each (MatchID, InningsID) minus one gives
            # exactly that; this is the state the simulator tracks live as
            # ``balls faced by the striker``.
            keys = [c for c in ("MatchID", "InningsID")
                    if c in ballresult.columns] + ["Batter"]
            self.bf_state = (ballresult
                             .groupby(keys, sort=False)
                             .cumcount()
                             .to_numpy().astype(np.int32))
        if "Bowler" in ballresult.columns:
            bowlers = list(dict.fromkeys(ballresult["Bowler"].dropna().unique()))
            self.bowler_ids = {p: i for i, p in enumerate(bowlers)}
            self.id_bowlers = bowlers
            self.bowler = (ballresult["Bowler"]
                           .map(self.bowler_ids).fillna(-1).to_numpy().astype(np.int32))

        # Drop rows with unencodable outcomes so they don't pollute tables.
        # Player arrays are filtered with the same mask when present; rows with
        # a missing player name become -1 here and are handled by the caller.
        valid = self.out_enc >= 0
        if self.batter is not None:
            valid &= self.batter >= 0
        if self.bowler is not None:
            valid &= self.bowler >= 0
        if not valid.all():
            n_drop = int((~valid).sum())
            print(f"[prob_tables] Dropped {n_drop} rows with unknown/missing values.")
            self.bat_id   = self.bat_id[valid]
            self.bowl_id  = self.bowl_id[valid]
            self.over     = self.over[valid]
            self.innings  = self.innings[valid]
            self.score    = self.score[valid]
            self.extras   = self.extras[valid]
            self.out_enc  = self.out_enc[valid]
            if self.batter is not None:
                self.batter = self.batter[valid]
                self.bf_state = self.bf_state[valid]
            if self.bowler is not None:
                self.bowler = self.bowler[valid]

        # Move to GPU if available
        if self.cp is not None:
            attrs = ["over", "innings", "bat_id", "bowl_id",
                     "out_enc", "score", "extras"]
            if self.batter is not None:
                attrs += ["batter", "bf_state"]
            if self.bowler is not None:
                attrs.append("bowler")
            for attr in attrs:
                setattr(self, attr, self.cp.asarray(getattr(self, attr)))

    # ------------------------------------------------------------------
    # Table construction: TEAM-level tables
    # ------------------------------------------------------------------
    def build_team_tables(
        self,
        max_over: int = None,
        n_innings: int = 4,
        score_bins: int = 7,   # runs per ball: 0..6
        extras_bins: int = 6,  # extras per ball: 0..5 (covers typical cricket)
        matchtype: str = None,
    ):
        """Build conditional probability tables on GPU.

        Team cells are estimated with a **separable (marginal) model**: each
        team's batting-side distribution pools ALL balls it has faced and its
        bowling-side distribution ALL balls it has bowled, against any
        opponent, and the ``(bat, bowl)`` cell is the lift composition of the
        two marginals against the global rate for that (over, innings) bin
        (pseudo-count smoothed, see ``TEAM_PRIOR_BALLS``).  This avoids the
        sparsity of conditioning on the exact team pair -- head-to-head
        history between two sides is usually a single match, which left most
        cells empty and collapsed simulations to the uniform last resort.

        Uses a small number of flattened `bincount` passes per table type to
        avoid many masked passes over the data.

        Parameters
        ----------
        max_over : int, optional
            Maximum over number to include (overs >= this are dropped).
            ``None`` (default) derives it from the data (highest over present
            + 1), so long multi-day innings are kept: Test/MDM innings reach
            ~170+ overs, which a fixed cap of 100 would silently drop.
        matchtype : str, optional
            ``"Test"`` or ``"MDM"`` for multi-day formats. When ``max_over``
            is ``None``, the over-axis extent is floored at 200 overs (the
            data-derived value may be lower when multi-day data is sparse),
            so tables cover essentially whole multi-day innings. Other match
            types (or ``None``) use the plain data-derived extent.
        n_innings : int
            Minimum number of innings axis slots. The innings axis is sized
            ``max(n_innings, highest innings label in the data + 1)`` because
            the engines index it with the raw 1-based innings labels from the
            data (limited-overs: 1-2; Test/MDM multi-day: 1-4).
        score_bins : int
            Number of run bins (default 7 covers 0..6 runs per ball).
        extras_bins : int
            Number of extras bins (default 6 covers 0..5 extras per ball).

        Returns
        -------
        tuple
            (wicketP, scoreP, extrasP) — on the GPU when built with
            ``use_gpu=True``, else NumPy.
        """
        cp = self.cp if self.cp is not None else np

        n_teams = len(self.id_teams)
        over_i   = self.over   # 0-based over number (extract() shifted "Innings Over")
        innings  = self.innings
        bat      = self.bat_id
        bowl     = self.bowl_id
        out_enc  = self.out_enc
        score    = self.score
        extras   = self.extras

        # Derive the over-axis extent from the data when not given, so that no
        # over present in the data is dropped (Test/MDM innings exceed 100 overs).
        # For multi-day formats, additionally floor the extent at 200 overs so
        # the tables cover essentially whole Test/MDM innings even when the
        # historical data is sparse.
        if max_over is None:
            data_max = int(cp.max(over_i)) + 1 if over_i.size else 100
            if matchtype is not None and str(matchtype).strip() in ("Test", "MDM"):
                max_over = max(data_max, 200)
            else:
                max_over = data_max

        # The innings axis is indexed by the raw 1-based innings labels present
        # in the data, so it must be at least (highest label + 1) long to keep
        # every label addressable (Test/MDM use labels 1..4; limited-overs 1..2).
        n_inn_axis = max(n_innings, int(cp.max(innings)) + 1) if innings.size else n_innings

        # Keep only rows in the requested over/innings range and with valid outcomes
        keep = (over_i < max_over) & (innings < n_inn_axis) & (out_enc >= 0)
        if not bool(cp.all(keep)):
            over_i   = over_i[keep]
            innings  = innings[keep]
            bat      = bat[keep]
            bowl     = bowl[keep]
            out_enc  = out_enc[keep]
            score    = score[keep]
            extras   = extras[keep]

        # ---- Separable (marginal) model -----------------------------------
        #
        # Every cell P(outcome | over, innings, bat_team, bowl_team) is
        # estimated from each team's OVERALL quality against ALL opponents,
        # not just the (usually tiny) head-to-head history between the two
        # teams of the simulated matchup.  For each (over, innings) bin:
        #
        #   pg    global outcome distribution   (all balls in the bin)
        #   pb[t] batting-side distribution     (all balls team t has faced)
        #   pw[t] bowling-side distribution     (all balls team t has bowled)
        #
        # and the pair cell is the lift composition of the two marginals
        # against the global baseline -- the same combination the player
        # simulator applies to batter x bowler rows:
        #
        #   P_cell = pb[bat] * pw[bowl] / pg      (renormalised per cell)
        #
        # Each marginal mixes the team's raw histogram with
        # ``TEAM_PRIOR_BALLS`` pseudo-balls spread over ``pg`` before
        # normalising, so thin bins shrink toward the global rate.  Bins with
        # no balls at all fall back to the innings-pooled global distribution
        # (uniform when the innings label was never batted), which makes
        # every cell a valid distribution -- no empty cells, so the engines'
        # uniform last-resort (a 50% wicket-per-ball collapse when head-to-head
        # cells are empty) never fires.

        def _counts(hist_idx, minlength):
            """Flattened bincount -> host-memory float64 counts array."""
            return self._to_numpy(
                cp.bincount(hist_idx, minlength=minlength)).astype(np.float64)

        def _glob_dist(g):
            """(n_over, n_inn, K) global outcome distribution per bin.

            ``g`` holds raw per-bin counts.  Bins with no balls fall back to
            the innings-pooled distribution over all overs; innings labels
            with no balls anywhere fall back to uniform, so the result is
            always a valid distribution.
            """
            tot = g.sum(axis=-1, keepdims=True)                    # (O, I, 1)
            pooled = g.sum(axis=0, keepdims=True)                  # (1, I, K)
            ptot = pooled.sum(axis=-1, keepdims=True)              # (1, I, 1)
            K = g.shape[-1]
            uniform = np.full((1, g.shape[1], K), 1.0 / K)
            pooled_d = np.where(ptot > 0,
                                pooled / np.where(ptot > 0, ptot, 1.0),
                                uniform)
            return np.where(tot > 0,
                            g / np.where(tot > 0, tot, 1.0),
                            pooled_d)

        def _marginal_dist(counts, g_dist):
            """(n_over, n_inn, n_teams, K) smoothed per-team marginals.

            Each team's raw histogram is mixed with ``TEAM_PRIOR_BALLS``
            pseudo-balls spread over the bin's global distribution ``g_dist``
            and then normalised, so a team with ``n`` balls in a bin sits
            between its empirical rate and the global rate with weight
            ``n / (n + TEAM_PRIOR_BALLS)``.
            """
            mixed = counts + TEAM_PRIOR_BALLS * g_dist[:, :, None, :]
            tot = mixed.sum(axis=-1, keepdims=True)
            return mixed / np.where(tot > 0, tot, 1.0)

        def _compose(pb, pw, pg):
            """Lift composition ``pb * pw / pg`` renormalised per cell.

            ``pb``/``pw``/``pg`` are distributions over the last axis; the
            composition is element-wise over the (bat, bowl) team pair.  A
            team's raw histogram is supported only where the global bin
            histogram is (its balls are a subset of the bin's balls), so
            ``pb * pw > 0`` implies ``pg > 0``; the division is guarded
            regardless, and each cell is renormalised to sum to 1.
            """
            safe = np.where(pg > 0, pg, 1.0)
            cell = (pb[:, :, :, None, :] * pw[:, :, None, :, :]
                    / safe[:, :, None, None, :])
            tot = cell.sum(axis=-1, keepdims=True)
            return cell / np.where(tot > 0, tot, 1.0)

        # Global baseline per (over, innings) bin.
        g_w = _counts((((over_i * n_inn_axis + innings) * 2) + out_enc),
                      max_over * n_inn_axis * 2)
        g_w = g_w.reshape(max_over, n_inn_axis, 2)
        g_s = _counts((((over_i * n_inn_axis + innings) * score_bins) + score),
                      max_over * n_inn_axis * score_bins)
        g_s = g_s.reshape(max_over, n_inn_axis, score_bins)
        g_e = _counts((((over_i * n_inn_axis + innings) * extras_bins) + extras),
                      max_over * n_inn_axis * extras_bins)
        g_e = g_e.reshape(max_over, n_inn_axis, extras_bins)

        # Batting-side marginals: balls FACED by each team (all opponents).
        b_w = _counts(((((over_i * n_inn_axis + innings) * n_teams + bat) * 2)
                       + out_enc),
                      max_over * n_inn_axis * n_teams * 2)
        b_w = b_w.reshape(max_over, n_inn_axis, n_teams, 2)
        b_s = _counts(((((over_i * n_inn_axis + innings) * n_teams + bat)
                        * score_bins) + score),
                      max_over * n_inn_axis * n_teams * score_bins)
        b_s = b_s.reshape(max_over, n_inn_axis, n_teams, score_bins)

        # Bowling-side marginals: balls BOWLED by each team (all opponents).
        w_w = _counts(((((over_i * n_inn_axis + innings) * n_teams + bowl) * 2)
                       + out_enc),
                      max_over * n_inn_axis * n_teams * 2)
        w_w = w_w.reshape(max_over, n_inn_axis, n_teams, 2)
        w_s = _counts(((((over_i * n_inn_axis + innings) * n_teams + bowl)
                        * score_bins) + score),
                      max_over * n_inn_axis * n_teams * score_bins)
        w_s = w_s.reshape(max_over, n_inn_axis, n_teams, score_bins)
        w_e = _counts(((((over_i * n_inn_axis + innings) * n_teams + bowl)
                        * extras_bins) + extras),
                      max_over * n_inn_axis * n_teams * extras_bins)
        w_e = w_e.reshape(max_over, n_inn_axis, n_teams, extras_bins)

        # Smoothed distributions, then the pair cells.
        pg_w, pg_s, pg_e = _glob_dist(g_w), _glob_dist(g_s), _glob_dist(g_e)
        pb_w, pw_w = _marginal_dist(b_w, pg_w), _marginal_dist(w_w, pg_w)
        pb_s, pw_s = _marginal_dist(b_s, pg_s), _marginal_dist(w_s, pg_s)
        # extrasP has no batting-team dimension (extras are not attributable
        # to a batter), so its cells are just the bowling team's smoothed
        # marginal -- the same shrinkage-toward-global treatment.
        pe_e = _marginal_dist(w_e, pg_e)

        wicketP = self._to_device_arr(
            _compose(pb_w, pw_w, pg_w).astype(np.float32))
        scoreP = self._to_device_arr(
            _compose(pb_s, pw_s, pg_s).astype(np.float32))
        extrasP = self._to_device_arr(pe_e.astype(np.float32))

        self.wicketP = wicketP
        self.scoreP  = scoreP
        self.extrasP = extrasP

        return wicketP, scoreP, extrasP

    # Backwards-compatible alias for the team-level builder.
    def build_tables(self, *args, **kwargs):
        """Alias of :meth:`build_team_tables` (team-based tables)."""
        return self.build_team_tables(*args, **kwargs)

    # ------------------------------------------------------------------
    # Table construction: PLAYER-level tables
    # ------------------------------------------------------------------
    def _finalise_player_table(self, counts, weight_rows, threshold):
        """Raw disjoint counts -> cumulative, fallback-backed probabilities.

        ``counts`` is an (n_rows, n_state, n_cols) array of raw counts in the
        disjoint state-bin order of the edge scheme (bin k = state range up
        to the k-th cumulative cut point).  Three steps:

        1. **Cumulative construction.** ``np.cumsum`` along the state axis:
           row k of the result holds every historical ball whose state falls
           in cumulative bins 0..k, so row k is the player's distribution for
           states up to that bin, and the final row is the player's
           whole-history distribution (it absorbs the catch-all bin).
        2. **Row normalisation.** Each (player, state) row becomes a
           distribution; all-zero rows stay zero for now.
        3. **Threshold fallback.** A player whose total historical balls is
           below ``threshold`` has their whole block replaced by the pooled
           distribution of the team(s) that list them.  ``weight_rows`` is an
           (n_teams, n_rows) matrix whose entry ``[ti, j]`` is team ``ti``'s
           weight for player ``j`` (0/1 membership for plain empirical pools,
           actual weights when the user gave ``bowler_weights``), so the same
           code produces plain team pools or weighted-mixture pools.
        """
        C = np.cumsum(self._to_numpy(counts).astype(np.float64), axis=1)
        n_rows, n_state, n_cols = C.shape

        sums = C.sum(axis=-1, keepdims=True)
        P = np.where(sums > 0, C / np.where(sums > 0, sums, 1.0), 0.0)

        # Total historical balls per player: the cumulative row is the sum of
        # all disjoint bins, so summing its outcome columns gives the player's
        # whole-history ball count (each ball contributes exactly one count to
        # every outcome table of the same player).
        tot = C[:, -1, :].sum(axis=-1)

        # Team-pooled distributions: weighted (or plain) mixture over each
        # team's listed players -> (n_teams, n_state, n_cols), row-normalised.
        pools = np.einsum("tr,rsk->tsk", weight_rows, P)
        psum = pools.sum(axis=-1, keepdims=True)
        pools = np.where(psum > 0, pools / np.where(psum > 0, psum, 1.0), 0.0)

        out = P
        thin = tot < threshold
        if thin.any():
            n_mem = weight_rows.sum(axis=0)  # teams listing each player
            avg = np.einsum("tr,tsk->rsk", weight_rows, pools)
            avg /= np.where(n_mem > 0, n_mem, 1)[:, None, None]
            out = P.copy()
            out[thin] = avg[thin]

        # Guard: a row that is still all-zero (empty state with no fallback
        # available) is forward-filled from the nearest lower state that has
        # history; cumulative rows are nested, so that is the natural fallback.
        # Players with no history at all stay zero (sample_categorical maps
        # all-zero rows to index 0).
        row_tot = out.sum(axis=-1)  # (n_rows, n_state)
        has_hist = (row_tot > 0).any(axis=1)
        if np.any(row_tot == 0) and has_hist.any():
            src = np.where(row_tot > 0,
                           np.arange(n_state)[None, :], -1)
            np.maximum.accumulate(src, axis=1, out=src)
            first = np.argmax(row_tot > 0, axis=1)  # first populated row
            src = np.where(src < 0, first[:, None], src)
            flat = out.reshape(n_rows, n_state, n_cols)
            rowsel = np.repeat(np.arange(n_rows), n_state)
            out = flat[rowsel, src.reshape(-1)].reshape(n_rows, n_state, n_cols)
        return out

    @staticmethod
    def _membership_matrix(per_team_lists, union):
        """Boolean-ish (n_teams, n_rows) membership matrix.

        ``per_team_lists`` maps team name -> list of player names (the user's
        rosters); ``union`` is the compact roster row order.  Entry ``[ti,
        j]`` is 1 when team ``ti`` lists the player of row ``j``.
        """
        pos = {nm: i for i, nm in enumerate(union)}
        M = np.zeros((len(per_team_lists), len(union)), dtype=np.int64)
        for ti, names in enumerate(per_team_lists.values()):
            for nm in names:
                M[ti, pos[nm]] = 1
        return M

    def _finalise_player_table_innings(self, counts, weight_rows, threshold):
        """Raw disjoint counts -> probabilities with an innings axis.

        ``counts`` is an (n_rows, n_inn, n_state, n_cols) array of raw counts
        (axis 1 is the raw 1-based innings label, axis 2 the cumulative
        game-state bin).  The same three steps as
        :meth:`_finalise_player_table` apply, applied independently to each
        innings slice:

        1. **Cumulative construction** along the state axis (per innings).
        2. **Row normalisation** of every (player, innings, state) row.
        3. **Threshold fallback**: a player whose *total* historical balls
           across all innings is below ``threshold`` has all of their innings
           slices replaced by the pooled distribution of the team(s) listing
           them (pooled per innings/state row).

        On top of that, an (player, innings) slice with no history at all
        (e.g. a bowler never used in the 4th innings of the loaded data) is
        filled from that player's own pooled across-innings distribution, so
        conditioning on a rare innings never produces all-zero rows.
        """
        C = np.cumsum(self._to_numpy(counts).astype(np.float64), axis=2)
        n_rows, n_inn, n_state, n_cols = C.shape

        sums = C.sum(axis=-1, keepdims=True)
        P = np.where(sums > 0, C / np.where(sums > 0, sums, 1.0), 0.0)

        # Total historical balls per player (across all innings/states).
        tot = C.sum(axis=(1, 2, 3))  # (n_rows,)

        # Team-pooled distributions, pooled per (innings, state) row.
        # P is (player, innings, state, outcome); weight_rows is (team, player).
        pools = np.einsum("tr,risk->tisk", weight_rows, P)
        psum = pools.sum(axis=-1, keepdims=True)
        pools = np.where(psum > 0, pools / np.where(psum > 0, psum, 1.0), 0.0)

        out = P
        thin = tot < threshold
        if thin.any():
            n_mem = weight_rows.sum(axis=0)
            avg = np.einsum("tr,tisk->risk", weight_rows, pools)
            avg /= np.where(n_mem > 0, n_mem, 1)[:, None, None, None]
            out = P.copy()
            out[thin] = avg[thin]

        # Fill empty (player, innings) slices from the player's own pooled
        # across-innings distribution (state rows normalised per outcome).
        slice_tot = out.sum(axis=(2, 3))                  # (n_rows, n_inn)
        empty = slice_tot == 0
        if empty.any():
            pooled = out.sum(axis=1)                       # (n_rows, n_state, n_cols)
            ptot = pooled.sum(axis=-1, keepdims=True)
            pooled = np.where(ptot > 0, pooled / np.where(ptot > 0, ptot, 1.0), 0.0)
            r_idx, i_idx = np.nonzero(empty)
            out[r_idx, i_idx] = pooled[r_idx]
        return out

    def build_player_tables(self, score_bins: int = 7, extras_bins: int = 6,
                            max_batters_per_team: int = 11,
                            min_batter_history: int = 50,
                            min_bowler_history: int = 36,
                            condition_innings: bool = True):
        """Build per-player marginal probability tables (CPU or GPU).

        This is the player-level counterpart of :meth:`build_team_tables`.

        Two design points distinguish it from naively mixing player
        distributions:

        1. **Multiplicative composition, not additive.** Adding the batter's
           distribution and the facing bowler's distribution (a weighted
           mixture) answers "which source generated this ball?", but a ball
           outcome must be conditioned on *both* sources being true
           simultaneously. The correct composition of two independent pieces
           of evidence over the same outcome space is the (normalised)
           **product** ``P(outcome) ∝ P_batter(outcome) * P_bowler(outcome)``.
           That product is formed in
           ``player_gpu_matchsim.PlayerGPUMatchSimulator`` at sampling time
           from the marginals built here.
        2. **Clean marginals.** The tables hold each player's empirical
           distribution over their whole history (no over-window filtering),
           so a batter's or bowler's record is always fully represented.

        These are plain empirical, row-normalised tables: there is no
        shrinkage or pseudo-count smoothing. Players whose total historical
        balls fall below the threshold (50 for batters, 36 for bowlers by
        default) fall back to the roster-wide pooled distribution (see
        :meth:`_finalise_player_table`). This unconditioned path carries no
        game-state axis; use :meth:`build_custom_player_tables` with
        ``condition_state=True`` for state-conditioned tables.

        Parameters
        ----------
        score_bins : int
            Runs-per-ball bins (default 7 covers 0..6; higher scores clip).
        extras_bins : int
            Extras-per-ball bins (default 6 covers 0..5; higher clips).
        max_batters_per_team : int
            Batting-order length per team, ordered by total balls faced.
        min_batter_history : int
            Minimum total balls faced for a batter to keep their own
            empirical distribution (default 50); thinner batters fall back
            to the roster-wide pool.
        min_bowler_history : int
            Minimum total balls bowled for a bowler to keep their own
            empirical distribution (default 36); thinner bowlers fall back
            to the roster-wide pool.
        condition_innings : bool
            When True (default), the five outcome tables gain an innings
            axis: shape (n_player, n_innings, ..., outcome), indexed by the
            raw 1-based innings label of the match innings being simulated
            (limited-overs: 1-2; multi-day: 1-4), so run-scoring, wicket and
            extras probabilities are conditioned on which innings of the
            match it is.

        Returns
        -------
        dict with keys:
            ``wicketBatterP``  : (n_batters, 2)       [NotOut, Out]
            ``wicketBowlerP``  : (n_bowlers, 2)       [NotOut, Out]
            ``scoreBatterP``   : (n_batters, score_bins)
            ``scoreBowlerP``   : (n_bowlers, score_bins)
            ``extrasBowlerP``  : (n_bowlers, extras_bins)
            (each gains an innings axis when ``condition_innings=True``)
            ``team_batters``   : {team -> int array of batting-order ids}
            ``team_bowlers``   : {team -> float array of bowler usage probs}
        """
        cp = self.cp if self.cp is not None else np

        if self.batter is None or self.bowler is None:
            raise ValueError(
                "Player tables require 'Batter' and 'Bowler' columns in the "
                "ballresult frame passed to extract()."
            )

        batter = self.batter
        bowler = self.bowler
        bat_team = self.bat_id
        bowl_team = self.bowl_id
        out_enc = self.out_enc
        score = self.score
        extras = self.extras

        # Clip run/extras bins so unexpected values cannot leak into the next
        # composite cell (the team builder has the same leak; avoid it here).
        score_c = cp.clip(score, 0, score_bins - 1)
        extras_c = cp.clip(extras, 0, extras_bins - 1)

        n_b = len(self.id_batters)
        n_w = len(self.id_bowlers)

        # Thin-history fallback pools are roster-wide here (no custom rosters):
        # a single 'team' containing every player makes the pooled fallback
        # the population distribution.
        ones_b = np.ones((1, n_b))
        ones_w = np.ones((1, n_w))

        # ---- Innings axis (optional conditioning dimension) --------------
        # Indexed by the raw 1-based innings label (same convention as the
        # team tables): the axis has (highest label + 1) slots, label L lives
        # in slot L (slot 0 is unused for 1-based data).
        if condition_innings:
            inn_np = self._to_numpy(self.innings)
            n_inn_axis = max(1, int(inn_np.max()) + 1) if inn_np.size else 1
            inn_dev = self._to_device_arr(
                np.clip(inn_np, 0, n_inn_axis - 1).astype(np.int64))
            fin_inn = self._finalise_player_table_innings
        else:
            n_inn_axis = 1
            inn_dev = None
            fin_inn = self._finalise_player_table

        # --- Wicket tables: P(outcome | batter) and P(outcome | bowler) ----
        if condition_innings:
            counts_wb = cp.bincount((batter * n_inn_axis + inn_dev) * 2 + out_enc,
                                    minlength=n_b * n_inn_axis * 2)
            wicketBatterP = self._to_device_arr(fin_inn(
                counts_wb.reshape(n_b, n_inn_axis, 1, 2), ones_b,
                min_batter_history))

            counts_wq = cp.bincount((bowler * n_inn_axis + inn_dev) * 2 + out_enc,
                                    minlength=n_w * n_inn_axis * 2)
            wicketBowlerP = self._to_device_arr(fin_inn(
                counts_wq.reshape(n_w, n_inn_axis, 1, 2), ones_w,
                min_bowler_history))
        else:
            idx_wb = batter * 2 + out_enc
            counts_wb = cp.bincount(idx_wb, minlength=n_b * 2)
            wicketBatterP = self._to_device_arr(self._finalise_player_table(
                counts_wb.reshape(n_b, 1, 2), ones_b, min_batter_history))

            idx_wq = bowler * 2 + out_enc
            counts_wq = cp.bincount(idx_wq, minlength=n_w * 2)
            wicketBowlerP = self._to_device_arr(self._finalise_player_table(
                counts_wq.reshape(n_w, 1, 2), ones_w, min_bowler_history))

        # --- Score tables: P(runs | batter) and P(runs | bowler) ----------
        if condition_innings:
            counts_sb = cp.bincount(
                (batter * n_inn_axis + inn_dev) * score_bins + score_c,
                minlength=n_b * n_inn_axis * score_bins)
            scoreBatterP = self._to_device_arr(fin_inn(
                counts_sb.reshape(n_b, n_inn_axis, 1, score_bins), ones_b,
                min_batter_history))

            counts_sq = cp.bincount(
                (bowler * n_inn_axis + inn_dev) * score_bins + score_c,
                minlength=n_w * n_inn_axis * score_bins)
            scoreBowlerP = self._to_device_arr(fin_inn(
                counts_sq.reshape(n_w, n_inn_axis, 1, score_bins), ones_w,
                min_bowler_history))

            counts_eb = cp.bincount(
                (bowler * n_inn_axis + inn_dev) * extras_bins + extras_c,
                minlength=n_w * n_inn_axis * extras_bins)
            extrasBowlerP = self._to_device_arr(fin_inn(
                counts_eb.reshape(n_w, n_inn_axis, 1, extras_bins), ones_w,
                min_bowler_history))
        else:
            idx_sb = batter * score_bins + score_c
            counts_sb = cp.bincount(idx_sb, minlength=n_b * score_bins)
            scoreBatterP = self._to_device_arr(self._finalise_player_table(
                counts_sb.reshape(n_b, 1, score_bins), ones_b, min_batter_history))

            idx_sq = bowler * score_bins + score_c
            counts_sq = cp.bincount(idx_sq, minlength=n_w * score_bins)
            scoreBowlerP = self._to_device_arr(self._finalise_player_table(
                counts_sq.reshape(n_w, 1, score_bins), ones_w, min_bowler_history))

            idx_eb = bowler * extras_bins + extras_c
            counts_eb = cp.bincount(idx_eb, minlength=n_w * extras_bins)
            extrasBowlerP = self._to_device_arr(self._finalise_player_table(
                counts_eb.reshape(n_w, 1, extras_bins), ones_w, min_bowler_history))

        # --- Batting orders per team: batters ranked by balls faced ---------
        n_teams = len(self.id_teams)
        idx_batorder = bat_team * n_b + batter
        counts_bat = cp.bincount(idx_batorder, minlength=n_teams * n_b)
        counts_bat = counts_bat.reshape(n_teams, n_b)
        # NOTE: sort on the host — CuPy/ROCm's argsort has been observed to
        # segfault on this (small, int64) input, so take counts back to NumPy,
        # rank there, and return the orders to the active backend.
        counts_bat_np = self._to_numpy(counts_bat)
        team_batters = {}
        for ti, team in enumerate(self.id_teams):
            order = np.argsort(-counts_bat_np[ti], kind="stable")[:max_batters_per_team]
            team_batters[team] = self._to_device_arr(order)

        # --- Bowler usage per team: fraction of balls each bowler delivered -
        idx_usage = bowl_team * n_w + bowler
        counts_use = cp.bincount(idx_usage, minlength=n_teams * n_w)
        counts_use = counts_use.reshape(n_teams, n_w).astype(cp.float32)
        counts_use = counts_use + 1.0  # uniform prior on bowler usage
        self._normalise_rows(counts_use)
        team_bowlers = {}
        for ti, team in enumerate(self.id_teams):
            team_bowlers[team] = counts_use[ti]

        # --- Overall (base) distributions over the same outcome spaces -----
        # Needed for the lift-style multiplicative composition
        # P(outcome) ∝ P_batter(outcome) * P_bowler(outcome) / P_base(outcome)
        # used by PlayerGPUMatchSimulator: a raw normalised product of two
        # marginals shrinks rare outcomes quadratically (0.04*0.04 ≈ 0.0016),
        # while dividing by the population base rate restores the correct
        # scale for average player-vs-player matchups and keeps the
        # multiplicative sharpening for extreme ones.
        def _base_vec(counts):
            v = counts.sum(axis=0).astype(cp.float64)
            s = v.sum()
            if float(s) > 0:
                v = v / s
            else:
                v = v + 1.0 / len(v)
            return v

        # Base vectors stay pooled across innings (population priors for the
        # lift composition); pool the innings axis when it exists.
        def _pool_innings(counts, n_rows, n_cols):
            if condition_innings:
                counts = self._to_numpy(counts).reshape(
                    n_rows, n_inn_axis, n_cols).sum(axis=1)
            else:
                counts = self._to_numpy(counts).reshape(n_rows, n_cols)
            return _base_vec(counts)

        self.player_tables = {
            "wicketBatterP": wicketBatterP,
            "wicketBowlerP": wicketBowlerP,
            "scoreBatterP": scoreBatterP,
            "scoreBowlerP": scoreBowlerP,
            "extrasBowlerP": extrasBowlerP,
            "base_wicketP": _pool_innings(counts_wb, n_b, 2),
            "base_scoreP": _pool_innings(counts_sq, n_w, score_bins),
            "base_extrasP": _pool_innings(counts_eb, n_w, extras_bins),
            "team_batters": team_batters,
            "team_bowlers": team_bowlers,
            "condition_state": False,
            "condition_innings": condition_innings,
            "n_innings_axis": n_inn_axis,
        }
        if condition_innings:
            print(f"[prob_tables] Innings conditioning ON: innings axis "
                  f"size={n_inn_axis} (raw 1-based labels 1..{n_inn_axis - 1})")
        return self.player_tables

    # ------------------------------------------------------------------
    # Table construction: CUSTOM-ROSTER player tables
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_names(names, idmap):
        """Map user-supplied player names onto encoded ids.

        Exact match first, then a case/whitespace-insensitive fallback (the
        cricsheet data and user notebooks may differ in spacing or case).
        Returns ``(ids, unresolved)`` where ``ids[i]`` is the encoded id for
        ``names[i]`` or ``None`` when the name has no historical record.
        """
        lower = {str(k).strip().lower(): k for k in idmap}
        ids, unresolved = [], []
        for nm in names:
            key = str(nm).strip()
            if key in idmap:
                ids.append(idmap[key])
            elif key.lower() in lower:
                ids.append(idmap[lower[key.lower()]])
            else:
                ids.append(None)
                unresolved.append(nm)
        return ids, unresolved

    def build_custom_player_tables(self, teams, bowler_weights=None,
                                   score_bins: int = 7, extras_bins: int = 6,
                                   min_batter_history: int = 50,
                                   min_bowler_history: int = 36,
                                   condition_state: bool = True,
                                   condition_innings: bool = True,
                                   batter_edges=BATTER_BF_EDGES,
                                   bowler_edges=BOWLER_OVER_EDGES):
        """Build player-level tables restricted to a user-supplied roster.

        Parameters
        ----------
        teams : dict
            The custom team definitions::

                {"England": {"battingorder": [...], "bowlers": [...]},
                 "South Africa": {"battingorder": [...], "bowlers": [...]}}

            Each team's ``battingorder`` is used *verbatim* as the simulated
            batting order (it need not match the historical order). Optional
            per-team key ``"bowler_weights"`` (dict name -> weight, or list
            aligned with ``bowlers``) overrides the empirical bowler usage:
            the weights must sum to 1 and define how much each bowler's
            historical record contributes to the bowling side's over-outcome
            distribution — the over is sampled from the weighted *mixture*
            ``sum_i w_i * P_bowler_i`` of the listed bowlers' marginals.
        bowler_weights : dict, optional
            Alternative way to supply the same weights: ``{team -> weights}``
            (dict or list). A team-level ``"bowler_weights"`` entry in
            ``teams`` takes precedence.
        score_bins, extras_bins
            Same meaning as in :meth:`build_player_tables`.
        min_batter_history : int
            Minimum total balls faced for a batter to keep their own
            empirical distribution (default 50); thinner batters fall back
            to their team's pooled distribution.
        min_bowler_history : int
            Minimum total balls bowled for a bowler to keep their own
            empirical distribution (default 36); thinner bowlers fall back
            to their team's pooled (or weighted-mixture, if the user gave
            bowler weights) distribution.
        condition_state : bool
            When True (default), the five outcome tables gain a game-state
            axis: the batter tables are indexed by the striker's *balls
            faced* (edges
            ``batter_edges``, cumulative groups of 6 balls faced, 17 bins
            by default) and the bowler tables by the *over of the innings*
            being bowled (edges ``bowler_edges``, cumulative groups of 4
            overs, 30 bins by default).
        condition_innings : bool
            When True (default), the five outcome tables gain an innings
            axis: shape (n_player, n_innings, [n_state], outcome), indexed
            by the raw 1-based innings label of the match innings being
            simulated (limited-overs: 1-2; multi-day: 1-4), so run-scoring,
            wicket and extras probabilities are conditioned on which innings
            of the match it is.
        batter_edges, bowler_edges
            Custom state cut points (see ``BATTER_BF_EDGES`` /
            ``BOWLER_OVER_EDGES``).

        Returns
        -------
        dict
            Same schema as :meth:`build_player_tables`, plus
            ``bowler_mix_wicket``/``bowler_mix_score``/``bowler_mix_extras``
            ``(n_teams, K)`` mixture rows (zero rows for teams without
            weights) and ``mix_teams``. The builder's ``team_ids``/``id_teams``
            are replaced by the user's team names in dict order.

        Notes
        ----
        * Players listed by the user but absent from the historical data get
          a zero-count row, which falls back to their *team's* pooled
          distribution (the pooled rate of the team's other listed players)
          — debutants behave like an average player from their own side (a
          uniform prior would give them a 50% wicket chance per ball and
          would contaminate any user-weighted bowler mixture).
        * Players with thin history (fewer than ``min_batter_history`` balls
          faced / ``min_bowler_history`` balls bowled) fall back the same way.
          Players listed by two teams get the average of the two team pools.
        * Names that cannot be resolved at all are reported (with close
          matches suggested) and receive their team's pooled row.
        """
        cp = self.cp if self.cp is not None else np

        if self.batter is None or self.bowler is None:
            raise ValueError(
                "Custom-roster tables require 'Batter' and 'Bowler' columns "
                "in the ballresult frame passed to extract()."
            )
        if not teams or len(teams) < 2:
            raise ValueError("'teams' must define at least two teams.")

        team_names = list(dict.fromkeys(str(t) for t in teams.keys()))

        # ---- validate rosters & weights --------------------------------
        bat_orders, bowl_lists, weight_lists = {}, {}, {}
        for team in team_names:
            spec = teams[team]
            order = [str(p) for p in spec["battingorder"]]
            bowls = [str(p) for p in spec["bowlers"]]
            if not order:
                raise ValueError(f"Team {team!r}: empty battingorder.")
            if not bowls:
                raise ValueError(f"Team {team!r}: empty bowlers list.")
            bat_orders[team] = order
            bowl_lists[team] = bowls

            w = None
            if isinstance(bowler_weights, dict) and team in bowler_weights:
                w = bowler_weights[team]
            if isinstance(spec, dict) and "bowler_weights" in spec:
                w = spec["bowler_weights"]  # team-level takes precedence
            if w is None:
                weight_lists[team] = None
            else:
                if isinstance(w, dict):
                    missing = [p for p in bowls if p not in w]
                    if missing:
                        raise ValueError(
                            f"Team {team!r}: bowler_weights is missing "
                            f"entries for {missing}"
                        )
                    w_arr = np.asarray(
                        [float(w[p]) for p in bowls], dtype=np.float64)
                else:
                    w_arr = np.asarray(w, dtype=np.float64)
                    if w_arr.size != len(bowls):
                        raise ValueError(
                            f"Team {team!r}: bowler_weights list must align "
                            f"with the {len(bowls)}-entry bowlers list"
                        )
                total = float(w_arr.sum())
                if abs(total - 1.0) > 1e-3:
                    raise ValueError(
                        f"Team {team!r}: bowler_weights must sum to 1 "
                        f"(got {total:.6f})"
                    )
                weight_lists[team] = w_arr / total

        # ---- resolve player names onto compact roster ids ------------------
        bat_union = list(dict.fromkeys(
            nm for team in team_names for nm in bat_orders[team]))
        bowl_union = list(dict.fromkeys(
            nm for team in team_names for nm in bowl_lists[team]))

        bat_ids, bat_unresolved = self._resolve_names(bat_union, self.batter_ids)
        bowl_ids, bowl_unresolved = self._resolve_names(bowl_union, self.bowler_ids)

        import difflib
        for label, unresolved, known in (
                ("batters", bat_unresolved, self.id_batters),
                ("bowlers", bowl_unresolved, self.id_bowlers)):
            if unresolved:
                print(f"[prob_tables] WARNING: {len(unresolved)} listed "
                      f"{label} have no historical record and fall back to "
                      f"their team's pooled distribution: {unresolved}")
                for nm in unresolved[:10]:
                    close = difflib.get_close_matches(str(nm), known, n=3)
                    if close:
                        print(f"[prob_tables]   similar known {label[:-1]}s: {close}")

        # Compact-id lookup: player name -> row index in the compact tables.
        bat_compact = {nm: i for i, nm in enumerate(bat_union)}
        bowl_compact = {nm: i for i, nm in enumerate(bowl_union)}
        n_b, n_w = len(bat_union), len(bowl_union)

        # old encoded id -> compact row index (-1 = not in any roster)
        map_old_bat = np.full(len(self.id_batters), -1, dtype=np.int64)
        for nm, pos in bat_compact.items():
            if nm in self.batter_ids:
                map_old_bat[self.batter_ids[nm]] = pos
        map_old_bowl = np.full(len(self.id_bowlers), -1, dtype=np.int64)
        for nm, pos in bowl_compact.items():
            if nm in self.bowler_ids:
                map_old_bowl[self.bowler_ids[nm]] = pos

        map_bat = self._to_device_arr(map_old_bat)
        map_bowl = self._to_device_arr(map_old_bowl)

        # ---- counts over the roster-restricted rows -----------------------
        mb = map_bat[self.batter]        # (n,) compact batter row per row
        q = map_bowl[self.bowler]        # (n,) compact bowler row per row
        out_enc = self.out_enc
        score_c = cp.clip(self.score, 0, score_bins - 1)
        extras_c = cp.clip(self.extras, 0, extras_bins - 1)

        sel_b = mb >= 0
        sel_q = q >= 0

        # ---- game-state axes (batter: balls faced, bowler: over number) ----
        if condition_state:
            if self.bf_state is None:
                raise ValueError(
                    "condition_state=True needs the 'Batter' column (and "
                    "MatchID/InningsID if present) in the ballresult frame.")
            bf_edges_np = np.asarray(batter_edges, dtype=np.int64)
            ob_edges_np = np.asarray(bowler_edges, dtype=np.int64)
            bfbin = self._to_device_arr(state_bin_index(
                self._to_numpy(self.bf_state), bf_edges_np))
            overbin = self._to_device_arr(state_bin_index(
                self._to_numpy(self.over), ob_edges_np))
            # state_bin_index clamps into the last (catch-all) bin, so the
            # number of disjoint state bins equals len(edges), not len(edges)+1.
            n_bf = len(bf_edges_np)
            n_ob = len(ob_edges_np)
        else:
            bfbin = overbin = None
            n_bf = n_ob = 1

        # ---- Innings axis (optional conditioning dimension) --------------
        # Indexed by the raw 1-based innings label (same convention as the
        # team tables): the axis has (highest label + 1) slots, label L lives
        # in slot L (slot 0 is unused for 1-based data).
        if condition_innings:
            inn_np = self._to_numpy(self.innings)
            n_inn_axis = max(1, int(inn_np.max()) + 1) if inn_np.size else 1
            inn_dev = self._to_device_arr(
                np.clip(inn_np, 0, n_inn_axis - 1).astype(np.int64))
            fin_inn = self._finalise_player_table_innings
        else:
            n_inn_axis = 1
            inn_dev = None
            fin_inn = self._finalise_player_table

        # Threshold fallback pools: thin-history players fall back to the
        # pooled distribution of the team(s) that list them (a weighted
        # mixture when the user gave bowler weights), instead of a smooth
        # shrinkage prior.  Pools are formed per state bin, so the fallback
        # distribution is the team's pooled rate *in that game state*.
        wmat_bat = np.asarray(self._membership_matrix(bat_orders, bat_union),
                              dtype=np.float64)
        wmat_bowl = np.asarray(self._membership_matrix(bowl_lists, bowl_union),
                               dtype=np.float64)
        for ti, team in enumerate(team_names):
            w_arr = weight_lists.get(team)
            if w_arr is not None:
                for nm, wi in zip(bowl_lists[team], w_arr):
                    wmat_bowl[ti, bowl_compact[nm]] = float(wi)

        def finalise(counts_dev, n_rows, n_cols, wmat, threshold, n_state):
            if condition_innings:
                counts_np = self._to_numpy(counts_dev).reshape(
                    n_rows, n_inn_axis, n_state, n_cols)
                return self._to_device_arr(
                    self._finalise_player_table_innings(
                        counts_np, wmat, threshold))
            counts_np = self._to_numpy(counts_dev).reshape(
                n_rows, n_state, n_cols)
            return self._to_device_arr(self._finalise_player_table(
                counts_np, wmat, threshold))

        if condition_state:
            # Flat index layout: ((player * n_inn + inn) * n_state + state)
            # * n_cols + col.
            mb_i = mb[sel_b] if not condition_innings else \
                (mb[sel_b] * n_inn_axis + inn_dev[sel_b])
            q_i = q[sel_q] if not condition_innings else \
                (q[sel_q] * n_inn_axis + inn_dev[sel_q])
            counts_wb = cp.bincount(
                mb_i * (n_bf * 2) + bfbin[sel_b] * 2 + out_enc[sel_b],
                minlength=n_b * n_inn_axis * n_bf * 2)
            wicketBatterP = finalise(counts_wb, n_b, 2, wmat_bat,
                                     min_batter_history, n_bf)

            counts_wq = cp.bincount(
                q_i * (n_ob * 2) + overbin[sel_q] * 2 + out_enc[sel_q],
                minlength=n_w * n_inn_axis * n_ob * 2)
            wicketBowlerP = finalise(counts_wq, n_w, 2, wmat_bowl,
                                     min_bowler_history, n_ob)

            counts_sb = cp.bincount(
                mb_i * (n_bf * score_bins) +
                bfbin[sel_b] * score_bins + score_c[sel_b],
                minlength=n_b * n_inn_axis * n_bf * score_bins)
            scoreBatterP = finalise(counts_sb, n_b, score_bins, wmat_bat,
                                    min_batter_history, n_bf)

            counts_sq = cp.bincount(
                q_i * (n_ob * score_bins) +
                overbin[sel_q] * score_bins + score_c[sel_q],
                minlength=n_w * n_inn_axis * n_ob * score_bins)
            scoreBowlerP = finalise(counts_sq, n_w, score_bins, wmat_bowl,
                                    min_bowler_history, n_ob)

            counts_eb = cp.bincount(
                q_i * (n_ob * extras_bins) +
                overbin[sel_q] * extras_bins + extras_c[sel_q],
                minlength=n_w * n_inn_axis * n_ob * extras_bins)
            extrasBowlerP = finalise(counts_eb, n_w, extras_bins, wmat_bowl,
                                     min_bowler_history, n_ob)
        else:
            mb_i = mb[sel_b] if not condition_innings else \
                (mb[sel_b] * n_inn_axis + inn_dev[sel_b])
            q_i = q[sel_q] if not condition_innings else \
                (q[sel_q] * n_inn_axis + inn_dev[sel_q])
            counts_wb = cp.bincount(mb_i * 2 + out_enc[sel_b],
                                    minlength=n_b * n_inn_axis * 2)
            wicketBatterP = finalise(counts_wb, n_b, 2, wmat_bat,
                                     min_batter_history, 1)

            counts_wq = cp.bincount(q_i * 2 + out_enc[sel_q],
                                    minlength=n_w * n_inn_axis * 2)
            wicketBowlerP = finalise(counts_wq, n_w, 2, wmat_bowl,
                                     min_bowler_history, 1)

            counts_sb = cp.bincount(mb_i * score_bins + score_c[sel_b],
                                    minlength=n_b * n_inn_axis * score_bins)
            scoreBatterP = finalise(counts_sb, n_b, score_bins, wmat_bat,
                                    min_batter_history, 1)

            counts_sq = cp.bincount(q_i * score_bins + score_c[sel_q],
                                    minlength=n_w * n_inn_axis * score_bins)
            scoreBowlerP = finalise(counts_sq, n_w, score_bins, wmat_bowl,
                                    min_bowler_history, 1)

            counts_eb = cp.bincount(q_i * extras_bins + extras_c[sel_q],
                                    minlength=n_w * n_inn_axis * extras_bins)
            extrasBowlerP = finalise(counts_eb, n_w, extras_bins, wmat_bowl,
                                     min_bowler_history, 1)

        # ---- per-team structures ---------------------------------------
        n_teams = len(team_names)
        team_batters = {}
        team_bowlers = {}
        # With state conditioning the mixtures gain the bowler over-bin axis:
        # shape (n_teams, n_ob, K); otherwise (n_teams, K) as before.
        mix_w = np.zeros((n_teams, n_ob, 2) if condition_state
                         else (n_teams, 2), dtype=np.float64)
        mix_s = np.zeros((n_teams, n_ob, score_bins) if condition_state
                         else (n_teams, score_bins), dtype=np.float64)
        mix_e = np.zeros((n_teams, n_ob, extras_bins) if condition_state
                         else (n_teams, extras_bins), dtype=np.float64)
        if condition_innings:
            # Innings axis inserted after the team axis; the over-bin axis is
            # only present with state conditioning.
            if condition_state:
                mix_w = np.zeros((n_teams, n_inn_axis, n_ob, 2),
                                 dtype=np.float64)
                mix_s = np.zeros((n_teams, n_inn_axis, n_ob, score_bins),
                                 dtype=np.float64)
                mix_e = np.zeros((n_teams, n_inn_axis, n_ob, extras_bins),
                                 dtype=np.float64)
            else:
                mix_w = np.zeros((n_teams, n_inn_axis, 2), dtype=np.float64)
                mix_s = np.zeros((n_teams, n_inn_axis, score_bins),
                                 dtype=np.float64)
                mix_e = np.zeros((n_teams, n_inn_axis, extras_bins),
                                 dtype=np.float64)
        mix_teams = []

        wicketBowlerP_np = self._to_numpy(wicketBowlerP)
        scoreBowlerP_np = self._to_numpy(scoreBowlerP)
        extrasBowlerP_np = self._to_numpy(extrasBowlerP)
        counts_wq_np = self._to_numpy(counts_wq).reshape(
            n_w, n_inn_axis if condition_innings else 1,
            n_ob if condition_state else 1, 2)
        _cw_tot = float(counts_wq_np.sum())
        base_out = (float(counts_wq_np[..., 1].sum()) / _cw_tot
                    if _cw_tot > 0 else 0.0)

        for ti, team in enumerate(team_names):
            # Batting order: the user's exact list, in order.
            order_ids = [bat_compact[nm] for nm in bat_orders[team]]
            team_batters[team] = self._to_device_arr(np.asarray(order_ids,
                                                                dtype=np.int64))

            bowls = bowl_lists[team]
            w_arr = weight_lists.get(team)
            usage = np.zeros(n_w, dtype=np.float64)
            if w_arr is not None:
                # User-defined weights: they define both the bowler usage and
                # the over-outcome mixture for this team.
                for nm, wt in zip(bowls, w_arr):
                    usage[bowl_compact[nm]] = wt
                # Weighted mixture of the listed bowlers' marginals: the
                # over-outcome distribution is sum_i w_i * P_bowler_i.
                # With state conditioning the per-bowler rows carry the
                # over-bin axis too, so the mixture keeps it as well.
                rows = np.stack([bowl_compact[nm] for nm in bowls])
                wc = w_arr[:, None, None] if condition_state else w_arr[:, None]
                if condition_innings and condition_state:
                    # Player rows are (n_inn_axis, n_ob, K): broadcast the
                    # weight over the innings axis too.
                    wc = w_arr[:, None, None, None]
                elif condition_innings:
                    # Player rows are (n_inn_axis, K).
                    wc = w_arr[:, None, None]
                mix_w[ti] = (wc * wicketBowlerP_np[rows]).sum(axis=0)
                mix_s[ti] = (wc * scoreBowlerP_np[rows]).sum(axis=0)
                mix_e[ti] = (wc * extrasBowlerP_np[rows]).sum(axis=0)
                mix_teams.append(team)
            else:
                # Empirical usage: fraction of loaded balls delivered by each
                # listed bowler, restricted to this team's matches when the
                # team name matches the historical data's spelling.
                hist_ti = self.team_ids.get(team)
                bowl_np = self._to_numpy(self.bowler)
                team_row_mask = None
                if hist_ti is not None:
                    team_row_mask = self._to_numpy(self.bowl_id) == hist_ti
                for nm in bowls:
                    if nm in self.bowler_ids:
                        old_id = self.bowler_ids[nm]
                        col = bowl_np == old_id
                        if team_row_mask is not None:
                            col &= team_row_mask
                        usage[bowl_compact[nm]] = float(col.sum())
                total = usage.sum()
                if total > 0:
                    usage = usage / total
                else:
                    usage[:] = 0.0
                    for nm in bowls:
                        usage[bowl_compact[nm]] = 1.0 / len(bowls)
            team_bowlers[team] = self._to_device_arr(usage)

        # ---- base distributions (lift composition) ------------------------
        def _base_vec(counts):
            v = counts.sum(axis=0).astype(np.float64)
            s = v.sum()
            if s > 0:
                v = v / s
            else:
                v = v + 1.0 / len(v)
            return v

        def _base_state(counts, n_rows, n_state, n_cols):
            """Population base rate per game-state bin, rows normalised.

            Only used when ``condition_state`` is True: the lift composition
            divides by the population marginal *in the current state*, so the
            bases carry the same state axis as the bowler tables.  When the
            tables are innings-conditioned the innings axis is pooled away
            (the base stays a population prior over states, not innings).
            """
            n_inn_eff = n_inn_axis if condition_innings else 1
            v = (self._to_numpy(counts)
                 .reshape(n_rows, n_inn_eff, n_state, n_cols)
                 .sum(axis=(0, 1)).astype(np.float64))
            tot = v.sum(axis=1, keepdims=True)
            pos = tot > 0
            v = np.where(pos, v / np.where(pos, tot, 1.0), 1.0 / n_cols)
            return v

        if condition_state:
            base_w = _base_state(counts_wq, n_w, n_ob, 2)
            base_s = _base_state(counts_sq, n_w, n_ob, score_bins)
            base_e = _base_state(counts_eb, n_w, n_ob, extras_bins)
        else:
            def _pool2(counts, n_rows, n_cols):
                c = self._to_numpy(counts)
                if condition_innings:
                    c = c.reshape(n_rows, n_inn_axis, n_cols).sum(axis=1)
                else:
                    c = c.reshape(n_rows, n_cols)
                return _base_vec(c)
            base_w = _pool2(counts_wb, n_b, 2)
            base_s = _pool2(counts_sq, n_w, score_bins)
            base_e = _pool2(counts_eb, n_w, extras_bins)

        self.player_tables = {
            "wicketBatterP": wicketBatterP,
            "wicketBowlerP": wicketBowlerP,
            "scoreBatterP": scoreBatterP,
            "scoreBowlerP": scoreBowlerP,
            "extrasBowlerP": extrasBowlerP,
            "base_wicketP": base_w,
            "base_scoreP": base_s,
            "base_extrasP": base_e,
            "team_batters": team_batters,
            "team_bowlers": team_bowlers,
            "bowler_mix_wicket": self._to_device_arr(mix_w),
            "bowler_mix_score": self._to_device_arr(mix_s),
            "bowler_mix_extras": self._to_device_arr(mix_e),
            "mix_teams": mix_teams,
            "condition_state": condition_state,
            "condition_innings": condition_innings,
            "n_innings_axis": n_inn_axis,
            "batter_state_edges": (tuple(batter_edges)
                                   if condition_state else None),
            "bowler_state_edges": (tuple(bowler_edges)
                                   if condition_state else None),
        }

        # The simulator's team axis now follows the user's roster.
        self.team_ids = {t: i for i, t in enumerate(team_names)}
        self.id_teams = team_names

        if mix_teams:
            for team in mix_teams:
                ti = team_names.index(team)
                rows_m = wmat_bowl[ti] > 0
                tot_m = float(counts_wq_np[rows_m].sum())
                team_base = (float(counts_wq_np[rows_m][..., 1].sum()) / tot_m
                             if tot_m > 0 else base_out)
                mw = np.asarray(mix_w[ti])
                p_out = (float(mw[..., 1].mean())
                         if (condition_state or condition_innings)
                         else float(mw[1]))
                print(f"[prob_tables]   {team}: weighted bowler mix "
                      f"P(out)={p_out:.4f} "
                      f"{'(mean over state bins, ' if (condition_state or condition_innings) else ''}"
                      f"team base {team_base:.4f}, overall roster base "
                      f"{base_out:.4f})")
            print(f"[prob_tables] Custom-roster tables built: "
                  f"{n_b} batters, {n_w} bowlers; "
                  f"bowler weights active for: {mix_teams}")
        else:
            print(f"[prob_tables] Custom-roster tables built: "
                  f"{n_b} batters, {n_w} bowlers "
                  f"(empirical bowler usage)")
        if condition_state:
            print(f"[prob_tables] State conditioning ON: "
                  f"batter balls-faced bins={n_bf}, bowler over bins={n_ob}")
        if condition_innings:
            print(f"[prob_tables] Innings conditioning ON: innings axis "
                  f"size={n_inn_axis} (raw 1-based labels 1..{n_inn_axis - 1})")
        return self.player_tables

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _to_numpy(self, arr):
        """Return ``arr`` as a NumPy array (host memory)."""
        if hasattr(arr, "get"):          # CuPy array
            return arr.get()
        return np.asarray(arr)

    def _to_device_arr(self, arr):
        """Return ``arr`` on the active backend (CuPy when ``use_gpu=True``)."""
        if self.cp is not None:
            return self.cp.asarray(arr)
        return np.asarray(arr)

    def _normalise_rows(self, table):
        """Normalise each row (last axis) to sum to 1. Rows that are all-zero
        remain zero so the caller can detect them and use a fallback."""
        cp = self.cp if self.cp is not None else np
        sums = cp.sum(table, axis=-1, keepdims=True)
        # Avoid divide-by-zero: where sum==0 leave row as-is (all zeros).
        safe = cp.where(sums > 0, sums, 1.0)
        table /= safe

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
