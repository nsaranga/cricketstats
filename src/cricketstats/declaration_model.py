"""Data-calibrated declaration model for multi-day match simulation.

This module implements the fix for the budget-exhaustion bug described in
``BUDGET_FIX_PLAN.md``: with a shared whole-match over budget and no
declaration mechanic, the first two innings consume ~95% of the 450 overs,
the fourth innings gets a couple of overs, the side batting fourth can
essentially never be all out, and the side batting first/third is forced to
a ~0% win rate. Real cricket fixes this with *declarations* — teams stop
batting when they have a lead and enough time remaining — so the simulators
sample a per-over declaration hazard from a table calibrated on real
multi-day cricket.

Model
-----
Discrete-time hazard: each over of every multi-day innings in the training
database contributes one observation — the discrete state at that moment,
``(innings position, lead bin, remaining-overs bin)``, and a binary outcome
"did a declaration occur at the end of this over?". The table stores
``h = events / exposure`` per cell with a hierarchical fallback for thin
cells (cell -> (position, overs-bin) row -> global rate). In simulation the
innings-level declaration probability emerges as ``1 - prod(1 - h_t)``.

Grid (fixed, user-specified — single source of truth lives in the pickle)
------------------------------------------------------------------------
* Innings position: 1-4 (all four positions are a dimension; a side batting
  second *can* declare — the data decides).
* Lead bins: 50-run bins, 0-600 -> 12 bins. Position 1 uses the own score
  (the opposition has not batted); positions 2-4 use
  ``own aggregate - opposition aggregate``, clamped into edge bins.
* Remaining-overs bins: 50-over bins, 450-0 -> 9 bins.
  ``remaining = 450 - overs bowled in the match so far``.
* Out-of-grid values are clamped into the edge bins (catch-all), mirroring
  the ``ProbTableBuilder`` convention.

The table is global (all teams/formats pooled), built once by
``build_declaration_table.py`` and shipped in the repo as
``cricketstats/data/declaration_table.pkl``. The simulators load it and
never rebuild it at runtime.
"""

import os
import pickle
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# ---------------------------------------------------------------------------
# Fixed bin grid (mirrors the grid stored inside the pickle)
# ---------------------------------------------------------------------------
#: Lead / own-score bin width, runs. 50-run bins over 0-600.
LEAD_BIN_WIDTH = 50
#: Remaining-overs bin width, overs. 50-over bins over 0-450.
OVERS_BIN_WIDTH = 50
#: Table shape: (innings positions, lead bins, remaining-overs bins).
TABLE_SHAPE = (4, 12, 9)

#: Path of the shipped table (package data).
def default_table_path():
    """Absolute path of the shipped ``declaration_table.pkl``."""
    return os.path.join(_HERE, "data", "declaration_table.pkl")


def lead_bins(values, width=LEAD_BIN_WIDTH, n_bins=TABLE_SHAPE[1]):
    """Bin lead/own-score values into the fixed grid, clamping out-of-grid.

    Negative leads (e.g. a chasing side behind) clamp into bin 0; values at
    or above ``n_bins * width`` clamp into the final catch-all bin.
    """
    v = np.asarray(values, dtype=np.float64)
    return np.clip(np.floor(v / width), 0, n_bins - 1).astype(np.int64)


def overs_bins(values, width=OVERS_BIN_WIDTH, n_bins=TABLE_SHAPE[2]):
    """Bin remaining-overs values, clamping out-of-grid.

    ``remaining = 450`` lands in the final catch-all bin; 0 lands in bin 0.
    """
    v = np.asarray(values, dtype=np.float64)
    return np.clip(np.floor(v / width), 0, n_bins - 1).astype(np.int64)


# ---------------------------------------------------------------------------
# Count tables -> hazard
# ---------------------------------------------------------------------------
def counts_to_hazard(events, exposure, min_exposure=50):
    """Raw per-cell counts -> per-over declaration hazard, (4, 12, 9).

    Hierarchical fallback for thin cells (no shrinkage / pseudo-counts):

    1. a cell's own rate where its exposure is >= ``min_exposure``;
    2. else the (position, remaining-overs-bin) row rate, where the row's
       total exposure is >= ``min_exposure``;
    3. else the global multi-day rate (global events / global exposure).

    ``events`` and ``exposure`` are (4, 12, 9) count arrays (one observation
    per over of every multi-day innings in the training database; an event is
    recorded for exactly one over per declared innings).
    """
    events = np.asarray(events, dtype=np.float64)
    exposure = np.asarray(exposure, dtype=np.float64)
    if events.shape != TABLE_SHAPE or exposure.shape != TABLE_SHAPE:
        raise ValueError(f"count arrays must have shape {TABLE_SHAPE}")

    tot_exp = exposure.sum()
    tot_ev = events.sum()
    global_rate = tot_ev / tot_exp if tot_exp > 0 else 0.0

    # Row level: (position, overs-bin), pooled over lead bins.
    row_ev = events.sum(axis=1)
    row_exp = exposure.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        row_rate = np.where(row_exp >= min_exposure,
                            row_ev / np.where(row_exp > 0, row_exp, 1.0),
                            global_rate)

    h = np.empty(TABLE_SHAPE, dtype=np.float64)
    thin = exposure < min_exposure
    with np.errstate(invalid="ignore", divide="ignore"):
        cell_rate = np.where(exposure > 0, events / np.where(exposure > 0,
                                                             exposure, 1.0), 0.0)
    h = np.where(thin, np.repeat(row_rate[:, None, :], TABLE_SHAPE[1],
                                  axis=1), cell_rate)
    return np.clip(h, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
_warned = False


def save_table(path, hazard, events, exposure, min_exposure, meta=None):
    """Write the declaration table pickle (dict of arrays + metadata)."""
    obj = {
        "hazard": np.ascontiguousarray(hazard, dtype=np.float64),
        "events": np.ascontiguousarray(events, dtype=np.int64),
        "exposure": np.ascontiguousarray(exposure, dtype=np.int64),
        "min_exposure": int(min_exposure),
        "lead_bin_width": LEAD_BIN_WIDTH,
        "overs_bin_width": OVERS_BIN_WIDTH,
        "meta": meta or {},
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    return obj


def load_table(path=None):
    """Load the declaration table pickle; return the dict or ``None``.

    Never raises: a missing/corrupt/incompatible file yields ``None`` (with a
    one-time warning) so the simulators fall back to today's behaviour
    (no declarations) instead of crashing.
    """
    global _warned
    path = path or default_table_path()
    try:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        h = np.ascontiguousarray(obj["hazard"], dtype=np.float64)
        if h.shape != TABLE_SHAPE:
            raise ValueError(f"hazard shape {h.shape} != {TABLE_SHAPE}")
        if not np.isfinite(h).all():
            raise ValueError("hazard contains non-finite values")
        obj["hazard"] = np.clip(h, 0.0, 1.0)
        return obj
    except Exception as e:
        if not _warned:
            print(f"[declaration_model] WARNING: could not load declaration "
                  f"table from {path} ({type(e).__name__}: {e}); declaration "
                  f"model disabled — multi-day matches will not declare.",
                  file=sys.stderr)
            _warned = True
        return None


def load_hazard(path=None):
    """Convenience wrapper: return just the (4, 12, 9) hazard array or None."""
    obj = load_table(path)
    return obj["hazard"] if obj is not None else None