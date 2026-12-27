"""Rebuild the declaration table shipped with the package.

This is the source of truth for ``cricketstats/data/declaration_table.pkl``
(the per-over declaration hazard used by the multi-day simulators — see
``declaration_model.py`` and ``BUDGET_FIX_PLAN.md``). It scans a cricsheet
database (folder or zip of match JSON files), extracts one observation per
over of every multi-day innings, and writes the calibrated hazard table.

Observation unit (per over of every multi-day innings)
-----------------------------------------------------
* state = (innings position 1-4, lead bin, remaining-overs bin) on the fixed
  grid: 50-run lead bins 0-600 (12), 50-over remaining-overs bins 450-0 (9).
* position 1 uses the own score as the "lead" dimension (the opposition has
  not batted); positions 2-4 use ``own aggregate - opposition aggregate``,
  clamped into edge bins.
* ``remaining = 450 - (overs bowled in the match so far)``, clamped.
* event: exactly one per declared innings, attributed to its final over.

Usage::

    python build_declaration_table.py \
        --database /home/saranga/Downloads/all_json.zip \
        [--output src/cricketstats/data/declaration_table.pkl] \
        [--min-exposure 50] [--matchtypes Test MDM]

The pickle stores the hazard array plus the raw event/exposure counts and
build metadata, so the hazard can be re-derived (or the fallback threshold
changed) without rescanning the database.
"""

import argparse
import glob
import json
import os
import sys
import time
import zipfile
from datetime import date

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import declaration_model as dm  # noqa: E402

#: Match budget the simulators use for multi-day formats (remaining-overs basis).
MATCH_BUDGET = 450


def _iter_match_files(database, pattern="*.json"):
    """Yield (name, bytes) for every match JSON in a folder or zip database."""
    if os.path.isdir(database):
        for path in sorted(glob.glob(os.path.join(database, "**", pattern),
                                     recursive=True)):
            with open(path, "rb") as f:
                yield os.path.basename(path), f.read()
    elif os.path.isfile(database):
        with zipfile.ZipFile(database) as zf:
            for name in sorted(zf.namelist()):
                if name.lower().endswith(".json") and not name.endswith("/"):
                    with zf.open(name) as f:
                        yield os.path.basename(name), f.read()
    else:
        raise FileNotFoundError(f"database not found: {database}")


def innings_score(inn):
    """Total runs of a cricsheet innings (sum of every delivery's runs.total)."""
    total = 0
    for ov in inn.get("overs", []):
        for d in ov.get("deliveries", []):
            total += int(d.get("runs", {}).get("total", 0))
    return total


def innings_lead_terms(pos, totals):
    """Return ``(own_prior, opp_prior)`` for lead = own_prior + own - opp_prior.

    ``totals[i]`` is the final total of innings ``i`` (0-based).
    """
    S = [0, 0, 0, 0, 0]
    for i, t in enumerate(totals[:5]):
        S[i + 1] = t          # S[1..] = innings 1..5 totals
    if pos == 1:
        return 0.0, 0.0                       # lead = own score
    if pos == 2:
        return 0.0, float(S[1])                 # lead = own - I1
    if pos == 3:
        return float(S[1]), float(S[2])         # lead = I1 + own - I2
    # pos == 4
    return float(S[2]), float(S[1] + S[3])      # lead = I2 + own - (I1+I3)


def count_match(data, events, exposure, max_positions=4):
    """Accumulate one match's per-over declarations into the count tensors."""
    info = data.get("info") or {}
    mtype = str(info.get("match_type", "")).lower()
    if mtype not in ("test", "mdm"):
        return False

    innings = data.get("innings") or []
    if not innings:
        return False
    totals = [innings_score(inn) for inn in innings]

    n = min(len(innings), max_positions)
    overs_before = 0                      # match overs bowled before this innings
    for i in range(n):
        inn = innings[i]
        pos = i + 1
        own_prior, opp_prior = innings_lead_terms(pos, totals)
        declared = bool(inn.get("declared", False))
        overs_list = inn.get("overs") or []
        n_ov = len(overs_list)
        if n_ov == 0:
            continue

        # Cumulative team score after each over of this innings.
        running = np.zeros(n_ov, dtype=np.float64)
        c = 0.0
        for t, ov in enumerate(overs_list):
            for d in ov.get("deliveries", []):
                c += float(d.get("runs", {}).get("total", 0))
            running[t] = c

        lead = own_prior + running - opp_prior
        lead_b = dm.lead_bins(lead)                       # (n_ov,)
        remaining = MATCH_BUDGET - (overs_before + np.arange(1, n_ov + 1))
        overs_b = dm.overs_bins(np.clip(remaining, 0, MATCH_BUDGET))  # (n_ov,)

        pos_idx = pos - 1
        # np.add.at: duplicate cell indices must accumulate (fancy-index += does
        # not count duplicates).
        np.add.at(exposure, (pos_idx, lead_b, overs_b), 1)
        if declared:
            # The declaration is attributed to the innings' final over.
            np.add.at(events, (pos_idx, lead_b[-1], overs_b[-1]), 1)

        overs_before += n_ov
    return True


def build_counts(database, matchtypes=None, verbose_every=2000):
    """Scan the database and return ``(events, exposure, meta)``."""
    events = np.zeros(dm.TABLE_SHAPE, dtype=np.int64)
    exposure = np.zeros(dm.TABLE_SHAPE, dtype=np.int64)
    n_files = n_multiday = n_declared_innings = 0
    t0 = time.time()
    for name, raw in _iter_match_files(database):
        n_files += 1
        if verbose_every and n_files % verbose_every == 0:
            print(f"[build_declaration_table] scanned {n_files} files "
                  f"({time.time() - t0:.0f}s) ...", flush=True)
        try:
            data = json.loads(raw)
        except Exception:
            continue
        if matchtypes is not None:
            mtype = str((data.get("info") or {}).get("match_type", "")).lower()
            if mtype not in matchtypes:
                continue
        if count_match(data, events, exposure):
            n_multiday += 1
    meta = {
        "built": date.today().isoformat(),
        "database": os.path.abspath(database),
        "n_files_scanned": n_files,
        "n_multiday_matches": n_multiday,
        "total_exposure_overs": int(exposure.sum()),
        "total_declarations": int(events.sum()),
        "match_budget": MATCH_BUDGET,
        "table_shape": dm.TABLE_SHAPE,
    }
    return events, exposure, meta


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Rebuild the declaration table pickle from a cricsheet database.")
    ap.add_argument("--database", required=True,
                    help="Path to the cricsheet database (folder or zip).")
    ap.add_argument("--output", default=dm.default_table_path(),
                    help="Output pickle path (default: package data dir).")
    ap.add_argument("--min-exposure", type=int, default=50,
                    help="Minimum cell exposure before its own rate is used "
                         "(hierarchical fallback beyond that).")
    ap.add_argument("--matchtypes", nargs="+", default=["Test", "MDM"],
                    help="cricsheet match types to pool (default: Test MDM).")
    args = ap.parse_args(argv)

    matchtypes = {m.lower() for m in args.matchtypes}
    events, exposure, meta = build_counts(args.database, matchtypes=matchtypes)
    hazard = dm.counts_to_hazard(events, exposure,
                                  min_exposure=args.min_exposure)
    meta["min_exposure"] = int(args.min_exposure)
    dm.save_table(args.output, hazard, events, exposure,
                  min_exposure=args.min_exposure, meta=meta)

    print(f"[build_declaration_table] scanned {meta['n_files_scanned']} files, "
          f"{meta['n_multiday_matches']} multi-day matches -> "
          f"{meta['total_declarations']} declarations over "
          f"{meta['total_exposure_overs']} overs.")
    print(f"[build_declaration_table] wrote {args.output}")

    # Quick audit printout: exposure / declarations per innings position.
    exp_pos = exposure.sum(axis=(1, 2))
    ev_pos = events.sum(axis=(1, 2))
    print("[build_declaration_table] per-position totals (position: exposure, "
          "declarations):")
    for p in range(4):
        print(f"    {p + 1}: {exp_pos[p]:>10} overs, {ev_pos[p]:>6} declared")


if __name__ == "__main__":
    main()