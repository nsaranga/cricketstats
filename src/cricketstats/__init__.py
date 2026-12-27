"""cricketstats — team and player statistics and match simulations from cricsheet.org data.

Submodules:

* ``cricketstats`` — the ``search`` class: filter historical matches from a
  cricsheet database (folder or zip of match JSON files) and collect
  per-player / per-team statistics into pandas DataFrames.
* ``playerindexing`` — build/refresh the ``playerindex.json`` player index
  from an ESPNcricinfo players CSV.
* ``statsprocessor`` — small stat helpers (ratios, first boundary, dot-ball
  series) used while collecting statistics.
* ``prob_tables`` — ``ProbTableBuilder``: conditional probability tables
  (team-level and player-level) built from historical ball-level data.
* ``gpu_matchsim`` — ``GPUMatchSimulator`` / ``NumbaMatchSimulator``:
  team-based Monte Carlo match simulation (GPU via CuPy, or Numba on CPU).
* ``player_gpu_matchsim`` — ``PlayerGPUMatchSimulator`` /
  ``NumbaPlayerMatchSimulator``: player-based Monte Carlo match simulation
  (GPU via CuPy / Numba on CPU; each ball conditioned on the individual
  batter and bowler).
* ``run_gpu_sim`` / ``run_player_sim`` — CLI / notebook entry points for the
  team-based and player-based simulations.
* ``declaration_model`` — data-calibrated per-over declaration hazard table
  for multi-day matches (see ``build_declaration_table`` / the shipped pickle
  ``cricketstats/data/declaration_table.pkl``).
"""

from cricketstats import (build_declaration_table, cricketstats,
                          declaration_model, gpu_matchsim,
                          player_gpu_matchsim, playerindexing, prob_tables,
                          run_gpu_sim, run_player_sim, statsprocessor)