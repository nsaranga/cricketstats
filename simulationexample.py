""" 
cricketstats is a script for getting team and player statistics from the cricsheet.org database for data analysis.
Copyright (C) 2021  Saranga Sudarshan

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>. 
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# If you installed cricketstats by pip import the module with line below
import cricketstats as cks

# If you cloned the github repo uncomment the block below.
"""
import os
import sys
module_path = os.path.abspath(os.path.join("./cricketstats/src/"))
if module_path not in sys.path:
    sys.path.append(module_path)
"""


""" 1. Set up the simulation arguments. """
# Arguments are mostly lists, with items separated by commas.

statsdatabase="/home/saranga/Downloads/all_json.zip" # Path of cricsheet.org's all matches json zip file on your system. You can download the file at https://cricsheet.org/downloads/
statsfrom_date=(2021,7,1) # The (Year, Month, Day) from which to start search for probability values
statsto_date=(2022,12,31) # The (Year, Month, Day) from which to end search for probability values
statssex="male" # The male or female team stats to search for
statsmatchtype = "T20" # match type to simulated and search stats for Options: ["Test","ODI", "ODM", "T20",] Explanation of what these mean is found at https://cricsheet.org/downloads/
simulations=10 # Number of matches to simulate. Make sure this is divisble by the number of cores you have in your computer otherwise the module will fail.

# Optional Arguments:
inningsorder = None # This sets the order in which teams bat. Eg. ["Sri Lanka", "Australia","Sri Lanka", "Australia"] for a test match # This overrides the toss rng and sets a specific innings order.

# Run the simulation. This builds team-level probability tables from the
# historical data and simulates the requested number of matches.
results = cks.run_gpu_sim.simulate(
    teams=["Sri Lanka", "Australia"],
    matchtype=statsmatchtype,
    n_sims=simulations,
    from_date=statsfrom_date,
    to_date=statsto_date,
    database=statsdatabase,
    sex=[statssex],
    inningsorder=inningsorder,
)

""" 2. Print result. Output is a pandas dataframe. """
# The output of the simulation is a pandas dataframe.

print_summary_results = cks.run_gpu_sim.print_summary(results)

# You can then use all the familiar pandas methods for statistical analysis and plotting.
# Eg. results["Winner"].value_counts(normalize=True) # This command will give you the winning percentage for each team.

# If you want to save the sim result as a csv file that you can open in excel you can use the line below.
# results.to_csv("./YOUR FILE LOCATION")
