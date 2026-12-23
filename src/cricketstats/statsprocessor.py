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

# Stats Processor functions

def ratio(stat1, stat2, multiplier=None):
    """Return ``stat1 / stat2`` rounded to 2 decimals, or None when ``stat2`` is 0.

    ``multiplier``, when given, scales the ratio (e.g. 100 for a percentage).
    """
    stat = None
    if multiplier and stat2 != 0:
        stat = round(((stat1 / stat2) * multiplier), 2)
    if not multiplier and stat2 != 0:
        stat = round((stat1 / stat2), 2)
    return stat

def firstboundary(shotlist):
    """Return the 1-based ball number of the first boundary in ``shotlist``.

    ``shotlist`` is the per-ball runs list for an innings or period; the
    earlier of the first four and first six is returned, or None if the list
    contains no boundary.
    """
    four = None
    six = None
    if 4 in shotlist:
        four = (shotlist.index(4)+1)
    if 6 in shotlist:
        six = (shotlist.index(6)+1)
    if four and not six:
        return four
    if not four and six:
        return six
    if four and six:
        if four <= six:
            return four
        elif six <= four:
            return six
    if not four and not six:
        return None

def dotballseries(balllist):
    """Return the lengths of consecutive dot-ball (0-run) runs in ``balllist``.

    ``balllist`` is the per-ball runs list for a player's innings; the result
    has one entry per completed run of consecutive 0-run deliveries.
    """
    dotballs = []
    dotballlist = []
    dotballseries = []
    for nth, eachball in enumerate(balllist):
        if eachball == 0:
            dotballs.append(eachball)
            if nth == (len(balllist) - 1):
                dotballlist.append(dotballs)
        if eachball != 0 and dotballs:
            dotballlist.append(dotballs)
            dotballs = []

    for eachlist in dotballlist:
        dotballseries.append(len(eachlist))
    return dotballseries
