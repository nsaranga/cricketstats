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
import os
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from bs4 import BeautifulSoup

MAX_WORKERS = 8        # small pool: the bottleneck is the network, not CPU
REQUEST_TIMEOUT = 15   # seconds; prevents a dead connection hanging the whole run

def _fetch_player_text(session, playername, playerid):
    """Fetch one player page and return its profile block text, or None on failure."""
    url = f"https://www.espncricinfo.com/*/content/player/{playerid}.html"
    print(f"{playername}, {url}")
    try:
        # Session reuses the underlying connection pool across requests
        webpage = session.get(url, timeout=REQUEST_TIMEOUT)
        webpage.raise_for_status()
    except requests.RequestException as exc:
        print(f"  fetch failed for {playername}: {exc}")
        return None

    playerpage = BeautifulSoup(webpage.content, "html.parser")
    playerinfo = playerpage.find(id="main-container")
    if playerinfo is None:
        return None
    try:
        allinfo = playerinfo.find(string="Full Name").find_parent().find_parent().find_parent()
    except AttributeError:
        # page layout didn't contain the expected "Full Name" block
        return None
    return allinfo.text


def _classify(info_text):
    """Extract batting/bowling/umpire style fields from a profile block's text."""
    update = {}
    if "Batting Style" in info_text:
        if "Right hand Bat" in info_text:
            update["Batting"] = "Right hand"
        if "Left hand Bat" in info_text:
            update["Batting"] = "Left hand"

    if "Bowling Style" in info_text:
        if ("Right arm Fast" in info_text or "Right arm Fast medium" in info_text or "Right arm Medium" in info_text):
            update["Bowling"] = "Right arm pace"
        if ("Left arm Fast" in info_text or "Left arm Fast medium" in info_text or "Left arm Medium" in info_text):
            update["Bowling"] = "Left arm pace"
        if "Offbreak" in info_text:
            update["Bowling"] = "Right arm off break"
        if "Legbreak" in info_text:
            update["Bowling"] = "Right arm leg break"
        if "Slow Left arm Orthodox" in info_text:
            update["Bowling"] = "Left arm orthodox"
        if ("Left arm Wrist spin" in info_text or "Left-arm googly" in info_text):
            update["Bowling"] = "Left arm wrist spin"

    if "Umpire" in info_text:
        update["Umpire"] = "Yes"
    return update


def _merge_update(playerindex, playername, update):
    """Merge an update into the index on the main thread; only fill fields still unset."""
    if not update:
        return
    entry = playerindex.setdefault(playername, {"Batting": None, "Bowling": None, "Umpire": None})
    for field, value in update.items():
        if field == "Umpire":
            if entry.get(field) is None or entry.get(field) == "No":
                entry[field] = value
        elif entry.get(field) is None:
            entry[field] = value


def index(playerdatabase, playerindexfile=None):
    """Build (or refresh) the player index used by ``cricketstats.search``.

    Reads a players CSV (``playerdatabase``) with at least ``name`` and
    ``key_cricinfo`` columns, fetches the ESPNcricinfo profile page for every
    player whose batting/bowling style is not yet known (threaded fetch),
    classifies their batting and bowling style, and writes the merged index to
    ``playerindex.json`` (or ``playerindexfile``). Existing entries are
    preserved: only fields that are still unset are filled in.
    """
    # Defined unconditionally so the finally block can always reference it,
    # regardless of which file path was requested.
    currentdir = os.path.dirname(os.path.abspath(__file__))
    outputfile = f"{currentdir}/playerindex.json" if playerindexfile is None else playerindexfile

    if os.path.exists(outputfile):
        with open(outputfile) as indexfile:
            playerindex = json.load(indexfile)
    else:
        playerindex = {}

    # Index by name once so per-player lookups are O(1) instead of a full
    # column scan; keep first occurrence of each name (original semantics).
    playerlist = pd.read_csv(playerdatabase).drop_duplicates("name").set_index("name")

    # Collect the players that still need fetching, up front
    todo = []
    for eachplayer in playerlist.index:
        entry = playerindex.get(eachplayer)
        if entry is not None and entry.get("Batting") is not None and entry.get("Bowling") is not None:
            continue
        key = playerlist.at[eachplayer, "key_cricinfo"]
        if pd.isna(key):
            continue
        todo.append((eachplayer, math.floor(key)))

    print(f"{len(todo)} player(s) to fetch")
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    try:
        if todo:
            with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(todo))) as executor:
                futures = {
                    executor.submit(_fetch_player_text, session, name, playerid): name
                    for name, playerid in todo
                }
                for future in as_completed(futures):
                    playername = futures[future]
                    info_text = future.result()
                    if info_text is None:
                        continue
                    # Mutate the index dict only on the main thread: no locks needed
                    _merge_update(playerindex, playername, _classify(info_text))
    finally:
        session.close()
        with open(outputfile, "w") as file:
            file.write(json.dumps(playerindex))