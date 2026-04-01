"""
optimizer.py — Garbage AI System
Reads status_log.csv, finds FULL bins, and computes the optimal
collection route using the Nearest Neighbor (greedy TSP) algorithm.

Usage:
    python src/optimizer.py
"""

import math
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT           = Path(__file__).resolve().parent.parent
LOG_FILE       = ROOT / "status_log.csv"
ROUTE_OUT      = ROOT / "data" / "route_of_the_day.txt"
LOCATIONS_FILE = ROOT / "data" / "locations.json"

# ── Depot (home base) ──────────────────────────────────────────────────────────
DEPOT = {"name": "Depot (Home Base)", "x": 0.0, "y": 0.0}


def load_locations() -> dict:
    """Return {name: (x, y)} from data/locations.json (admin-editable)."""
    if LOCATIONS_FILE.exists():
        data = json.loads(LOCATIONS_FILE.read_text(encoding="utf-8"))
        return {k: (v["x"], v["y"]) for k, v in data.get("locations", {}).items()}
    # Fallback defaults
    return {
        "Main Street":       (1.2, 3.4),
        "Park Avenue":       (4.5, 1.8),
        "Central Market":    (2.7, 5.1),
        "Bus Depot Road":    (6.0, 3.0),
        "Lake View Corner":  (3.3, 7.2),
        "Green Park":        (7.5, 5.5),
        "Old City Gate":     (0.8, 8.0),
        "School Zone":       (5.2, 0.5),
    }


def euclidean(a: dict, b: dict) -> float:
    """Euclidean distance between two points (dicts with 'x','y')."""
    return math.sqrt((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2)


def nearest_neighbor_tsp(points: list[dict]) -> tuple[list[dict], float]:
    """
    Greedy Nearest-Neighbor TSP starting at the depot.
    Returns (ordered_stops, total_distance_km).
    """
    unvisited  = points.copy()
    route      = [DEPOT]
    total_dist = 0.0

    while unvisited:
        current = route[-1]
        nearest = min(unvisited, key=lambda p: euclidean(current, p))
        total_dist += euclidean(current, nearest)
        route.append(nearest)
        unvisited.remove(nearest)

    # Return to depot
    total_dist += euclidean(route[-1], DEPOT)
    route.append(DEPOT)

    return route, round(total_dist, 2)


def load_full_bins() -> list[dict]:
    """
    Parse status_log.csv and extract the latest status for each location.
    Return a list of FULL locations with their coordinates.
    """
    if not LOG_FILE.exists():
        print(f"[!] status_log.csv not found at {LOG_FILE}")
        print("    Run detection.py first to generate the log.")
        return []

    df = pd.read_csv(LOG_FILE)
    if df.empty:
        print("[!] status_log.csv is empty.")
        return []

    # Take latest record per location
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    latest = df.sort_values("timestamp").groupby("location").last().reset_index()

    full_bins = latest[latest["bin_status"] == "FULL"]

    points = []
    loc_coords = load_locations()            # ← loads from locations.json
    for _, row in full_bins.iterrows():
        loc = row["location"]
        if loc in loc_coords:
            x, y = loc_coords[loc]
            points.append({
                "name":       loc,
                "x":          x,
                "y":          y,
                "fill_score": row["fill_score"],
                "priority":   row["collection_priority"],
            })

    return points


def generate_route() -> dict:
    """
    Main entry-point.  Returns a result dict with:
      route, total_distance, full_bins, all_latest
    """
    if not LOG_FILE.exists():
        return {"error": "status_log.csv not found. Run detection.py first."}

    df = pd.read_csv(LOG_FILE)
    if df.empty:
        return {"error": "No data in status_log.csv yet."}

    # Latest status per location
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    latest = df.sort_values("timestamp").groupby("location").last().reset_index()

    full_points = load_full_bins()

    if not full_points:
        return {
            "route":          [DEPOT, DEPOT],
            "total_distance": 0.0,
            "full_bins":      [],
            "all_latest":     latest,
            "message":        "No FULL bins detected — no collection needed today!",
        }

    route, dist = nearest_neighbor_tsp(full_points)

    # Persist route to file
    ROUTE_OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"=== Garbage Collection Route — {datetime.now().strftime('%Y-%m-%d')} ===\n",
        f"Total FULL bins : {len(full_points)}",
        f"Estimated distance : {dist} km\n",
    ]
    for i, stop in enumerate(route):
        marker = "🏠" if stop["name"] == DEPOT["name"] else f"#{i}"
        lines.append(f"  {marker}  {stop['name']}")

    with open(ROUTE_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return {
        "route":          route,
        "total_distance": dist,
        "full_bins":      full_points,
        "all_latest":     latest,
    }


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = generate_route()

    if "error" in result:
        print(f"[!] {result['error']}")
    else:
        print("\n" + "=" * 50)
        print(f"  Optimized Collection Route")
        print("=" * 50)
        for i, stop in enumerate(result["route"]):
            label = "START/END" if stop["name"] == DEPOT["name"] else f"Stop {i}"
            print(f"  {label:12s} →  {stop['name']}")
        print(f"\n  Total distance : ~{result['total_distance']} km")
        print(f"  Route saved    →  {ROUTE_OUT}")
