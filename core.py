"""Core logic for the meeting-point app (no Streamlit imports here).

Loads the pre-built transit graph, adds people / venues to a *copy* of it,
finds the best meeting point and returns everything the UI needs.
"""

import pickle
import re
from pathlib import Path

import networkx as nx
import polars as pl
import yaml

from utils.compute_barycentre import (
    add_person_node,
    add_venue_node,
    find_best_meeting_point,
)

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"

DEFAULT_CONFIG = {
    "walking_speed_kmh": 5.0,
    "objective_function": "mean",  # mean | max | deviation | functional
    "obj_weights": {"mean": 1.0, "deviation": 0.5, "bar_density": 10.0},
    "bonus_found_bar_percent": 0.5,
}

OBJECTIVES = {
    "mean": "Average travel time",
    "max": "Longest individual travel time",
    "deviation": "Fairness (spread between people)",
    "functional": "Custom mix (average + spread + bar density)",
}

# Rough bounding box of Ile-de-France, to catch typos in coordinates
IDF_BOUNDS = (48.1, 49.3, 1.4, 3.6)  # lat_min, lat_max, lon_min, lon_max


def load_config():
    """Defaults, overridden by config.yaml if one sits next to app.py."""
    config = {**DEFAULT_CONFIG, "obj_weights": dict(DEFAULT_CONFIG["obj_weights"])}
    path = APP_DIR / "config.yaml"
    if path.is_file():
        with open(path, "rt", encoding="utf8") as f:
            user = yaml.safe_load(f) or {}
        for key, val in user.items():
            if key == "obj_weights" and isinstance(val, dict):
                config["obj_weights"].update(val)
            else:
                config[key] = val
    return config


def load_graph():
    """Load the pre-computed graph and stops (built once on your laptop)."""
    with open(DATA_DIR / "metro_graph.pickle", "rb") as f:  # your own file
        G = pickle.load(f)
    stops = pl.read_csv(DATA_DIR / "valid_stops.csv")
    return G, stops


_COORD_RE = re.compile(
    r"^\s*\(?\s*(-?\d+(?:\.\d+)?)\s*(?:,|;|\s)\s*(-?\d+(?:\.\d+)?)\s*\)?\s*$"
)


def parse_coordinates(text):
    """'48.8566, 2.3522' -> (48.8566, 2.3522); anything else -> None."""
    m = _COORD_RE.match(text or "")
    if not m:
        return None
    lat, lon = float(m.group(1)), float(m.group(2))
    if abs(lat) > 90 or abs(lon) > 180:
        return None
    return lat, lon


def in_idf(lat, lon):
    return IDF_BOUNDS[0] <= lat <= IDF_BOUNDS[1] and IDF_BOUNDS[2] <= lon <= IDF_BOUNDS[3]


def geocode(address):
    """Nominatim lookup. Raises ValueError if not found."""
    from geopy.geocoders import Nominatim

    loc = Nominatim(user_agent="paris-meeting-point-app", timeout=10).geocode(
        address, viewbox=[(49.3, 1.4), (48.1, 3.6)], bounded=False
    )
    if loc is None:
        raise ValueError(f"Address not found: {address}")
    return loc.latitude, loc.longitude


def _merge_steps(G, path):
    """Turn a node path into readable legs (consecutive same mode+line merged)."""
    legs = []
    pending = 0.0  # station entry/exit time, folded into the neighbouring leg
    for u, v in zip(path[:-1], path[1:]):
        e = G[u][v]
        mode, line, t = e.get("mode", "walk"), e.get("line", ""), e["weight"]
        if mode in ("ticket_to_train", "train_to_exit"):
            if legs:
                legs[-1]["minutes"] += t
            else:
                pending += t
            continue
        t += pending
        pending = 0.0
        if legs and legs[-1]["mode"] == mode and legs[-1]["line"] == line:
            legs[-1]["to"] = v
            legs[-1]["minutes"] += t
            legs[-1]["nodes"].append(v)
        else:
            legs.append(
                {"from": u, "to": v, "mode": mode, "line": line, "minutes": t,
                 "nodes": [u, v]}
            )
    return legs


def _label(G, node):
    return G.nodes[node].get("name", node)


def solve(G_base, stops, people, venues, config):
    """
    people: {name: (lat, lon)}   venues: {name: (lat, lon)}
    Returns a dict with the best point, per-person routes and map data.
    """
    G = G_base.copy()  # never mutate the shared cached graph

    stations = dict(
        zip(stops["stop_id"], zip(stops["stop_lat"], stops["stop_lon"]))
    )
    for name, (lat, lon) in venues.items():
        add_venue_node(G, name, lat, lon, stations, config)
    for name, (lat, lon) in people.items():
        add_person_node(
            G, name, lat, lon, stations, speed=config["walking_speed_kmh"], venues=venues
        )

    best_node, best_obj, breakdown, total = find_best_meeting_point(
        G,
        people_ids=list(people),
        candidate_nodes=list(stations) + list(venues),
        config=config,
    )
    if best_node is None:
        raise RuntimeError(
            "No meeting point is reachable by everyone. Check the coordinates."
        )

    # Routes
    routes = {}
    for name in people:
        path = nx.shortest_path(G, name, best_node, weight="weight")
        routes[name] = {
            "minutes": breakdown[name],
            "legs": [
                {**leg, "from_name": _label(G, leg["from"]),
                 "to_name": _label(G, leg["to"]),
                 "coords": [(G.nodes[n]["lat"], G.nodes[n]["lon"]) for n in leg["nodes"]]}
                for leg in _merge_steps(G, path)
            ],
        }

    # Scored points for the map
    coords = {**stations, **venues}
    scored = []
    for sid, val in total.items():
        if sid in coords:
            node = sid + "_surface" if sid in stations and sid.startswith("IDFM") else sid
            scored.append(
                {"id": sid, "name": G.nodes[node].get("name", sid) if node in G else sid,
                 "lat": coords[sid][0], "lon": coords[sid][1], "value": float(val)}
            )
    scored.sort(key=lambda r: r["value"])

    return {
        "best_name": _label(G, best_node),
        "best_coords": (G.nodes[best_node]["lat"], G.nodes[best_node]["lon"]),
        "objective": float(best_obj),
        "breakdown": {k: float(v) for k, v in breakdown.items()},
        "routes": routes,
        "scored": scored,
        "people": dict(people),
        "venues": dict(venues),
    }
