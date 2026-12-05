import networkx as nx
import numpy as np
from utils.compute_distance import fast_distance_km


def add_person_node(G, person_id, lat, lon, stations, speed, venues):
    """Adds a simple node to the main G graph

    Args:
        G (nx.DiGraph): _description_
        person_id (_type_): _description_
        lat (_type_): _description_
        lon (_type_): _description_
        stations (_type_): _description_
        speed (_type_): _description_

    Returns:
        _type_: _description_
    """
    G.add_node(person_id, lat=lat, lon=lon)

    for sid, s_coords in (stations | venues).items():
        # d_km = geodesic((lat, lon), s_coords).km
        d_km = fast_distance_km((lat, lon), s_coords)
        walking_time = d_km / speed * 60
        if sid.startswith("IDFM"):
            G.add_edge(person_id, sid + "_surface", weight=walking_time, mode="walk")
            G.add_edge(sid + "_surface", person_id, weight=walking_time, mode="walk")
        else:
            G.add_edge(person_id, sid, weight=walking_time, mode="walk")
            G.add_edge(sid, person_id, weight=walking_time, mode="walk")

    return G


def add_venue_node(G, venue_id, lat, lon, stations, config):
    """Adds a simple node to the main G graph

    Args:
        G (nx.DiGraph): _description_
        venue_id (str): _description_
        lat (float): _description_
        lon (float): _description_
        stations (pd.DataFrame): _description_
        config (dict): _description_

    Returns:
        G (nx.DiGraph): _description_
    """
    speed = config["walking_speed_kmh"]
    G.add_node(
        venue_id,
        lat=lat,
        lon=lon,
        name=venue_id,
        bar_density=1 + config["bonus_found_bar_percent"],
    )
    # If you change this value, make sure to change the value for 1.5 - bar_density in find_best_meeting_point

    for sid, s_coords in stations.items():
        # d_km = geodesic((lat, lon), s_coords).km
        d_km = fast_distance_km((lat, lon), s_coords)
        walking_time = d_km / speed * 60
        if sid.startswith("IDFM"):
            G.add_edge(venue_id, sid + "_surface", weight=walking_time, mode="walk")
            G.add_edge(sid + "_surface", venue_id, weight=walking_time, mode="walk")
        else:
            G.add_edge(venue_id, sid, weight=walking_time, mode="walk")
            G.add_edge(sid, venue_id, weight=walking_time, mode="walk")

    return G


def find_best_meeting_point(G, people_ids, candidate_nodes, config):
    people_ids = list(people_ids)
    candidate_nodes = list(candidate_nodes)
    candidate_nodes = [
        node + "_surface" for node in candidate_nodes if ("IDFM:" in node)
    ] + [
        node for node in candidate_nodes if "IDFM:" not in node
    ]  # Meet people at surface !

    n_people = len(people_ids)
    n_candidates = len(candidate_nodes)

    # ---- Distance matrix: shape (people, candidates) ----
    D = np.full((n_people, n_candidates), np.inf)

    # ---- Compute shortest paths (loop only on people) ----
    for i, pid in enumerate(people_ids):
        lengths = nx.single_source_dijkstra_path_length(G, pid)

        for j, node in enumerate(candidate_nodes):
            if node in lengths:
                D[i, j] = lengths[node]

    # ---- Mask unreachable candidates ----
    reachable = ~np.isinf(D).any(axis=0)

    if not reachable.any():
        return None, float("inf"), {}, {}

    D_valid = D[:, reachable]
    valid_nodes = np.array(candidate_nodes)[reachable]

    # ---- Vectorized objective computation ----
    if config["objective_function"] == "mean":
        objectives = D_valid.mean(axis=0)

    elif config["objective_function"] == "max":
        objectives = D_valid.max(axis=0)

    elif config["objective_function"] == "deviation":
        objectives = D_valid.std(axis=0)

    elif config["objective_function"] == "functional":
        w = config["obj_weights"]

        mean_term = D_valid.mean(axis=0)
        std_term = D_valid.std(axis=0)

        # ---- Bar density term (higher is better) ----
        bar_density = np.array(
            [G.nodes[node].get("bar_density", 0.5) for node in valid_nodes]
        )

        objectives = (
            w["mean"] * mean_term
            + w["deviation"] * std_term
            + w["bar_density"] * (1 + config["bonus_found_bar_percent"] - bar_density)
            # The more bars, the faster it is to find a table
            # bar density is between 0 and 1 for stations/additional stops, and 1.5 for venues (no need to look for anything in that case)
        )

    else:
        raise ValueError(f"Unknown objective function: {config['objective_function']}")

    # ---- Select best candidate ----
    best_idx = np.argmin(objectives)
    best_node = valid_nodes[best_idx]
    best_objective = objectives[best_idx]
    best_breakdown = dict(zip(people_ids, D_valid[:, best_idx]))

    # ---- Build total_distances dict (for heatmap etc.) ----
    total_distances = {
        node.removesuffix("_surface"): obj for node, obj in zip(valid_nodes, objectives)
    }

    return best_node, best_objective, best_breakdown, total_distances
