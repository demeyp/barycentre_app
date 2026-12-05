import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import core

st.set_page_config(page_title="Where do we meet?", page_icon="🚇", layout="centered")


@st.cache_resource(show_spinner="Loading transit graph…")
def get_graph():
    return core.load_graph()


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24 * 30)
def cached_geocode(address):
    return core.geocode(address)


def resolve(table, what):
    """Rows of (name, location text) -> {name: (lat, lon)}, plus error list."""
    out, errors = {}, []
    for _, row in table.iterrows():
        name = str(row.get("Name") or "").strip()
        loc = str(row.get("Location") or "").strip()
        if not name and not loc:
            continue
        if not name or not loc:
            errors.append(f"{what}: each row needs both a name and a location.")
            continue
        if name in out:
            errors.append(f"{what}: duplicate name '{name}'.")
            continue
        coords = core.parse_coordinates(loc)
        if coords is None:
            try:
                coords = cached_geocode(loc)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{what} '{name}': could not locate “{loc}” ({e}).")
                continue
        if not core.in_idf(*coords):
            errors.append(
                f"{what} '{name}': {coords[0]:.4f}, {coords[1]:.4f} is "
                "outside Île-de-France. Lat/lon swapped?"
            )
            continue
        out[name] = coords
    return out, errors


def colour(frac):
    """0 -> green, 0.5 -> yellow, 1 -> red."""
    frac = min(max(frac, 0.0), 1.0)
    r, g = (int(510 * frac), 200) if frac < 0.5 else (255, int(200 * (2 - 2 * frac)))
    return f"#{min(r, 255):02x}{g:02x}20"


PALETTE = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#bcbd22",
    "#7f7f7f",
]

G_base, stops = get_graph()
config = core.load_config()


def gradient_layer(
    scored,
    bounds_pts,
    grid=config["grid_resolution"],
    power=config["power_interpolation"],
    fade_km=config["fade_km"],
):
    """Smooth colour surface (inverse-distance weighting) over the stops' scores.
    Transparent where no stop is nearby, so empty areas stay uncoloured."""
    import numpy as np

    lats = np.array([p["lat"] for p in scored])
    lons = np.array([p["lon"] for p in scored])
    vals = np.array([p["value"] for p in scored])
    vmin = vals.min()
    vmax = min(1.3 * vmin, vals.max())
    vals = np.clip(vals, vmin, vmax)

    lat0 = np.mean([p[0] for p in bounds_pts])
    kx = 111.0 * np.cos(np.radians(lat0))
    ky = 111.0
    margin = 0.02  # ~2 km
    s, n = (
        min(p[0] for p in bounds_pts) - margin,
        max(p[0] for p in bounds_pts) + margin,
    )
    w, e = (
        min(p[1] for p in bounds_pts) - margin * 1.5,
        max(p[1] for p in bounds_pts) + margin * 1.5,
    )
    glat, glon = np.meshgrid(
        np.linspace(n, s, grid), np.linspace(w, e, grid), indexing="ij"
    )
    gx, gy = glon.ravel() * kx, glat.ravel() * ky
    px, py = lons * kx, lats * ky

    out = np.zeros(gx.shape)
    dmin = np.zeros(gx.shape)
    for i in range(0, len(gx), 2000):  # chunked: low memory
        d = np.hypot(
            gx[i : i + 2000, None] - px[None], gy[i : i + 2000, None] - py[None]
        )
        wgt = 1.0 / np.maximum(d, 0.05) ** power
        out[i : i + 2000] = (wgt * vals).sum(1) / wgt.sum(1)
        dmin[i : i + 2000] = d.min(1)

    frac = (out - vmin) / max(vmax - vmin, 1e-9)
    rgba = np.array(
        [
            [int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)]
            for c in (colour(f) for f in np.linspace(0, 1, 256))
        ],
        dtype=float,
    )
    img = np.zeros((grid * grid, 4))
    img[:, :3] = rgba[(np.clip(frac, 0, 1) * 255).astype(int)] / 255
    img[:, 3] = (20 * (1 - np.clip(frac, 0, 1))) * np.clip(
        1 - (dmin - fade_km) / fade_km, 0, 1
    )
    return folium.raster_layers.ImageOverlay(
        (img.reshape(grid, grid, 4) * 255)
        .round()
        .astype(np.uint8),  # <- uint8 = no rescaling
        bounds=[[s, w], [n, e]],
        mercator_project=True,
        opacity=1.0,
        zindex=1,
    )


def build_map(res):
    lat, lon = res["best_coords"]
    m = folium.Map(
        location=[lat, lon], zoom_start=13, tiles="OpenStreetMap", control_scale=True
    )

    pts = [res["best_coords"], *res["people"].values()]
    gradient_layer(res["scored"], pts).add_to(m)

    scored = res["scored"][:300]
    vmin = scored[0]["value"]
    vmax = min(1.3 * vmin, scored[-1]["value"])
    for p in scored:
        frac = 0 if vmax <= vmin else (min(p["value"], vmax) - vmin) / (vmax - vmin)
        folium.CircleMarker(
            [p["lat"], p["lon"]],
            radius=5,
            weight=0.5,
            color="black",
            fill=True,
            fill_color=colour(frac),
            fill_opacity=0.8,
            tooltip=f"{p['name']} · score {p['value']:.1f}",
        ).add_to(m)

    for i, (name, r) in enumerate(res["routes"].items()):
        col = PALETTE[i % len(PALETTE)]
        for leg in r["legs"]:
            folium.PolyLine(
                leg["coords"],
                color=col,
                weight=4,
                opacity=0.9,
                dash_array=None if leg["mode"] == "transit" else "6 8",
            ).add_to(m)
        plat, plon = res["people"][name]
        folium.Marker(
            [plat, plon],
            tooltip=name,
            icon=folium.Icon(color="black", icon="user", prefix="fa"),
        ).add_to(m)

    folium.Marker(
        [lat, lon],
        tooltip=f"Meet here: {res['best_name']}",
        icon=folium.Icon(color="red", icon="star", prefix="fa"),
    ).add_to(m)

    m.fit_bounds(
        [
            [min(p[0] for p in pts), min(p[1] for p in pts)],
            [max(p[0] for p in pts), max(p[1] for p in pts)],
        ],
        padding=(30, 30),
    )
    return m


MODE_ICON = {"transit": "🚇", "walk": "🚶", "transfer": "🔁"}

# ------------------------------------------------------------------ UI
st.title("🚇 Where do we meet?")
st.caption(
    "Enter where everyone is. I’ll find the stop (or bar) that is fairest "
    "for all by metro / RER / tram / walking."
)


with st.form("inputs"):
    st.subheader("Who’s coming?")
    st.caption(
        "Location = coordinates like `48.8566, 2.3522` (paste from Google Maps "
        "→ long-press → coordinates) or a street address."
    )
    people_df = st.data_editor(
        pd.DataFrame({"Name": ["", ""], "Location": ["", ""]}),
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        key="people_editor",
    )

    with st.expander("Candidate bars / venues (optional)"):
        st.caption("Extra meeting spots that aren’t metro stops.")
        venues_df = st.data_editor(
            pd.DataFrame({"Name": [""], "Location": [""]}),
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            key="venues_editor",
        )

    with st.expander("Settings"):
        objective = st.selectbox(
            "Optimise for",
            list(core.OBJECTIVES),
            index=list(core.OBJECTIVES).index(config["objective_function"]),
            format_func=core.OBJECTIVES.get,
        )
        speed = st.slider(
            "Walking speed (km/h)", 3.0, 7.0, float(config["walking_speed_kmh"]), 0.5
        )
        w = config["obj_weights"]
        st.caption("Weights (only used by the custom mix)")
        w_mean = st.number_input("Average time", value=float(w["mean"]), step=0.1)
        w_dev = st.number_input("Spread", value=float(w["deviation"]), step=0.1)
        w_bar = st.number_input("Bar density", value=float(w["bar_density"]), step=1.0)

    go = st.form_submit_button(
        "Find the meeting point", type="primary", width="stretch"
    )

if go:
    people, err1 = resolve(people_df, "Person")
    venues, err2 = resolve(venues_df, "Venue")
    errors = err1 + err2
    clash = set(people) & set(venues)
    if clash:
        errors.append(f"A person and a venue share a name: {', '.join(sorted(clash))}.")
    if len(people) < 2 and not errors:
        errors.append("Add at least two people.")
    if errors:
        st.session_state.pop("result", None)
        for e in errors:
            st.error(e)
    else:
        cfg = {
            **config,
            "objective_function": objective,
            "walking_speed_kmh": speed,
            "obj_weights": {"mean": w_mean, "deviation": w_dev, "bar_density": w_bar},
        }
        try:
            with st.spinner("Crunching routes…"):
                st.session_state["result"] = {
                    "data": core.solve(G_base, stops, people, venues, cfg),
                    "objective_name": core.OBJECTIVES[objective],
                }
        except Exception as e:  # noqa: BLE001
            st.session_state.pop("result", None)
            st.error(str(e))

if "result" in st.session_state:
    res = st.session_state["result"]["data"]
    st.divider()
    st.subheader(f"📍 {res['best_name']}")
    st.caption(
        f"{st.session_state['result']['objective_name']}: " f"{res['objective']:.1f}"
    )

    st.dataframe(
        pd.DataFrame(
            {
                "Person": list(res["breakdown"]),
                "Travel time (min)": [round(v) for v in res["breakdown"].values()],
            }
        ),
        hide_index=True,
        width="stretch",
    )

    # returned_objects=[] -> map pan/zoom doesn't rerun the script
    st_folium(build_map(res), height=450, use_container_width=True, returned_objects=[])
    st.caption(
        "Dots: candidate meeting spots (green = best). Solid lines: transit, "
        "dashed: walking."
    )

    st.subheader("Routes")
    for name, r in res["routes"].items():
        with st.expander(f"{name} — {r['minutes']:.0f} min"):
            for leg in r["legs"]:
                line = f" {leg['line']}" if leg["line"] else ""
                st.markdown(
                    f"{MODE_ICON.get(leg['mode'], '•')} **{leg['mode']}{line}** · "
                    f"{leg['from_name']} → {leg['to_name']} · {leg['minutes']:.0f} min"
                )

    st.subheader("Runner-ups")
    top = res["scored"][:6]
    st.dataframe(
        pd.DataFrame(
            {
                "Spot": [p["name"] for p in top],
                "Score": [round(p["value"], 1) for p in top],
            }
        ),
        hide_index=True,
        width="stretch",
    )
