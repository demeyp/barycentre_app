# Where do we meet? (Streamlit)

## Run locally
    pip install -r requirements.txt
    streamlit run app.py
Then open the URL on your phone (same Wi-Fi) e.g. http://<laptop-ip>:8501

## Data (build once on your laptop with your existing scripts)
Copy these two files, produced by `create_gtfs_graph`, into `data/`:
- `data/metro_graph.pickle`
- `data/valid_stops.csv`

(`data/` currently contains a tiny *fake* graph for testing; replace it.)
Optional: put your `config.yaml` next to `app.py` – its `walking_speed_kmh`,
`objective_function`, `obj_weights`, `bonus_found_bar_percent` become the UI defaults.

## Deploy (free)
Push the folder (including the two data files, ~3 MB) to GitHub, then
- Streamlit Community Cloud: New app -> pick repo -> main file `app.py`, or
- Hugging Face Spaces (Streamlit SDK).
The server never needs geopandas / GTFS: bar density is already baked into the graph.
