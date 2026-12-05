import polars as pl


def id_to_name(node_id, stops_df):
    if node_id.removesuffix("_surface") in stops_df["stop_id"]:
        return (
            stops_df.filter(pl.col("stop_id") == node_id.removesuffix("_surface"))
            .select(pl.col("stop_name"))
            .item()
        )
    else:
        return node_id
