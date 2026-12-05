import math


def fast_distance_km(c1, c2):
    """
    Fast distance approximation in meters.
    Suitable for small distances (< ~5 km).
    """
    lat1, lon1 = c1
    lat2, lon2 = c2
    R = 6371  # Earth radius (km)

    lat1 = math.radians(lat1)
    lat2 = math.radians(lat2)
    dlat = lat2 - lat1
    dlon = math.radians(lon2 - lon1)

    x = dlon * math.cos((lat1 + lat2) / 2)
    y = dlat

    return R * math.sqrt(x * x + y * y)
