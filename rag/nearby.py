from __future__ import annotations

import json
from difflib import get_close_matches


def _load_area_graph():
    # Reuse your existing file
    try:
        with open("data/nearby_areas.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        # Fallback (empty graph)
        return {}


AREA_GRAPH = _load_area_graph()


def expand_locations(city: str | None, location: str):
    """
    Returns [location] + nearby areas (city-specific) from `data/nearby_areas.json`.
    """
    if not location:
        return []

    city_key = (city or "").strip().lower()
    loc_key = location.strip().lower()

    out = [loc_key]
    if city_key and city_key in AREA_GRAPH:
        city_map = AREA_GRAPH[city_key]

        # Small typo tolerance (e.g. "kajar" -> "karjat")
        if loc_key not in city_map and city_map:
            match = get_close_matches(loc_key, list(city_map.keys()), n=1, cutoff=0.82)
            if match:
                loc_key = match[0]
                out = [loc_key]

        out.extend(city_map.get(loc_key, []))

    # unique, stable-ish
    seen = set()
    uniq = []
    for x in out:
        if x not in seen:
            uniq.append(x)
            seen.add(x)
    return uniq

