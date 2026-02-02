import json

with open("data/nearby_areas.json", "r") as f:
    AREA_GRAPH = json.load(f)


def expand_locations(city: str, location: str) -> list:
    city = city.lower()
    location = location.lower()

    locations = [location]

    if city in AREA_GRAPH:
        locations.extend(AREA_GRAPH[city].get(location, []))

    return list(set(locations))
