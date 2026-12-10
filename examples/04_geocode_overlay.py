"""Geocode leftovers and overlay on your own boundary polygons (needs bakuwil[geo])."""

import bakuwil as rm
from bakuwil.geocode import GeocodeMatcher, NominatimGeocoder

ref = rm.Reference("data/districts.parquet", name_col="district_name", code_col="district_code")
data = rm.read_table("data/places.xlsx")

geo = GeocodeMatcher(
    NominatimGeocoder(user_agent="my-project/1.0 (contact@example.org)", country_codes="id"),
    boundaries="data/villages.gpkg",      # your own polygons: shp / zip / gpkg / geojson / parquet
    boundary_code_col="village_code",
    code_transform=7,                     # village code prefix -> district code
    query_template="{place}, Indonesia",
    cache="cache/geocode.sqlite",         # resumable; re-runs only fetch new queries
)

pipe = (rm.Pipeline(reference=ref, column="place", output="output/04_geocode")
        .add(rm.ExactMatcher())
        .add(rm.FuzzyMatcher(threshold=92))
        .add(geo, name="geocode"))
res = pipe.run(data)
print(res.report.funnel())
