"""Coordinates -> region: offline with your polygons, or via a provider (needs bakuwil[geo]).

PointMatcher also checks what each record declares against where its coordinates fall.
"""

import bakuwil as bw
from bakuwil.geocode import NominatimGeocoder, PointMatcher, ReverseGeocodeMatcher

ref_kec = bw.Reference("data/districts.parquet", name_col="nama_kec", code_col="kode_kec",
                       normalizer="id_admin")
df = bw.read_table("data/survey_points.csv")      # columns: latitude, longitude, kode_kab_isian, ...

# 1) offline: GPS -> your village polygons -> district; check the declared regency code
point = PointMatcher(
    boundaries="data/villages.gpkg", boundary_code_col="kode_desa",
    lat_col="latitude", lon_col="longitude",
    code_transform=7, snap_distance=200,
    validate={"kode_kab_isian": "kode_kab"},
)

# 2) online fallback for points outside the polygons: address from Nominatim -> fuzzy match
reverse = ReverseGeocodeMatcher(
    NominatimGeocoder(user_agent="my-project/1.0 (contact@example.org)", reverse_zoom=14),
    lat_col="latitude", lon_col="longitude",
    fields=["city_district", "suburb"],
    matcher=bw.FuzzyMatcher("token_set_ratio", threshold=90, block_on={"rev_city": "nama_kab"}),
    cache="cache/reverse.sqlite",
)

res = (bw.Pipeline(reference=ref_kec, output={"dir": "output/06_reverse", "formats": ["csv", "xlsx"],
                                              "reports": ["html"]})
       .add(point, name="gps_polygon")
       .add(reverse, name="gps_reverse")
       .run(df))

print(res.report.funnel())
print(res.step("gps_polygon").extra["validation"])
