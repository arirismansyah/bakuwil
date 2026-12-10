"""Fetch the public BPS <-> Kemendagri bridging table and use it as a reference."""

import bakuwil as rm

bps = rm.BPSKodeRelasi(periode_bps="2025_1", periode_dagri="2025")
print(bps.periods())

# one province, district level, with parent columns; cached under ~/.cache/bakuwil/bps
kec = bps.fetch("kec", parents="11")
rm.write_table(kec, "output/bps_kec_aceh.parquet")
print(kec.head())

ref = bps.to_reference("kec", parents="11")      # BPS names + Kemendagri names as aliases
places = rm.read_table("data/places.csv")         # your data
res = rm.FuzzyMatcher("token_set_ratio", threshold=92).match(places, "kecamatan", ref)
res.save("output/03_bps", formats=["xlsx"], reports=["html"])
