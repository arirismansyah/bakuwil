"""Geocoding providers. All return a list of hit dicts: ``{lat, lon, address, confidence, raw}``.

Public services have usage policies -- the defaults here respect them:

* Nominatim (nominatim.openstreetmap.org): max 1 request/second, a real ``user_agent``
  identifying your application is required, no heavy bulk use. Self-host for big jobs.
* Photon (photon.komoot.io): fair use; self-host for big jobs.
* Google: needs an API key and is billed per request.
"""

from __future__ import annotations

import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .._utils import RateLimiter, logger
from .cache import GeocodeCache

Hit = dict[str, Any]


class GeocoderAuthError(RuntimeError):
    """Credentials/permission problem: retrying other queries is pointless, so runs stop."""


def _session(retries: int = 3) -> requests.Session:
    s = requests.Session()
    retry = Retry(total=retries, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",), respect_retry_after_header=True)
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    return s


class BaseGeocoder:
    """Common behaviour: rate limiting, retries, caching, optional parallelism."""

    name = "base"
    #: cached results older than this are re-fetched (None = keep forever)
    cache_max_age_days: float | None = None

    def __init__(self, min_interval: float = 0.0, max_workers: int = 1, timeout: float = 15.0,
                 limit: int = 3, retries: int = 3, cache_max_age_days: float | None = None,
                 user_agent: str | None = None):
        if cache_max_age_days is not None:
            self.cache_max_age_days = cache_max_age_days
        self.limiter = RateLimiter(min_interval)
        self.max_workers = max(1, int(max_workers))
        self.timeout = timeout
        self.limit = int(limit)
        self.session = _session(retries)
        # some services (e.g. Photon) reject the default python-requests agent
        from .. import __version__

        self.session.headers["User-Agent"] = user_agent or f"bakuwil/{__version__} (+https://pypi.org/project/bakuwil/)"

    @property
    def cache_key(self) -> str:
        return self.name

    def _geocode(self, query: str) -> list[Hit]:
        raise NotImplementedError

    def geocode(self, query: str) -> list[Hit]:
        """Geocode one query (rate-limited, no cache)."""
        self.limiter.wait()
        return self._geocode(query)

    def _reverse(self, lat: float, lon: float) -> list[Hit]:
        raise NotImplementedError(f"{type(self).__name__} does not support reverse geocoding")

    def reverse(self, lat: float, lon: float) -> list[Hit]:
        """Reverse-geocode one point (rate-limited, no cache). Hits carry ``address`` (text)
        and ``components`` (dict of address parts, e.g. state / county / village)."""
        self.limiter.wait()
        return self._reverse(float(lat), float(lon))

    def geocode_many(self, queries: Iterable[str], cache: GeocodeCache | str | None = None,
                     show_progress: bool = True) -> dict[str, list[Hit] | None]:
        """Geocode distinct queries, using/filling ``cache``. Failed queries map to ``None``
        (not cached, so they are retried next run); empty results are cached as ``[]``."""
        keys = list(dict.fromkeys(q for q in queries if q))
        return self._many(keys, self.geocode, self.cache_key, cache, show_progress, "geocode")

    def reverse_many(self, points: Iterable[tuple[float, float]], cache: GeocodeCache | str | None = None,
                     show_progress: bool = True, precision: int = 6) -> dict[str, list[Hit] | None]:
        """Reverse-geocode distinct points. Keys are ``"lat,lon"`` rounded to ``precision``
        decimals (6 ~ 0.1 m); same caching/failure semantics as :meth:`geocode_many`."""
        from ._common import coord_key

        keys = list(dict.fromkeys(coord_key(la, lo, precision) for la, lo in points))

        def one(key: str) -> list[Hit]:
            la, lo = key.split(",")
            return self.reverse(float(la), float(lo))

        return self._many(keys, one, f"{self.cache_key}|reverse", cache, show_progress, "reverse")

    def _many(self, keys: list[str], fetch, ns: str, cache, show_progress: bool, label: str):
        cache = GeocodeCache.coerce(cache)
        out: dict[str, list[Hit] | None] = {}
        todo = []
        for k in keys:
            hit = cache.get(ns, k, max_age_days=self.cache_max_age_days)
            if hit is not None:
                out[k] = hit
            else:
                todo.append(k)
        logger.info("[%s:%s] %d keys, %d cached, %d to fetch", label, self.name, len(keys), len(keys) - len(todo), len(todo))

        def run(k: str):
            try:
                hits = fetch(k)
                cache.set(ns, k, hits)
                return k, hits
            except GeocoderAuthError:
                raise  # bad key / API not enabled: stop the whole run
            except NotImplementedError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep going, report per key
                logger.warning("[%s:%s] %r failed: %s", label, self.name, k, exc)
                return k, None

        bar = None
        if show_progress and todo:
            from tqdm.auto import tqdm

            bar = tqdm(total=len(todo), desc=f"{label}:{self.name}", unit="q")
        if self.max_workers == 1:
            for k in todo:
                key, v = run(k)
                out[key] = v
                if bar:
                    bar.update()
        else:
            with ThreadPoolExecutor(self.max_workers) as ex:
                for key, v in ex.map(run, todo):
                    out[key] = v
                    if bar:
                        bar.update()
        if bar:
            bar.close()
        return out

    def params(self) -> dict[str, Any]:
        return {"provider": self.name, "limit": self.limit, "min_interval": self.limiter.min_interval,
                "max_workers": self.max_workers}


class NominatimGeocoder(BaseGeocoder):
    """OpenStreetMap Nominatim (public or self-hosted).

    Parameters
    ----------
    user_agent : required by the public service's policy -- name your app (and a contact).
    url : search endpoint; point to your own instance for bulk work.
    country_codes : e.g. ``"id"`` or ``"id,my"``.
    """

    name = "nominatim"
    PUBLIC = "nominatim.openstreetmap.org"

    def __init__(self, user_agent: str, url: str = "https://nominatim.openstreetmap.org/search",
                 country_codes: str | None = None, language: str | None = None, email: str | None = None,
                 viewbox: str | None = None, bounded: bool = False, min_interval: float = 1.0,
                 max_workers: int = 1, reverse_url: str | None = None, reverse_zoom: int = 18, **kwargs: Any):
        if not user_agent or user_agent.lower() in ("custom-geocoder", "python-requests"):
            raise ValueError("Nominatim requires a user_agent that identifies your application.")
        if self.PUBLIC in url and (min_interval < 1.0 or max_workers > 1):
            warnings.warn("Public Nominatim allows at most 1 request/second from one client; "
                          "using min_interval=1.0, max_workers=1. Self-host Nominatim for bulk jobs.", stacklevel=2)
            min_interval, max_workers = 1.0, 1
        super().__init__(min_interval=min_interval, max_workers=max_workers, **kwargs)
        self.url = url
        base = url[: -len("/search")] if url.rstrip("/").endswith("/search") else url.rstrip("/")
        self.reverse_url = reverse_url or f"{base}/reverse"
        self.reverse_zoom = int(reverse_zoom)
        self.session.headers["User-Agent"] = user_agent
        self.params_extra = {k: v for k, v in {"countrycodes": country_codes, "accept-language": language,
                                               "email": email, "viewbox": viewbox,
                                               "bounded": 1 if bounded else None}.items() if v is not None}

    @property
    def cache_key(self) -> str:
        return f"nominatim|{self.url}|{sorted(self.params_extra.items())}"

    def _geocode(self, query: str) -> list[Hit]:
        r = self.session.get(self.url, params={"q": query, "format": "jsonv2", "limit": self.limit,
                                               "addressdetails": 1, **self.params_extra}, timeout=self.timeout)
        r.raise_for_status()
        return [{"lat": float(d["lat"]), "lon": float(d["lon"]), "address": d.get("display_name"),
                 "confidence": d.get("importance"), "type": d.get("type"), "class": d.get("category") or d.get("class")}
                for d in r.json()]

    def _reverse(self, lat: float, lon: float) -> list[Hit]:
        extra = {k: v for k, v in self.params_extra.items() if k in ("accept-language", "email")}
        r = self.session.get(self.reverse_url, params={"lat": lat, "lon": lon, "format": "jsonv2", "addressdetails": 1,
                                                       "zoom": self.reverse_zoom, **extra}, timeout=self.timeout)
        r.raise_for_status()
        d = r.json()
        if not d or "error" in d:
            return []
        return [{"lat": float(d["lat"]), "lon": float(d["lon"]), "address": d.get("display_name"),
                 "components": d.get("address") or {}, "type": d.get("type"),
                 "class": d.get("category") or d.get("class")}]


class PhotonGeocoder(BaseGeocoder):
    """Komoot Photon (public or self-hosted)."""

    name = "photon"

    def __init__(self, url: str = "https://photon.komoot.io/api", lang: str | None = None,
                 bbox: str | None = None, osm_tag: str | list[str] | None = None,
                 min_interval: float = 0.5, max_workers: int = 1, reverse_url: str | None = None, **kwargs: Any):
        super().__init__(min_interval=min_interval, max_workers=max_workers, **kwargs)
        self.url = url
        base = url.rstrip("/")
        self.reverse_url = reverse_url or (base[: -len("/api")] + "/reverse" if base.endswith("/api") else base + "/reverse")
        self.extra = {k: v for k, v in {"lang": lang, "bbox": bbox, "osm_tag": osm_tag}.items() if v is not None}

    @property
    def cache_key(self) -> str:
        return f"photon|{self.url}|{sorted((k, str(v)) for k, v in self.extra.items())}"

    _PARTS = ("name", "housenumber", "street", "locality", "district", "city", "county", "state",
              "postcode", "country", "countrycode")

    def _features(self, js: dict) -> list[Hit]:
        hits = []
        for f in js.get("features", []):
            lon, lat = f["geometry"]["coordinates"][:2]
            p = f.get("properties", {})
            addr = ", ".join(str(p[k]) for k in ("name", "street", "district", "city", "county", "state", "country") if p.get(k))
            hits.append({"lat": float(lat), "lon": float(lon), "address": addr, "confidence": None,
                         "components": {k: p[k] for k in self._PARTS if p.get(k)},
                         "type": p.get("osm_value"), "class": p.get("osm_key")})
        return hits

    def _geocode(self, query: str) -> list[Hit]:
        r = self.session.get(self.url, params={"q": query, "limit": self.limit, **self.extra}, timeout=self.timeout)
        r.raise_for_status()
        return self._features(r.json())

    def _reverse(self, lat: float, lon: float) -> list[Hit]:
        extra = {k: v for k, v in self.extra.items() if k == "lang"}
        r = self.session.get(self.reverse_url, params={"lat": lat, "lon": lon, "limit": 1, **extra}, timeout=self.timeout)
        r.raise_for_status()
        return self._features(r.json())


class GoogleGeocoder(BaseGeocoder):
    """Google Maps Geocoding API (needs an API key with the Geocoding API enabled; billed).

    Parameters
    ----------
    api_key : your key; defaults to the ``GOOGLE_MAPS_API_KEY`` environment variable so keys
        stay out of code and config files.
    region : ccTLD region bias, e.g. ``"id"``.
    components : component filter, e.g. ``"country:ID"`` (restricts results to Indonesia).
    bounds : viewport bias ``"south,west|north,east"``.
    language : result language, e.g. ``"id"``.
    min_interval / max_workers : client-side throttling (Google allows far more than Nominatim).
    cache_max_age_days : cached coordinates are re-fetched after this many days (default 30,
        in line with Google Maps Platform terms on temporary caching -- check your terms).
    quota_retries : retries with exponential backoff on ``OVER_QUERY_LIMIT`` / ``UNKNOWN_ERROR``.
    result_type : reverse geocoding only -- restrict results, e.g.
        ``"administrative_area_level_2"`` (regency level in Indonesia).
    """

    name = "google"
    cache_max_age_days = 30.0
    URL = "https://maps.googleapis.com/maps/api/geocode/json"
    _CONF = {"ROOFTOP": 1.0, "RANGE_INTERPOLATED": 0.8, "GEOMETRIC_CENTER": 0.6, "APPROXIMATE": 0.4}

    def __init__(self, api_key: str | None = None, region: str | None = None, components: str | None = None,
                 bounds: str | None = None, language: str | None = None, min_interval: float = 0.02,
                 max_workers: int = 4, quota_retries: int = 5, api_key_env: str = "GOOGLE_MAPS_API_KEY",
                 result_type: str | None = None, **kwargs: Any):
        super().__init__(min_interval=min_interval, max_workers=max_workers, **kwargs)
        self.api_key = api_key or os.environ.get(api_key_env)
        if not self.api_key:
            raise ValueError(f"GoogleGeocoder needs api_key= or the {api_key_env} environment variable")
        self.quota_retries = int(quota_retries)
        self.result_type = result_type  # reverse only, e.g. "administrative_area_level_2|locality"
        self.extra = {k: v for k, v in {"region": region, "components": components, "bounds": bounds,
                                        "language": language}.items() if v}

    @property
    def cache_key(self) -> str:
        return f"google|{sorted(self.extra.items())}"  # never includes the key

    def _request(self, params: dict[str, Any]) -> dict:
        for attempt in range(self.quota_retries + 1):
            r = self.session.get(self.URL, params={**params, "key": self.api_key}, timeout=self.timeout)
            r.raise_for_status()
            js = r.json()
            status = js.get("status")
            if status in ("OK", "ZERO_RESULTS"):
                return js
            msg = js.get("error_message") or ""
            if status == "REQUEST_DENIED":
                raise GeocoderAuthError(f"Google REQUEST_DENIED: {msg} (check the key and that the "
                                        "Geocoding API is enabled for it)")
            if status in ("OVER_QUERY_LIMIT", "UNKNOWN_ERROR") and attempt < self.quota_retries:
                if "daily" in msg.lower() or "exceeded your" in msg.lower():
                    raise GeocoderAuthError(f"Google quota exhausted: {msg}")
                time.sleep(min(60.0, 2.0 ** attempt))
                continue
            raise RuntimeError(f"Google geocoder status {status}: {msg}")
        raise RuntimeError("Google geocoder: retries exhausted")

    def _hits(self, js: dict, limit: int) -> list[Hit]:
        hits = []
        for d in js.get("results", [])[:limit]:
            g = d["geometry"]
            comps: dict[str, str] = {}
            for c in d.get("address_components", []):
                for t in c.get("types", []):
                    if t != "political":
                        comps.setdefault(t, c.get("long_name"))
            hits.append({"lat": g["location"]["lat"], "lon": g["location"]["lng"],
                         "address": d.get("formatted_address"),
                         "confidence": self._CONF.get(g.get("location_type")),
                         "location_type": g.get("location_type"), "type": ",".join(d.get("types", [])),
                         "partial_match": bool(d.get("partial_match", False)), "place_id": d.get("place_id"),
                         "components": comps})
        return hits

    def _geocode(self, query: str) -> list[Hit]:
        return self._hits(self._request({"address": query, **self.extra}), self.limit)

    def _reverse(self, lat: float, lon: float) -> list[Hit]:
        extra = {k: v for k, v in self.extra.items() if k == "language"}
        if self.result_type:
            extra["result_type"] = self.result_type
        return self._hits(self._request({"latlng": f"{lat},{lon}", **extra}), self.limit)

    def params(self) -> dict[str, Any]:
        return {**super().params(), **self.extra}


class GeopyGeocoder(BaseGeocoder):
    """Wrap any geopy geocoder instance (ArcGIS, Bing, Here, OpenCage, ...)."""

    def __init__(self, geocoder: Any, min_interval: float = 1.0, max_workers: int = 1, **kwargs: Any):
        super().__init__(min_interval=min_interval, max_workers=max_workers, **kwargs)
        self.geocoder = geocoder
        self.name = f"geopy:{type(geocoder).__name__}"

    def _geocode(self, query: str) -> list[Hit]:
        res = self.geocoder.geocode(query, exactly_one=False, timeout=self.timeout) or []
        return [{"lat": r.latitude, "lon": r.longitude, "address": r.address, "confidence": None} for r in res[: self.limit]]

    def _reverse(self, lat: float, lon: float) -> list[Hit]:
        res = self.geocoder.reverse((lat, lon), exactly_one=False, timeout=self.timeout) or []
        out = []
        for r in res[: self.limit]:
            raw = getattr(r, "raw", {}) or {}
            comps = raw.get("address") if isinstance(raw.get("address"), dict) else {}
            out.append({"lat": r.latitude, "lon": r.longitude, "address": r.address, "components": comps})
        return out


class CallableGeocoder(BaseGeocoder):
    """Use your own functions.

    ``fn(query)`` returns ``(lat, lon[, address])`` tuples or hit dicts; optional
    ``reverse_fn(lat, lon)`` returns ``address`` strings, ``(address, components)`` tuples or
    hit dicts (``{"address": ..., "components": {...}}``).
    """

    def __init__(self, fn: Callable[[str], Iterable[Any]] | None = None, name: str = "callable",
                 reverse_fn: Callable[[float, float], Iterable[Any]] | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.fn = fn
        self.reverse_fn = reverse_fn
        self.name = name

    def _geocode(self, query: str) -> list[Hit]:
        if self.fn is None:
            raise NotImplementedError("CallableGeocoder has no forward fn")
        hits = []
        for h in self.fn(query) or []:
            if isinstance(h, dict):
                hits.append({"lat": float(h["lat"]), "lon": float(h["lon"]), "address": h.get("address"),
                             "confidence": h.get("confidence")})
            else:
                hits.append({"lat": float(h[0]), "lon": float(h[1]), "address": h[2] if len(h) > 2 else None, "confidence": None})
        return hits

    def _reverse(self, lat: float, lon: float) -> list[Hit]:
        if self.reverse_fn is None:
            raise NotImplementedError("CallableGeocoder has no reverse_fn")
        out = []
        for h in self.reverse_fn(lat, lon) or []:
            if isinstance(h, dict):
                out.append({"lat": lat, "lon": lon, "address": h.get("address"), "components": dict(h.get("components") or {})})
            elif isinstance(h, (tuple, list)):
                out.append({"lat": lat, "lon": lon, "address": h[0], "components": dict(h[1]) if len(h) > 1 else {}})
            else:
                out.append({"lat": lat, "lon": lon, "address": str(h), "components": {}})
        return out


PROVIDERS = {"nominatim": NominatimGeocoder, "photon": PhotonGeocoder, "google": GoogleGeocoder}


def make_geocoder(provider: str | BaseGeocoder, **kwargs: Any) -> BaseGeocoder:
    if isinstance(provider, BaseGeocoder):
        return provider
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}. Available: {sorted(PROVIDERS)}")
    return PROVIDERS[provider](**kwargs)
