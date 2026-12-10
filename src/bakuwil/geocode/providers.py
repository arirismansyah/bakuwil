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
                 limit: int = 3, retries: int = 3, cache_max_age_days: float | None = None):
        if cache_max_age_days is not None:
            self.cache_max_age_days = cache_max_age_days
        self.limiter = RateLimiter(min_interval)
        self.max_workers = max(1, int(max_workers))
        self.timeout = timeout
        self.limit = int(limit)
        self.session = _session(retries)

    @property
    def cache_key(self) -> str:
        return self.name

    def _geocode(self, query: str) -> list[Hit]:
        raise NotImplementedError

    def geocode(self, query: str) -> list[Hit]:
        """Geocode one query (rate-limited, no cache)."""
        self.limiter.wait()
        return self._geocode(query)

    def geocode_many(self, queries: Iterable[str], cache: GeocodeCache | str | None = None,
                     show_progress: bool = True) -> dict[str, list[Hit] | None]:
        """Geocode distinct queries, using/filling ``cache``. Failed queries map to ``None``
        (not cached, so they are retried next run); empty results are cached as ``[]``."""
        cache = GeocodeCache.coerce(cache)
        queries = list(dict.fromkeys(q for q in queries if q))
        out: dict[str, list[Hit] | None] = {}
        todo = []
        for q in queries:
            hit = cache.get(self.cache_key, q, max_age_days=self.cache_max_age_days)
            if hit is not None:
                out[q] = hit
            else:
                todo.append(q)
        logger.info("[geocode:%s] %d queries, %d cached, %d to fetch", self.name, len(queries), len(queries) - len(todo), len(todo))

        def run(q: str):
            try:
                hits = self.geocode(q)
                cache.set(self.cache_key, q, hits)
                return q, hits
            except GeocoderAuthError:
                raise  # bad key / API not enabled: stop the whole run
            except Exception as exc:  # noqa: BLE001 - keep going, report per query
                logger.warning("[geocode:%s] %r failed: %s", self.name, q, exc)
                return q, None

        bar = None
        if show_progress and todo:
            from tqdm.auto import tqdm

            bar = tqdm(total=len(todo), desc=f"geocode:{self.name}", unit="q")
        if self.max_workers == 1:
            for q in todo:
                k, v = run(q)
                out[k] = v
                if bar:
                    bar.update()
        else:
            with ThreadPoolExecutor(self.max_workers) as ex:
                for k, v in ex.map(run, todo):
                    out[k] = v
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
                 max_workers: int = 1, **kwargs: Any):
        if not user_agent or user_agent.lower() in ("custom-geocoder", "python-requests"):
            raise ValueError("Nominatim requires a user_agent that identifies your application.")
        if self.PUBLIC in url and (min_interval < 1.0 or max_workers > 1):
            warnings.warn("Public Nominatim allows at most 1 request/second from one client; "
                          "using min_interval=1.0, max_workers=1. Self-host Nominatim for bulk jobs.", stacklevel=2)
            min_interval, max_workers = 1.0, 1
        super().__init__(min_interval=min_interval, max_workers=max_workers, **kwargs)
        self.url = url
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


class PhotonGeocoder(BaseGeocoder):
    """Komoot Photon (public or self-hosted)."""

    name = "photon"

    def __init__(self, url: str = "https://photon.komoot.io/api", lang: str | None = None,
                 bbox: str | None = None, osm_tag: str | list[str] | None = None,
                 min_interval: float = 0.5, max_workers: int = 1, **kwargs: Any):
        super().__init__(min_interval=min_interval, max_workers=max_workers, **kwargs)
        self.url = url
        self.extra = {k: v for k, v in {"lang": lang, "bbox": bbox, "osm_tag": osm_tag}.items() if v is not None}

    @property
    def cache_key(self) -> str:
        return f"photon|{self.url}|{sorted((k, str(v)) for k, v in self.extra.items())}"

    def _geocode(self, query: str) -> list[Hit]:
        r = self.session.get(self.url, params={"q": query, "limit": self.limit, **self.extra}, timeout=self.timeout)
        r.raise_for_status()
        hits = []
        for f in r.json().get("features", []):
            lon, lat = f["geometry"]["coordinates"][:2]
            p = f.get("properties", {})
            addr = ", ".join(str(p[k]) for k in ("name", "city", "county", "state", "country") if p.get(k))
            hits.append({"lat": float(lat), "lon": float(lon), "address": addr, "confidence": None,
                         "type": p.get("osm_value"), "class": p.get("osm_key")})
        return hits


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
    """

    name = "google"
    cache_max_age_days = 30.0
    URL = "https://maps.googleapis.com/maps/api/geocode/json"
    _CONF = {"ROOFTOP": 1.0, "RANGE_INTERPOLATED": 0.8, "GEOMETRIC_CENTER": 0.6, "APPROXIMATE": 0.4}

    def __init__(self, api_key: str | None = None, region: str | None = None, components: str | None = None,
                 bounds: str | None = None, language: str | None = None, min_interval: float = 0.02,
                 max_workers: int = 4, quota_retries: int = 5, api_key_env: str = "GOOGLE_MAPS_API_KEY",
                 **kwargs: Any):
        super().__init__(min_interval=min_interval, max_workers=max_workers, **kwargs)
        self.api_key = api_key or os.environ.get(api_key_env)
        if not self.api_key:
            raise ValueError(f"GoogleGeocoder needs api_key= or the {api_key_env} environment variable")
        self.quota_retries = int(quota_retries)
        self.extra = {k: v for k, v in {"region": region, "components": components, "bounds": bounds,
                                        "language": language}.items() if v}

    @property
    def cache_key(self) -> str:
        return f"google|{sorted(self.extra.items())}"  # never includes the key

    def _geocode(self, query: str) -> list[Hit]:
        for attempt in range(self.quota_retries + 1):
            r = self.session.get(self.URL, params={"address": query, "key": self.api_key, **self.extra},
                                 timeout=self.timeout)
            r.raise_for_status()
            js = r.json()
            status = js.get("status")
            if status in ("OK", "ZERO_RESULTS"):
                break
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
        hits = []
        for d in js.get("results", [])[: self.limit]:
            g = d["geometry"]
            hits.append({"lat": g["location"]["lat"], "lon": g["location"]["lng"],
                         "address": d.get("formatted_address"),
                         "confidence": self._CONF.get(g.get("location_type")),
                         "location_type": g.get("location_type"), "type": ",".join(d.get("types", [])),
                         "partial_match": bool(d.get("partial_match", False)), "place_id": d.get("place_id")})
        return hits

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


class CallableGeocoder(BaseGeocoder):
    """Use any function ``f(query) -> list of (lat, lon[, address])`` tuples or hit dicts."""

    def __init__(self, fn: Callable[[str], Iterable[Any]], name: str = "callable", **kwargs: Any):
        super().__init__(**kwargs)
        self.fn = fn
        self.name = name

    def _geocode(self, query: str) -> list[Hit]:
        hits = []
        for h in self.fn(query) or []:
            if isinstance(h, dict):
                hits.append({"lat": float(h["lat"]), "lon": float(h["lon"]), "address": h.get("address"),
                             "confidence": h.get("confidence")})
            else:
                hits.append({"lat": float(h[0]), "lon": float(h[1]), "address": h[2] if len(h) > 2 else None, "confidence": None})
        return hits


PROVIDERS = {"nominatim": NominatimGeocoder, "photon": PhotonGeocoder, "google": GoogleGeocoder}


def make_geocoder(provider: str | BaseGeocoder, **kwargs: Any) -> BaseGeocoder:
    if isinstance(provider, BaseGeocoder):
        return provider
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}. Available: {sorted(PROVIDERS)}")
    return PROVIDERS[provider](**kwargs)
