"""Fuentes de búsqueda de recursos visuales.

Cada fuente traduce una consulta en una lista de :class:`Candidate` uniformes
(URL descargable + tipo + dimensiones). La descarga y validación las hace
:mod:`src.fetcher`, que recorre las fuentes en el orden configurado para cada
``visual_type`` hasta que una descarga sale bien.

Fuentes disponibles (nombre -> clase):

======================  ===========================================  =============
nombre                  qué aporta                                   clave en .env
======================  ===========================================  =============
``giphy``               GIFs/reacciones en MP4 (los de Instagram)     GIPHY_API_KEY
``klipy``               GIFs/memes en MP4 (sustituto de Tenor)        KLIPY_API_KEY
``imgflip``             plantillas de memes clásicas (top 100)        (no)
``memegen``             buscador de plantillas (memegen.link, KYM)    (no)
``memesites``           DuckDuckGo en webs de memes (KYM, imgflip…)   (no)
``duckduckgo``          búsqueda general de imágenes                  (no)
``pexels``              vídeo stock vertical                          PEXELS_API_KEY
``pixabay``             vídeo stock vertical                          PIXABAY_API_KEY
``pixabay_images``      fotos/ilustraciones libres                    PIXABAY_API_KEY
======================  ===========================================  =============
"""

from __future__ import annotations

import logging
import os
import random
import re
import time
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal

import requests

logger = logging.getLogger(__name__)

MediaKind = Literal["image", "video"]

TARGET_VIDEO_HEIGHT = 1920
MAX_VIDEO_HEIGHT = 2160

# Hosts/títulos típicos de bancos de imágenes con marca de agua.
BLOCKED_MARKERS: tuple[str, ...] = (
    "shutterstock",
    "istockphoto",
    "gettyimages",
    "alamy",
    "dreamstime",
    "depositphotos",
    "123rf",
    "adobestock",
    "stock.adobe",
    "vectorstock",
    "bigstock",
    "canstockphoto",
    "watermark",
)

# Webs centradas en memes y cultura de internet para la fuente ``memesites``.
MEME_SITES: tuple[str, ...] = (
    "knowyourmeme.com",
    "imgflip.com",
    "i.redd.it",
    "9gag.com",
    "memedroid.com",
)

# Orden por defecto de las fuentes para cada visual_type. Se puede cambiar en
# .env con MEME_SOURCES / IMAGE_SOURCES / STOCK_VIDEO_SOURCES (separadas por comas).
DEFAULT_CHAINS: dict[str, tuple[str, ...]] = {
    "meme": ("giphy", "klipy", "imgflip", "memegen", "memesites", "duckduckgo"),
    "image": ("duckduckgo", "pixabay_images"),
    "stock_video": ("pexels", "pixabay", "duckduckgo"),
}
#: Tono serio (finanzas, temas serios): GIFs genéricos y vídeo stock, nada de memes.
SERIOUS_CHAIN: tuple[str, ...] = ("giphy", "pexels", "pixabay", "klipy", "duckduckgo")
SERIOUS_CHAIN_ENV = "SERIO_SOURCES"
#: Tono serio, fragmentos con imagen (personas, empresas, sucesos concretos): DuckDuckGo primero.
SERIOUS_IMAGE_CHAIN: tuple[str, ...] = ("duckduckgo", "pixabay_images", "giphy")
SERIOUS_IMAGE_CHAIN_ENV = "SERIO_IMAGE_SOURCES"
#: Ultra serio: vídeo stock primero (si hay clave) y después Giphy filtrado.
ULTRA_SERIOUS_CHAIN: tuple[str, ...] = ("pexels", "pixabay", "giphy")
ULTRA_SERIOUS_CHAIN_ENV = "ULTRA_SERIO_SOURCES"

#: Tono ultra serio: un GIF cuyo título, slug o autor contenga esto huele a humor y se descarta.
HUMOR_MARKERS = re.compile(
    r"\b(funny|lol|lmao|meme|reaction|joke|prank|troll|silly|crazy|fail|laugh\w*|comedy|comedian|"
    r"cartoon\w*|animat\w*|anime|simpsons|south ?park|family ?guy|spongebob|nickelodeon|hey ?arnold|"
    r"futurama|rick ?and ?morty|adult ?swim|snl|saturday ?night|the ?office|tim ?and ?eric|"
    r"dance|dancing|party|club|happy|excited|shocked|confused|omg|wtf|mood|vibes?|feeling|"
    r"cat|cats|dog|dogs|kitten|puppy|baby|mind ?blown|facepalm|cringe|sticker|emoji|video ?games?|"
    r"angry|sad|crying|rage\w*|memecoin|shitcoin|doge\w*|pepe|wojak|penguins?|pudgy|guess|yes ?or ?no|"
    r"late ?night|tonight ?show|seth ?meyers|fallon|kimmel|conan|smoking|wink|lmfao|hilarious|cute|"
    r"its ?over|peppo|office ?space|make ?it ?rain|[6-9]0s|retro|meh|bruh)\b",
    re.IGNORECASE,
)
#: ... y en ultra serio el título debe contener alguna de estas (tema de finanzas o datos).
SERIOUS_MARKERS = re.compile(
    r"\b(stocks?|market|trading|trader|finance|financial|money|cash|dollars?|coins?|bank\w*|econom\w*|"
    r"invest\w*|crypto|bitcoin|chart|graph|data|growth|business|office|city|wall ?street|tax\w*|"
    r"inflation|debt|credit|savings?|budget|analytics|technology|news)\b",
    re.IGNORECASE,
)

CHAIN_ENV_VARS: dict[str, str] = {
    "meme": "MEME_SOURCES",
    "image": "IMAGE_SOURCES",
    "stock_video": "STOCK_VIDEO_SOURCES",
}

_STOPWORDS = {
    "a", "an", "the", "of", "on", "in", "at", "to", "for", "with", "and", "or",
    "is", "meme", "memes", "gif", "image", "photo", "picture", "reaction", "funny",
    "this", "that", "these", "those", "what", "when", "where", "your", "you", "like",
    "have", "just", "made", "being", "very", "about", "from", "into", "over", "then",
    "guy", "man", "woman", "person", "people", "someone", "looking", "face", "blank",
}


@dataclass(slots=True)
class Candidate:
    """Resultado descargable de una fuente."""

    url: str
    media_kind: MediaKind
    provider: str
    width: int | None = None
    height: int | None = None
    duration_sec: float | None = None
    page_url: str = ""
    title: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Helpers puros (testeables sin red)
# --------------------------------------------------------------------------- #
def to_int(value: Any) -> int | None:
    """Convierte a entero positivo o devuelve ``None``."""
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def is_blocked_candidate(result: dict[str, Any]) -> bool:
    """Indica si un resultado de búsqueda proviene de un banco con marca de agua."""
    haystack = " ".join(
        str(result.get(key, "") or "") for key in ("image", "url", "source", "title")
    ).lower()
    return any(marker in haystack for marker in BLOCKED_MARKERS)


def rank_candidates(
    results: Iterable[dict[str, Any]], min_width: int, min_height: int
) -> list[dict[str, Any]]:
    """Filtra y ordena resultados de imágenes de DDG.

    Descarta los que no tienen URL, los de bancos con marca de agua y los que
    declaran dimensiones menores al mínimo. Ordena primero los verticales y
    después por área (mayor primero). Sin dimensiones conocidas van al final.
    """
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for result in results:
        url = str(result.get("image") or "").strip()
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        if is_blocked_candidate(result):
            continue
        width, height = to_int(result.get("width")), to_int(result.get("height"))
        if width is not None and width < min_width:
            continue
        if height is not None and height < min_height:
            continue
        seen.add(url)
        kept.append(result)

    def sort_key(result: dict[str, Any]) -> tuple[int, int]:
        width, height = to_int(result.get("width")), to_int(result.get("height"))
        if width is None or height is None:
            return (0, 0)
        portrait = 1 if height >= width else 0
        return (portrait, width * height)

    return sorted(kept, key=sort_key, reverse=True)


def pick_pexels_file(video_files: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    """Elige el mejor MP4 de un vídeo de Pexels: vertical, alto ~1920, nunca > 2160."""
    candidates: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    for entry in video_files:
        if str(entry.get("file_type", "")).lower() != "video/mp4" or not entry.get("link"):
            continue
        width, height = to_int(entry.get("width")), to_int(entry.get("height"))
        if width is None or height is None:
            continue
        too_big = 1 if height > MAX_VIDEO_HEIGHT else 0
        landscape = 1 if height < width else 0
        distance = abs(height - TARGET_VIDEO_HEIGHT)
        candidates.append(((too_big, landscape, distance), entry))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def pick_pixabay_rendition(videos: dict[str, Any]) -> dict[str, Any] | None:
    """Elige la versión de un vídeo de Pixabay con alto más cercano a 1920 (sin pasar de 2160)."""
    options: list[tuple[tuple[int, int], dict[str, Any]]] = []
    for rendition in (videos or {}).values():
        if not isinstance(rendition, dict) or not rendition.get("url"):
            continue
        if "size" in rendition and not to_int(rendition.get("size")):
            continue  # Pixabay devuelve a veces 'large' vacío (size 0)
        height = to_int(rendition.get("height"))
        if height is None:
            continue
        options.append(((1 if height > MAX_VIDEO_HEIGHT else 0, abs(height - TARGET_VIDEO_HEIGHT)), rendition))
    if not options:
        return None
    options.sort(key=lambda item: item[0])
    return options[0][1]


def simplify_query(query: str, max_words: int = 3) -> str:
    """Reduce la consulta a sus primeras ``max_words`` palabras."""
    return " ".join(query.split()[:max_words])


def meme_query(query: str) -> str:
    """Añade ``meme`` a la consulta si no lo contiene ya."""
    query = query.strip()
    return query if "meme" in query.lower().split() else f"{query} meme".strip()


def strip_meme_words(query: str) -> str:
    """Quita 'meme'/'gif' de la consulta: en Giphy/Klipy sobran y empeoran los resultados."""
    words = [w for w in query.split() if w.lower() not in ("meme", "memes", "gif", "gifs")]
    return " ".join(words) or query


def keywords(text: str) -> set[str]:
    """Palabras significativas (minúsculas, sin stopwords) de un texto."""
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in _STOPWORDS and len(w) > 1}


def match_meme_templates(
    query: str, templates: Iterable[dict[str, Any]], min_score: float = 0.3
) -> list[dict[str, Any]]:
    """Ordena plantillas de Imgflip por coincidencia de palabras con la consulta.

    La puntuación es la fracción de palabras del nombre de la plantilla que
    aparecen en la consulta; solo se devuelven las que superan ``min_score`` y
    comparten al menos una palabra distintiva (4+ letras). Así "drake approving
    meme" encuentra "Drake Hotline Bling", pero "two people talking" no arrastra
    "Two Buttons".
    """
    wanted = keywords(query)
    if not wanted:
        return []
    scored: list[tuple[float, dict[str, Any]]] = []
    for template in templates:
        # Cada alias (nombre, id, palabra clave) se puntúa por separado.
        aliases = template.get("aliases") or [template.get("name", "")]
        best = 0.0
        for alias in aliases:
            name_words = keywords(str(alias))
            common = name_words & wanted
            if name_words and any(len(w) >= 4 for w in common):
                best = max(best, len(common) / len(name_words))
        if best >= min_score:
            scored.append((best, template))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [template for _, template in scored]


def resolve_chain(visual_type: str, tone: str = "humor") -> list[str]:
    """Orden de fuentes para un visual_type (de .env o el de por defecto)."""
    serious_image = tone == "serio" and visual_type == "image"
    env_name = SERIOUS_IMAGE_CHAIN_ENV if serious_image else {
        "serio": SERIOUS_CHAIN_ENV, "ultra_serio": ULTRA_SERIOUS_CHAIN_ENV,
    }.get(tone, CHAIN_ENV_VARS.get(visual_type, ""))
    env_value = os.environ.get(env_name, "")
    names = [n.strip().lower() for n in env_value.split(",") if n.strip()]
    if not names:
        default = SERIOUS_IMAGE_CHAIN if serious_image else {
            "serio": SERIOUS_CHAIN, "ultra_serio": ULTRA_SERIOUS_CHAIN,
        }.get(tone, DEFAULT_CHAINS.get(visual_type, DEFAULT_CHAINS["image"]))
        names = list(default)
    unknown = [n for n in names if n not in SOURCE_CLASSES]
    if unknown:
        logger.warning("Fuentes desconocidas en %s ignoradas: %s", env_name, unknown)
    return [n for n in names if n in SOURCE_CLASSES]


# --------------------------------------------------------------------------- #
# Fuentes
# --------------------------------------------------------------------------- #
class MediaSource(ABC):
    """Una fuente de búsqueda. ``available`` es False si le falta su clave."""

    name: str = "base"
    env_key: str | None = None
    #: tamaño mínimo aceptado para lo que devuelve esta fuente (los GIF son pequeños).
    min_width: int = 600
    min_height: int = 600

    def __init__(self, session: requests.Session, timeout: float, max_results: int) -> None:
        self.session = session
        self.timeout = timeout
        self.max_results = max_results
        self.api_key = (os.environ.get(self.env_key) or "").strip() if self.env_key else ""

    @property
    def available(self) -> bool:
        return not self.env_key or bool(self.api_key)

    @abstractmethod
    def search(self, query: str, visual_type: str) -> list[Candidate]:
        """Devuelve candidatos ordenados del mejor al peor (puede lanzar excepciones)."""

    def _get_json(self, url: str, params: dict[str, Any] | None = None,
                  headers: dict[str, str] | None = None) -> Any:
        response = self.session.get(url, params=params, headers=headers, timeout=self.timeout)
        response.raise_for_status()
        return response.json()


class _DdgThrottle:
    """Espaciado global entre consultas a DuckDuckGo (limita por IP)."""

    min_interval = 0.8
    attempts = 2
    backoff_range = (2.0, 4.0)
    _last_call = 0.0

    @classmethod
    def images(cls, query: str, **options: Any) -> list[dict[str, Any]]:
        ddgs_cls = _load_ddgs()
        if ddgs_cls is None:
            logger.error("Instala 'ddgs' para buscar imágenes en DuckDuckGo")
            return []
        for attempt in range(1, cls.attempts + 1):
            wait = cls.min_interval - (time.monotonic() - cls._last_call)
            if wait > 0:
                time.sleep(wait)
            try:
                # Consulta posicional: compatible con ``ddgs`` y ``duckduckgo_search``.
                return list(ddgs_cls().images(query, **options) or [])
            except Exception as exc:  # RatelimitException, timeouts, etc.
                log = logger.warning if attempt == cls.attempts else logger.debug
                log("DDG falló para %r (intento %d/%d): %s", query, attempt, cls.attempts, exc)
                if attempt < cls.attempts:
                    time.sleep(random.uniform(*cls.backoff_range) * attempt)
            finally:
                cls._last_call = time.monotonic()
        return []


def _load_ddgs() -> type | None:
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                from duckduckgo_search import DDGS
        except ImportError:
            return None
    return DDGS


def _ddg_candidates(results: list[dict[str, Any]], provider: str,
                    min_width: int, min_height: int) -> list[Candidate]:
    return [
        Candidate(
            url=str(r["image"]),
            media_kind="image",
            provider=provider,
            width=to_int(r.get("width")),
            height=to_int(r.get("height")),
            page_url=str(r.get("url", "") or ""),
            title=str(r.get("title", "") or ""),
        )
        for r in rank_candidates(results, min_width, min_height)
    ]


class DuckDuckGoSource(MediaSource):
    """Búsqueda general de imágenes (sin clave)."""

    name = "duckduckgo"

    def search(self, query: str, visual_type: str) -> list[Candidate]:
        is_meme = visual_type == "meme"
        options: dict[str, Any] = {"region": "wt-wt", "safesearch": "moderate", "max_results": self.max_results}
        if not is_meme:
            options["size"] = "Large"
        results = _DdgThrottle.images(meme_query(query) if is_meme else query, **options)
        return _ddg_candidates(results, self.name, self.min_width, self.min_height)


class MemeSitesSource(MediaSource):
    """DuckDuckGo restringido a webs de memes y cultura de internet (sin clave).

    No hace scraping de esas webs: usa el buscador con ``site:`` y descarga la
    imagen que el buscador indexó.
    """

    name = "memesites"
    min_width = 300
    min_height = 300

    def search(self, query: str, visual_type: str) -> list[Candidate]:
        options = {"region": "wt-wt", "safesearch": "moderate", "max_results": self.max_results}
        sites = os.environ.get("MEME_SITES", "")
        site_list = [s.strip() for s in sites.split(",") if s.strip()] or list(MEME_SITES)
        candidates: list[Candidate] = []
        # Dos webs por escena como máximo, para no saturar a DuckDuckGo.
        for site in site_list[:2]:
            results = _DdgThrottle.images(f"{strip_meme_words(query)} site:{site}", **options)
            found = _ddg_candidates(results, f"{self.name}:{site}", self.min_width, self.min_height)
            candidates.extend(found)
            if found:
                break
        return candidates


class ImgflipSource(MediaSource):
    """Plantillas de memes clásicos de Imgflip (API pública, sin clave)."""

    name = "imgflip"
    min_width = 250
    min_height = 250
    URL = "https://api.imgflip.com/get_memes"
    _templates: list[dict[str, Any]] | None = None

    def _load_templates(self) -> list[dict[str, Any]]:
        if ImgflipSource._templates is None:
            data = self._get_json(self.URL)
            ImgflipSource._templates = list(((data or {}).get("data") or {}).get("memes") or [])
            logger.debug("Imgflip: %d plantillas cargadas", len(ImgflipSource._templates))
        return ImgflipSource._templates

    def search(self, query: str, visual_type: str) -> list[Candidate]:
        matches = match_meme_templates(query, self._load_templates())
        return [
            Candidate(
                url=str(t["url"]),
                media_kind="image",
                provider=self.name,
                width=to_int(t.get("width")),
                height=to_int(t.get("height")),
                page_url=f"https://imgflip.com/meme/{t.get('id', '')}",
                title=str(t.get("name", "")),
            )
            for t in matches[: self.max_results]
            if t.get("url")
        ]


class GiphySource(MediaSource):
    """GIFs de GIPHY en MP4 (es el catálogo que usa Instagram para sus GIFs)."""

    name = "giphy"
    env_key = "GIPHY_API_KEY"
    min_width = 200
    min_height = 200
    URL = "https://api.giphy.com/v1/gifs/search"
    #: Tono serio: búsqueda genérica, sin los creadores favoritos (son de humor).
    generic_only = False
    exclude_users: frozenset[str] = frozenset()
    #: Tono ultra serio: fuera los GIFs con señales de humor y primero los de finanzas.
    no_humor = False

    def search(self, query: str, visual_type: str) -> list[Candidate]:
        favorites = [] if self.generic_only else giphy_priority_users()
        if favorites and giphy_only_favorites():
            # Nada genérico: solo GIFs de los creadores favoritos ("@usuario consulta").
            items = []
            low = set(giphy_low_priority_users())
            for user in sorted(favorites, key=lambda u: u in low):  # los de marca de agua, al final
                data = self._get_json(self.URL, params={
                    "api_key": self.api_key, "q": f"@{user} {strip_meme_words(query)}"[:50],
                    "limit": 10, "rating": os.environ.get("GIPHY_RATING", "pg-13"),
                })
                items += [it for it in (data or {}).get("data") or []
                          if str(it.get("username", "")).lower() == user]
        else:
            data = self._get_json(self.URL, params={
                "api_key": self.api_key,
                "q": strip_meme_words(query)[:50],
                "limit": min(self.max_results, 50),
                "rating": os.environ.get("GIPHY_RATING", "pg-13"),
                "lang": "en",
            })
            items = [it for it in (data or {}).get("data") or []
                     if str(it.get("username", "")).lower() not in self.exclude_users]
            if self.no_humor:
                def text(it: dict[str, Any]) -> str:
                    fields = ("title", "slug", "username", "alt_text")
                    return " ".join(str(it.get(f) or "") for f in fields).replace("-", " ")

                items = [it for it in items
                         if SERIOUS_MARKERS.search(text(it)) and not HUMOR_MARKERS.search(text(it))]
            # Los GIFs de los usuarios favoritos (GIPHY_PRIORITY_USERS) van primero.
            items.sort(key=lambda it: str(it.get("username", "")).lower() not in favorites)
        candidates: list[Candidate] = []
        for item in items:
            rendition = giphy_best_mp4(item)
            if rendition is not None:
                candidates.append(Candidate(
                    url=rendition["mp4"],
                    media_kind="video",
                    provider=self.name,
                    width=to_int(rendition.get("width")),
                    height=to_int(rendition.get("height")),
                    page_url=str(item.get("url", "") or ""),
                    title=str(item.get("title", "") or ""),
                    extra={"username": str(item.get("username", "") or "")},
                ))
        return candidates


def giphy_priority_users() -> list[str]:
    """Usuarios de GIPHY cuyos GIFs se priorizan (``GIPHY_PRIORITY_USERS``, separados por comas)."""
    raw = os.environ.get("GIPHY_PRIORITY_USERS", "")
    return [u.strip().lstrip("@").lower() for u in raw.split(",") if u.strip().lstrip("@")]


def giphy_low_priority_users() -> list[str]:
    """Creadores favoritos con menos prioridad (``GIPHY_LOW_PRIORITY_USERS``), p. ej. por marcas de agua."""
    raw = os.environ.get("GIPHY_LOW_PRIORITY_USERS", "")
    return [u.strip().lstrip("@").lower() for u in raw.split(",") if u.strip().lstrip("@")]


def giphy_only_favorites() -> bool:
    """``GIPHY_ONLY_FAVORITES`` (por defecto sí): con usuarios favoritos, nada de GIFs genéricos."""
    return os.environ.get("GIPHY_ONLY_FAVORITES", "1").strip().lower() not in ("0", "false", "no")


def giphy_best_mp4(item: dict[str, Any]) -> dict[str, Any] | None:
    """Rendición MP4 de más calidad de un resultado de GIPHY ('hd' solo existe si el original lo permite)."""
    images = item.get("images") or {}
    for key in ("hd", "original", "original_mp4", "fixed_height", "downsized_small"):
        rendition = images.get(key) or {}
        if rendition.get("mp4"):
            return {**rendition, "mp4": str(rendition["mp4"])}
    return None


class KlipySource(MediaSource):
    """GIFs de KLIPY en MP4 (el sustituto de Tenor tras su cierre en 2026)."""

    name = "klipy"
    env_key = "KLIPY_API_KEY"
    min_width = 200
    min_height = 200
    URL = "https://api.klipy.com/api/v1/{key}/gifs/search"
    _SIZES = ("hd", "md", "sm")

    def search(self, query: str, visual_type: str) -> list[Candidate]:
        data = self._get_json(self.URL.format(key=self.api_key), params={
            "q": strip_meme_words(query),
            "per_page": max(8, min(self.max_results, 50)),
            "page": 1,
            "customer_id": "auto-broll",
            "locale": "us",
            "content_filter": os.environ.get("KLIPY_CONTENT_FILTER", "medium"),
            "format_filter": "mp4",
        })
        items = (((data or {}).get("data") or {}).get("data")) or []
        candidates: list[Candidate] = []
        for item in items:
            if str(item.get("type", "gif")).lower() != "gif":
                continue  # KLIPY intercala anuncios en los resultados
            files = item.get("file") or {}
            for size in self._SIZES:
                mp4 = (files.get(size) or {}).get("mp4") or {}
                if mp4.get("url"):
                    candidates.append(Candidate(
                        url=str(mp4["url"]),
                        media_kind="video",
                        provider=self.name,
                        width=to_int(mp4.get("width")),
                        height=to_int(mp4.get("height")),
                        page_url=f"https://klipy.com/gifs/{item.get('slug', '')}",
                        title=str(item.get("title", "") or ""),
                    ))
                    break
        return candidates


class MemegenSource(MediaSource):
    """Plantillas de memes de memegen.link (API abierta, sin clave; enlaza a Know Your Meme)."""

    name = "memegen"
    min_width = 250
    min_height = 250
    URL = "https://api.memegen.link/templates/"
    _templates: list[dict[str, Any]] | None = None

    def _load_templates(self) -> list[dict[str, Any]]:
        if MemegenSource._templates is None:
            raw = list(self._get_json(self.URL) or [])
            # Se compara contra nombre + id + palabras clave de cada plantilla.
            MemegenSource._templates = [
                {**tpl, "aliases": [
                    str(tpl.get("name", "")), str(tpl.get("id", "")).replace("-", " "),
                    *[str(k) for k in (tpl.get("keywords") or [])],
                ]}
                for tpl in raw
                if tpl.get("blank")
            ]
            logger.debug("memegen: %d plantillas cargadas", len(MemegenSource._templates))
        return MemegenSource._templates

    def search(self, query: str, visual_type: str) -> list[Candidate]:
        return [
            Candidate(
                url=str(t["blank"]),
                media_kind="image",
                provider=self.name,
                page_url=str(t.get("source") or ""),
                title=str(t.get("id", "")),
            )
            for t in match_meme_templates(query, self._load_templates())[: self.max_results]
        ]


class PexelsSource(MediaSource):
    """Vídeo stock vertical de Pexels."""

    name = "pexels"
    env_key = "PEXELS_API_KEY"
    URL = "https://api.pexels.com/videos/search"

    def search(self, query: str, visual_type: str) -> list[Candidate]:
        data = self._get_json(
            self.URL,
            params={"query": query, "orientation": "portrait", "per_page": self.max_results, "size": "medium"},
            headers={"Authorization": self.api_key},
        )
        candidates: list[Candidate] = []
        for video in (data or {}).get("videos") or []:
            chosen = pick_pexels_file(video.get("video_files") or [])
            if chosen is None:
                continue
            candidates.append(Candidate(
                url=str(chosen["link"]),
                media_kind="video",
                provider=self.name,
                width=to_int(chosen.get("width")),
                height=to_int(chosen.get("height")),
                duration_sec=to_float(video.get("duration")),
                page_url=str(video.get("url", "") or ""),
                extra={"author": (video.get("user") or {}).get("name", "")},
            ))
        return candidates


class PixabayVideoSource(MediaSource):
    """Vídeo stock de Pixabay (libre de derechos)."""

    name = "pixabay"
    env_key = "PIXABAY_API_KEY"
    URL = "https://pixabay.com/api/videos/"

    def search(self, query: str, visual_type: str) -> list[Candidate]:
        data = self._get_json(self.URL, params={
            "key": self.api_key,
            "q": query[:100],
            "per_page": max(3, min(self.max_results, 200)),
            "safesearch": "true",
        })
        hits = list((data or {}).get("hits") or [])
        candidates: list[Candidate] = []
        for hit in hits:
            rendition = pick_pixabay_rendition(hit.get("videos") or {})
            if rendition is None:
                continue
            width, height = to_int(rendition.get("width")), to_int(rendition.get("height"))
            candidates.append(Candidate(
                url=str(rendition["url"]),
                media_kind="video",
                provider=self.name,
                width=width,
                height=height,
                duration_sec=to_float(hit.get("duration")),
                page_url=str(hit.get("pageURL", "") or ""),
                extra={"author": hit.get("user", "")},
            ))
        # Verticales primero (Pixabay no filtra orientación en vídeo).
        candidates.sort(key=lambda c: 0 if (c.height or 0) >= (c.width or 1) else 1)
        return candidates


class PixabayImageSource(MediaSource):
    """Fotos e ilustraciones libres de Pixabay."""

    name = "pixabay_images"
    env_key = "PIXABAY_API_KEY"
    URL = "https://pixabay.com/api/"

    def search(self, query: str, visual_type: str) -> list[Candidate]:
        data = self._get_json(self.URL, params={
            "key": self.api_key,
            "q": query[:100],
            "per_page": max(3, min(self.max_results, 200)),
            "orientation": "vertical",
            "safesearch": "true",
            "min_width": self.min_width,
            "min_height": self.min_height,
        })
        return [
            Candidate(
                url=str(hit["largeImageURL"]),
                media_kind="image",
                provider=self.name,
                width=to_int(hit.get("imageWidth")),
                height=to_int(hit.get("imageHeight")),
                page_url=str(hit.get("pageURL", "") or ""),
                extra={"author": hit.get("user", "")},
            )
            for hit in (data or {}).get("hits") or []
            if hit.get("largeImageURL")
        ]


SOURCE_CLASSES: dict[str, type[MediaSource]] = {
    cls.name: cls
    for cls in (
        GiphySource,
        KlipySource,
        ImgflipSource,
        MemegenSource,
        MemeSitesSource,
        DuckDuckGoSource,
        PexelsSource,
        PixabayVideoSource,
        PixabayImageSource,
    )
}
