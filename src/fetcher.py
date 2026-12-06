"""Descarga de recursos visuales (memes, imágenes y vídeo stock) para cada escena.

Fuentes:
- ``meme`` / ``image``: búsqueda de imágenes de DuckDuckGo (``duckduckgo_search``).
- ``stock_video``: API de vídeos de Pexels (requiere ``PEXELS_API_KEY``); si no hay
  clave o falla, se recurre automáticamente a la búsqueda de imágenes.

Los archivos se nombran ``broll_XXX.ext`` según la posición cronológica de la escena,
de modo que la numeración coincide siempre con ``scenes.json`` aunque falte alguno.
"""

from __future__ import annotations

import io
import json
import logging
import os
import random
import time
import warnings
from pathlib import Path
from typing import Any, Iterable

import requests
from PIL import Image

from .models import Asset, Scene

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
PEXELS_VIDEO_SEARCH_URL = "https://api.pexels.com/videos/search"

MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024
CHUNK_SIZE = 64 * 1024

DDG_MIN_INTERVAL_SEC = 0.8
DDG_ATTEMPTS = 2
DDG_BACKOFF_RANGE_SEC = (2.0, 4.0)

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

# Formatos que Premiere importa sin problemas; el resto se convierte a PNG.
_PASSTHROUGH_FORMATS: dict[str, str] = {"JPEG": ".jpg", "PNG": ".png"}


# --------------------------------------------------------------------------- #
# Helpers puros (testeables sin red)
# --------------------------------------------------------------------------- #
def _to_int(value: Any) -> int | None:
    """Convierte a entero positivo o devuelve ``None``."""
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def is_blocked_candidate(result: dict[str, Any]) -> bool:
    """Indica si un resultado proviene de un banco con marca de agua."""
    haystack = " ".join(
        str(result.get(key, "") or "") for key in ("image", "url", "source", "title")
    ).lower()
    return any(marker in haystack for marker in BLOCKED_MARKERS)


def rank_candidates(
    results: Iterable[dict[str, Any]], min_width: int, min_height: int
) -> list[dict[str, Any]]:
    """Filtra y ordena resultados de DDG.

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
        width, height = _to_int(result.get("width")), _to_int(result.get("height"))
        if width is not None and width < min_width:
            continue
        if height is not None and height < min_height:
            continue
        seen.add(url)
        kept.append(result)

    def sort_key(result: dict[str, Any]) -> tuple[int, int]:
        width, height = _to_int(result.get("width")), _to_int(result.get("height"))
        if width is None or height is None:
            return (0, 0)
        portrait = 1 if height >= width else 0
        return (portrait, width * height)

    return sorted(kept, key=sort_key, reverse=True)


def pick_pexels_file(video_files: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    """Elige el mejor archivo MP4 de un vídeo de Pexels.

    Prefiere vertical (alto >= ancho), alto más cercano a 1920 y evita > 2160.
    """
    candidates: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    for entry in video_files:
        if str(entry.get("file_type", "")).lower() != "video/mp4" or not entry.get("link"):
            continue
        width, height = _to_int(entry.get("width")), _to_int(entry.get("height"))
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


def simplify_query(query: str, max_words: int = 3) -> str:
    """Reduce la consulta a sus primeras ``max_words`` palabras."""
    return " ".join(query.split()[:max_words])


def meme_query(query: str) -> str:
    """Añade ``meme`` a la consulta si no lo contiene ya."""
    query = query.strip()
    return query if "meme" in query.lower().split() else f"{query} meme".strip()


def sniff_media_ext(head: bytes) -> str | None:
    """Detecta la extensión a partir de los *magic bytes*."""
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if head[4:8] == b"ftyp":
        return ".mp4"
    if head[:2] == b"BM":
        return ".bmp"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tiff"
    return None


def _is_rejected_content_type(content_type: str, media_kind: str) -> bool:
    """Rechaza tipos MIME claramente no válidos (HTML, JSON, etc.)."""
    ctype = content_type.split(";")[0].strip().lower()
    if not ctype or ctype in ("application/octet-stream", "binary/octet-stream"):
        return False  # se decide por magic bytes
    return not ctype.startswith(f"{media_kind}/")


def _load_ddgs() -> type | None:
    """Importa ``DDGS`` de ``ddgs`` (sucesor) o del paquete heredado ``duckduckgo_search``."""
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


# --------------------------------------------------------------------------- #
# Fetcher
# --------------------------------------------------------------------------- #
class DownloadError(Exception):
    """Error recuperable al descargar o validar un candidato."""


class AssetFetcher:
    """Busca y descarga el recurso visual de cada escena."""

    def __init__(
        self,
        assets_dir: Path,
        pexels_api_key: str | None = None,
        min_width: int = 600,
        min_height: int = 600,
        timeout: float = 20.0,
        max_candidates: int = 12,
    ) -> None:
        self.assets_dir = Path(assets_dir)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        if pexels_api_key is None:
            pexels_api_key = self._load_env_key()
        self.pexels_api_key = pexels_api_key.strip() if pexels_api_key and pexels_api_key.strip() else None
        self.min_width = min_width
        self.min_height = min_height
        self.timeout = timeout
        self.max_candidates = max_candidates
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept": "image/avif,image/webp,image/apng,image/*,video/*,*/*;q=0.8",
                "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
            }
        )
        self._last_ddg_call = 0.0

    @staticmethod
    def _load_env_key() -> str | None:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:  # pragma: no cover - dependencia opcional
            logger.debug("python-dotenv no disponible; se usa solo el entorno")
        return os.environ.get("PEXELS_API_KEY") or None

    # ------------------------------------------------------------------ API
    def fetch_all(self, scenes: list[Scene]) -> list[Asset]:
        """Descarga los recursos de todas las escenas y escribe ``assets.json``."""
        ordered = sorted(scenes, key=lambda s: (s.start_sec, s.id))
        total = len(ordered)
        assets: list[Asset] = []
        missing: list[int] = []
        for index, scene in enumerate(ordered, start=1):
            try:
                asset = self.fetch_scene(scene, index)
            except Exception:  # la pipeline nunca debe caer por una escena
                logger.exception("Error inesperado en la escena %s", scene.id)
                asset = None
            if asset is None:
                missing.append(scene.id)
                logger.warning(
                    '[%d/%d] %s: "%s" -> SIN RECURSO',
                    index, total, scene.visual_type, scene.search_query,
                )
                continue
            assets.append(asset)
            logger.info(
                '[%d/%d] %s: "%s" -> %s',
                index, total, scene.visual_type, scene.search_query, asset.path.name,
            )
        self._write_manifest(assets, missing)
        return assets

    def fetch_scene(self, scene: Scene, index: int) -> Asset | None:
        """Obtiene el recurso de una escena; ``None`` si no se encontró nada."""
        query = scene.search_query.strip() or scene.text_segment.strip()
        if not query:
            logger.warning("Escena %s sin search_query; se omite", scene.id)
            return None

        if scene.visual_type == "stock_video":
            if self.pexels_api_key:
                for attempt_query in self._query_variants(query):
                    asset = self._fetch_pexels_video(scene, index, attempt_query)
                    if asset is not None:
                        return asset
                logger.info("Pexels sin resultados para %r; se usa búsqueda de imágenes", query)
            else:
                logger.info("Sin PEXELS_API_KEY; escena %s usa búsqueda de imágenes", scene.id)
            return self._fetch_ddg_with_fallback(scene, index, query, size="Large")

        if scene.visual_type == "meme":
            return self._fetch_ddg_with_fallback(scene, index, query, size=None, meme=True)
        return self._fetch_ddg_with_fallback(scene, index, query, size="Large")

    # -------------------------------------------------------------- DDG path
    @staticmethod
    def _query_variants(query: str) -> list[str]:
        simple = simplify_query(query)
        return [query] if simple == query else [query, simple]

    def _fetch_ddg_with_fallback(
        self, scene: Scene, index: int, query: str, size: str | None, meme: bool = False
    ) -> Asset | None:
        for attempt_query in self._query_variants(query):
            final_query = meme_query(attempt_query) if meme else attempt_query
            results = self._search_images(final_query, size)
            for candidate in rank_candidates(results, self.min_width, self.min_height):
                url = str(candidate["image"])
                try:
                    path, width, height = self._download_image(url, index)
                except (DownloadError, requests.RequestException, OSError) as exc:
                    logger.debug("Candidato descartado %s: %s", url, exc)
                    continue
                return Asset(
                    scene=scene,
                    path=path,
                    media_kind="image",
                    width=width,
                    height=height,
                    source_url=url,
                    extra={
                        "provider": "duckduckgo",
                        "query": final_query,
                        "page_url": candidate.get("url", ""),
                        "title": candidate.get("title", ""),
                    },
                )
            logger.debug("Ningún candidato válido para %r", final_query)
        return None

    def _search_images(self, query: str, size: str | None) -> list[dict[str, Any]]:
        """Consulta DDG con reintentos y espaciado de cortesía."""
        ddgs_cls = _load_ddgs()
        if ddgs_cls is None:
            logger.error("Instala 'ddgs' (o 'duckduckgo-search') para buscar imágenes")
            return []
        options: dict[str, Any] = {
            "region": "wt-wt",
            "safesearch": "moderate",
            "max_results": self.max_candidates,
        }
        if size:
            options["size"] = size

        for attempt in range(1, DDG_ATTEMPTS + 1):
            wait = DDG_MIN_INTERVAL_SEC - (time.monotonic() - self._last_ddg_call)
            if wait > 0:
                time.sleep(wait)
            try:
                # Consulta posicional: compatible con ``ddgs`` (query) y
                # ``duckduckgo_search`` (keywords).
                return list(ddgs_cls().images(query, **options) or [])
            except Exception as exc:  # RatelimitException, timeouts, etc.
                logger.warning(
                    "DDG falló para %r (intento %d/%d): %s", query, attempt, DDG_ATTEMPTS, exc
                )
                if attempt < DDG_ATTEMPTS:
                    time.sleep(random.uniform(*DDG_BACKOFF_RANGE_SEC) * attempt)
            finally:
                self._last_ddg_call = time.monotonic()
        return []

    def _download_image(self, url: str, index: int) -> tuple[Path, int, int]:
        """Descarga, valida y normaliza una imagen. Devuelve (ruta, ancho, alto)."""
        part = self._part_path(index)
        try:
            head = self._stream_to_file(url, part, "image", MAX_IMAGE_BYTES)
            if sniff_media_ext(head) in (None, ".mp4"):
                raise DownloadError("el contenido no es una imagen reconocible")

            with Image.open(part) as img:
                img.verify()
            with Image.open(part) as img:
                width, height = img.size
                if width < self.min_width or height < self.min_height:
                    raise DownloadError(f"imagen demasiado pequeña ({width}x{height})")
                fmt = (img.format or "").upper()
                ext = _PASSTHROUGH_FORMATS.get(fmt)
                if ext is None or img.mode not in ("RGB", "RGBA", "L", "LA", "P"):
                    # WebP, GIF (primer fotograma), CMYK, BMP, TIFF... -> PNG
                    ext = ".png"
                    img.seek(0)
                    converted = img.convert("RGBA" if self._has_alpha(img) else "RGB")
                    buffer = io.BytesIO()
                    converted.save(buffer, format="PNG", optimize=True)
                    data: bytes | None = buffer.getvalue()
                else:
                    data = None

            final = self._final_path(index, ext)
            if data is not None:
                part.write_bytes(data)
            os.replace(part, final)
            return final, width, height
        except Exception:
            part.unlink(missing_ok=True)
            raise

    @staticmethod
    def _has_alpha(img: Image.Image) -> bool:
        return img.mode in ("RGBA", "LA", "PA") or (
            img.mode == "P" and "transparency" in img.info
        )

    # ----------------------------------------------------------- Pexels path
    def _fetch_pexels_video(self, scene: Scene, index: int, query: str) -> Asset | None:
        try:
            response = self.session.get(
                PEXELS_VIDEO_SEARCH_URL,
                headers={"Authorization": self.pexels_api_key or ""},
                params={
                    "query": query,
                    "orientation": "portrait",
                    "per_page": self.max_candidates,
                    "size": "medium",
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            videos = response.json().get("videos", []) or []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("Pexels falló para %r: %s", query, exc)
            return None

        for video in videos:
            chosen = pick_pexels_file(video.get("video_files", []) or [])
            if chosen is None:
                continue
            link = str(chosen["link"])
            part = self._part_path(index)
            try:
                head = self._stream_to_file(link, part, "video", MAX_VIDEO_BYTES)
                if sniff_media_ext(head) != ".mp4":
                    raise DownloadError("el contenido no es MP4")
                final = self._final_path(index, ".mp4")
                os.replace(part, final)
            except (DownloadError, requests.RequestException, OSError) as exc:
                part.unlink(missing_ok=True)
                logger.debug("Vídeo descartado %s: %s", link, exc)
                continue
            return Asset(
                scene=scene,
                path=final,
                media_kind="video",
                width=_to_int(chosen.get("width")),
                height=_to_int(chosen.get("height")),
                source_url=link,
                extra={
                    "provider": "pexels",
                    "query": query,
                    "page_url": video.get("url", ""),
                    "duration": video.get("duration"),
                    "author": (video.get("user") or {}).get("name", ""),
                },
            )
        return None

    # ---------------------------------------------------------------- común
    def _stream_to_file(self, url: str, dest: Path, media_kind: str, max_bytes: int) -> bytes:
        """Descarga ``url`` en ``dest`` por bloques. Devuelve los primeros bytes."""
        with self.session.get(url, stream=True, timeout=self.timeout) as response:
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "")
            if _is_rejected_content_type(content_type, media_kind):
                raise DownloadError(f"Content-Type no válido: {content_type!r}")
            declared = _to_int(response.headers.get("Content-Length"))
            if declared is not None and declared > max_bytes:
                raise DownloadError(f"archivo demasiado grande ({declared} bytes)")

            head = b""
            written = 0
            with dest.open("wb") as fh:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if not chunk:
                        continue
                    if len(head) < 32:
                        head += chunk[: 32 - len(head)]
                    written += len(chunk)
                    if written > max_bytes:
                        raise DownloadError(f"descarga supera el límite de {max_bytes} bytes")
                    fh.write(chunk)
        if written == 0:
            raise DownloadError("descarga vacía")
        return head

    def _part_path(self, index: int) -> Path:
        return self.assets_dir / f"broll_{index:03d}.part"

    def _final_path(self, index: int, ext: str) -> Path:
        """Ruta definitiva; elimina restos de ejecuciones previas con otra extensión."""
        stem = f"broll_{index:03d}"
        for stale in self.assets_dir.glob(f"{stem}.*"):
            if stale.suffix != ".part":
                stale.unlink(missing_ok=True)
        return self.assets_dir / f"{stem}{ext}"

    def _write_manifest(self, assets: list[Asset], missing: list[int]) -> Path:
        manifest_path = self.assets_dir.parent / "assets.json"
        payload = {
            "assets": [
                {**asset.to_dict(), "provider": asset.extra.get("provider", "")}
                for asset in assets
            ],
            "missing_scene_ids": missing,
        }
        tmp = manifest_path.with_suffix(".json.part")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, manifest_path)
        logger.info(
            "Manifiesto escrito en %s (%d recursos, %d sin recurso)",
            manifest_path, len(assets), len(missing),
        )
        return manifest_path
