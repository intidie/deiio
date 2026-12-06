"""Descarga de recursos visuales (memes, imágenes y vídeo stock) para cada escena.

Para cada escena se recorre la cadena de fuentes de su ``visual_type`` (ver
:mod:`src.sources`; por defecto ``meme``: Giphy → Klipy → Imgflip → webs de memes
→ DuckDuckGo) y se descarga el primer candidato válido. Las fuentes que
necesitan clave y no la tienen en ``.env`` se saltan solas, así que sin ninguna
clave todo funciona con DuckDuckGo.

Los archivos se nombran ``broll_XXX.ext`` según la posición cronológica de la
escena, de modo que la numeración coincide siempre con ``scenes.json`` aunque
falte alguno. Los GIF llegan como MP4 (Premiere los maneja mejor que los .gif).
"""

from __future__ import annotations

import io
import json
import logging
import os
import math
import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import requests
from PIL import Image

from .models import Asset, Scene

if TYPE_CHECKING:
    from .library import GifLibrary
from .sources import (
    SOURCE_CLASSES,
    Candidate,
    GiphySource,
    MediaSource,
    resolve_chain,
    simplify_query,
    to_int,
)

logger = logging.getLogger(__name__)

_SECRET_PARAM = re.compile(r"((?:api_)?key|token)=[^&\s]+", re.IGNORECASE)


def _safe(exc: Exception) -> str:
    """Mensaje del error sin claves de API (las URLs de Giphy, Pixabay... las llevan)."""
    return _SECRET_PARAM.sub(r"\1=***", str(exc))

#: Búsquedas de respaldo en los tonos serios si la del LLM no da resultados.
SERIOUS_FALLBACK_QUERIES: tuple[str, ...] = (
    "stock market", "money", "finance", "economy", "business", "investing", "bank", "wall street",
)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024
CHUNK_SIZE = 64 * 1024

# Formatos que Premiere importa sin problemas; el resto se convierte a PNG.
_PASSTHROUGH_FORMATS: dict[str, str] = {"JPEG": ".jpg", "PNG": ".png"}


# --------------------------------------------------------------------------- #
# Helpers puros (testeables sin red)
# --------------------------------------------------------------------------- #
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


def probe_video(path: Path) -> tuple[int | None, int | None, float | None]:
    """Devuelve (ancho, alto, duración en s) de un vídeo usando PyAV, o ``None`` si falla."""
    try:
        import av

        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            width = stream.codec_context.width or None
            height = stream.codec_context.height or None
            if stream.duration and stream.time_base:
                duration = float(stream.duration * stream.time_base)
            elif container.duration:
                duration = container.duration / 1_000_000
            else:
                duration = None
            return width, height, duration
    except Exception as exc:  # noqa: BLE001 - PyAV ausente o archivo raro
        logger.debug("No se pudo analizar %s: %s", path, exc)
        return None, None, None


# --------------------------------------------------------------------------- #
# Fetcher
# --------------------------------------------------------------------------- #
def is_static(asset: Asset) -> bool:
    """True si el recurso no se mueve: imagen, GIF de un fotograma o fotogramas casi idénticos."""
    if asset.media_kind == "image":
        return True
    try:
        import av
        from PIL import ImageChops, ImageStat

        first = None
        count = 0
        with av.open(str(asset.path)) as container:
            for frame in container.decode(video=0):
                img = frame.to_image().convert("L").resize((64, 64))
                count += 1
                if first is None:
                    first = img
                elif ImageStat.Stat(ImageChops.difference(first, img)).mean[0] > 3.0:
                    return False
                if count >= 90:
                    break
        return True
    except Exception as exc:  # noqa: BLE001 - si no se puede leer, se trata como animado
        logger.debug("No se pudo analizar el movimiento de %s: %s", asset.path, exc)
        return False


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
        library: "GifLibrary | None" = None,
        tone: str = "humor",
    ) -> None:
        self._load_dotenv()
        #: "humor" = biblioteca y creadores favoritos; "serio" = GIFs genéricos y vídeo stock.
        self.tone = tone
        if tone == "ultra_serio":
            library = None
        self.library = library
        self._search_cache: dict[tuple[str, str, str], list[Candidate]] = {}
        self._used_urls: set[str] = set()
        self._recent_library: list[str] = []
        #: Si > 0, un recurso sin movimiento que dure más se reparte con otros GIFs.
        self.static_max_sec: float = 0.0
        self._library_uses: dict[str, int] = {}
        #: Con Giphy limitado a los favoritos, la biblioteca no puede fallar: siempre devuelve algo.
        from .sources import giphy_only_favorites, giphy_priority_users

        self.library_last_resort = bool(
            tone == "humor" and library is not None and giphy_priority_users() and giphy_only_favorites())
        self._favorite_users = set(giphy_priority_users()) if tone == "humor" else set()
        self.assets_dir = Path(assets_dir)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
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
        self._sources: dict[str, MediaSource] = {}
        self._failed_sources: set[str] = set()
        if pexels_api_key is not None:
            self._source("pexels").api_key = pexels_api_key.strip()
        self._log_available_sources()

    @staticmethod
    def _load_dotenv() -> None:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:  # pragma: no cover - dependencia opcional
            logger.debug("python-dotenv no disponible; se usa solo el entorno")

    def _source(self, name: str) -> MediaSource:
        if name not in self._sources:
            source = SOURCE_CLASSES[name](self.session, self.timeout, self.max_candidates)
            # Las imágenes generales usan el mínimo del fetcher; las de memes/GIF el suyo.
            if source.min_width >= 600:
                source.min_width, source.min_height = self.min_width, self.min_height
            if self.tone != "humor" and isinstance(source, GiphySource):
                from .sources import giphy_priority_users

                source.generic_only = True
                source.exclude_users = frozenset(giphy_priority_users())
                source.no_humor = self.tone == "ultra_serio"
            self._sources[name] = source
        return self._sources[name]

    def _log_available_sources(self) -> None:
        types = {"humor": ("meme", "image", "stock_video"), "serio": ("meme", "image")}.get(self.tone, ("meme",))
        for visual_type in types:
            chain = resolve_chain(visual_type, self.tone)
            active = [n for n in chain if self._source(n).available]
            skipped = [n for n in chain if not self._source(n).available]
            message = f"Fuentes {visual_type}: {' -> '.join(active) or '(ninguna)'}"
            if skipped:
                keys = sorted({self._source(n).env_key or "" for n in skipped})
                message += f"  (sin clave: {', '.join(skipped)}; añade {', '.join(keys)} en .env)"
            logger.info(message)

    # ------------------------------------------------------------------ API
    def fetch_all(self, scenes: list[Scene]) -> list[Asset]:
        """Descarga los recursos de todas las escenas y escribe ``assets.json``."""
        ordered = sorted(scenes, key=lambda s: (s.start_sec, s.id))
        total = len(ordered)
        assets: list[Asset] = []
        missing: list[int] = []
        index = 0
        queue = list(ordered)
        split_rests: set[int] = set()
        while queue:
            scene = queue.pop(0)
            index += 1
            try:
                asset = self.fetch_scene(scene, index)
            except Exception:  # la pipeline nunca debe caer por una escena
                logger.exception("Error inesperado en la escena %s", scene.id)
                asset = None
            if asset is None and scene.id in split_rests and assets:
                # No hubo con qué sustituir la imagen fija: se queda todo el fragmento.
                assets[-1].scene = replace(assets[-1].scene, end_sec=scene.end_sec)
                total -= 1
                index -= 1
                continue
            if asset is None:
                missing.append(scene.id)
                logger.warning(
                    '[%d/%d] %s: "%s" -> SIN RECURSO',
                    index, total, scene.visual_type, scene.search_query,
                )
                continue
            static = self.static_max_sec > 0 and is_static(asset)
            if static and scene.duration > self.static_max_sec * 1.4:
                # Sin movimiento: se queda solo un trozo y el resto pasa a otros GIFs.
                pieces = math.ceil(scene.duration / self.static_max_sec)
                step = scene.duration / pieces
                cut = round(scene.start_sec + step, 3)
                rest = replace(scene, id=scene.id * 100 + 1, start_sec=cut, asset_hint="")
                asset.scene = replace(scene, end_sec=cut)
                queue.insert(0, rest)
                split_rests.add(rest.id)
                total += 1
            assets.append(asset)
            logger.info(
                '[%d/%d] %s: "%s" -> %s (%s%s)',
                index, total, scene.visual_type, scene.search_query,
                asset.path.name, asset.extra.get("provider", "?"), ", estático" if static else "",
            )
        self._write_manifest(assets, missing)
        return assets

    def fetch_scene(self, scene: Scene, index: int) -> Asset | None:
        """Obtiene el recurso de una escena; ``None`` si ninguna fuente dio resultado."""
        query = scene.search_query.strip() or scene.text_segment.strip()
        if not query:
            logger.warning("Escena %s sin search_query; se omite", scene.id)
            return None

        # Tono serio: la biblioteca solo para los GIFs de creadores que eligió el análisis.
        if self.library is not None and (self.tone == "humor" or scene.asset_hint):
            asset = self._from_library(scene, index, query)
            if asset is not None:
                return asset

        for name in resolve_chain(scene.visual_type, self.tone):
            source = self._source(name)
            if not source.available or name in self._failed_sources:
                continue
            for attempt_query in self._query_variants(query):
                try:
                    candidates = self._cached_search(source, attempt_query, scene.visual_type)
                except requests.HTTPError as exc:
                    status = exc.response.status_code if exc.response is not None else None
                    if status in (401, 403):
                        # Clave inválida: no tiene sentido volver a intentarlo en esta ejecución.
                        logger.warning("%s rechazó la clave (HTTP %s); se desactiva", name, status)
                        self._failed_sources.add(name)
                    elif status == 429:
                        # Cuota agotada (Giphy gratis: 100 búsquedas/hora): se usan las demás fuentes.
                        logger.warning("%s: límite de peticiones agotado (HTTP 429); se desactiva en esta ejecución", name)
                        self._failed_sources.add(name)
                    else:
                        logger.warning("%s falló para %r: %s", name, attempt_query, _safe(exc))
                    break
                except (requests.RequestException, ValueError) as exc:
                    logger.warning("%s falló para %r: %s", name, attempt_query, _safe(exc))
                    break
                asset = self._download_first(scene, index, candidates, attempt_query, source)
                if asset is not None:
                    return asset
                logger.debug("%s: ningún candidato válido para %r", name, attempt_query)
        return None

    # ------------------------------------------------------------ biblioteca
    def _from_library(self, scene: Scene, index: int, query: str) -> Asset | None:
        """Copia a assets/ el GIF de la biblioteca elegido por el LLM o el que mejor coincide."""
        assert self.library is not None
        recent = self._recent_library[-2:]  # evita el mismo GIF en escenas seguidas
        options: list[Path] = []
        hinted = self.library.path_of(scene.asset_hint) if scene.asset_hint else None
        if hinted is not None and hinted.name not in recent:
            options.append(hinted)
        if self.tone != "humor":
            # Solo creadores favoritos: si el elegido acaba de salir, el favorito menos usado.
            options += self._least_used_favorites(exclude=recent + [p.name for p in options])
        else:
            options += self.library.search(query, exclude=recent + [p.name for p in options], limit=3)
        if self.library_last_resort:
            # Sin GIFs genéricos: el más parecido aunque coincida poco y, si nada coincide,
            # el favorito menos usado. Así nunca se recurre a Giphy genérico.
            options += self.library.search(query, exclude=recent + [p.name for p in options], limit=3, min_score=0.0)
            options += self._least_used_favorites(exclude=recent + [p.name for p in options])
        for path in options:
            try:
                final = self._final_path(index, path.suffix.lower())
                shutil.copy2(path, final)
            except OSError as exc:
                logger.debug("No se pudo copiar %s: %s", path, exc)
                continue
            is_video = path.suffix.lower() in (".gif", ".mp4", ".webm", ".mov", ".m4v")
            if is_video:
                width, height, duration = probe_video(final)
            else:
                with Image.open(final) as img:
                    (width, height), duration = img.size, None
            self._recent_library.append(path.name)
            self._library_uses[path.name] = self._library_uses.get(path.name, 0) + 1
            extra = {"provider": "biblioteca", "query": query, "library_file": path.name}
            if duration:
                extra["duration_sec"] = round(duration, 3)
            return Asset(
                scene=scene, path=final, media_kind="video" if is_video else "image",
                width=width, height=height, source_url=str(path), extra=extra,
            )
        return None

    def _least_used_favorites(self, exclude: list[str]) -> list[Path]:
        assert self.library is not None
        pool = [e for e in self.library.entries.values() if e.file not in exclude]
        favorites = [e for e in pool if e.favorite and not e.low_priority] or [e for e in pool if e.favorite] or pool
        favorites.sort(key=lambda e: (self._library_uses.get(e.file, 0), e.file))
        return [self.library.folder / e.file for e in favorites[:2]]

    def _cached_search(self, source: MediaSource, query: str, visual_type: str) -> list[Candidate]:
        """Una búsqueda por consulta y ejecución; las repeticiones rotan a resultados no usados."""
        key = (source.name, query.lower(), visual_type)
        if key not in self._search_cache:
            self._search_cache[key] = source.search(query, visual_type)
        return [c for c in self._search_cache[key] if c.url not in self._used_urls]

    # ------------------------------------------------------------ descarga
    def _query_variants(self, query: str) -> list[str]:
        simple = simplify_query(query)
        variants = [query] if simple == query else [query, simple]
        if self.tone != "humor":
            # Giphy busca casi literal: "1987 stock market" da 0 y "stock market" da muchos.
            words = [w for w in simple.split() if not w.isdigit()]
            variants += [" ".join(words[-2:]), " ".join(words[:2])]
            variants += sorted((w for w in words if len(w) > 3), key=len, reverse=True)
            # Último recurso: un tema financiero genérico distinto cada vez.
            self._fallback_turn = getattr(self, "_fallback_turn", 0) + 1
            k = self._fallback_turn % len(SERIOUS_FALLBACK_QUERIES)
            variants += list(SERIOUS_FALLBACK_QUERIES[k:] + SERIOUS_FALLBACK_QUERIES[:k])
        seen: set[str] = set()
        return [v for v in variants if v and not (v in seen or seen.add(v))]

    def _download_first(
        self,
        scene: Scene,
        index: int,
        candidates: list[Candidate],
        query: str,
        source: MediaSource,
    ) -> Asset | None:
        for candidate in candidates:
            try:
                if candidate.media_kind == "video":
                    path, width, height, duration = self._download_video(candidate, index)
                else:
                    path, width, height = self._download_image(
                        candidate.url, index, source.min_width, source.min_height
                    )
                    duration = None
            except (DownloadError, requests.RequestException, OSError) as exc:
                logger.debug("Candidato descartado %s: %s", candidate.url, exc)
                continue
            extra = {
                "provider": candidate.provider,
                "query": query,
                "page_url": candidate.page_url,
                "title": candidate.title,
                **candidate.extra,
            }
            if duration:
                extra["duration_sec"] = round(duration, 3)
            self._used_urls.add(candidate.url)
            favorite_user = str(candidate.extra.get("username", "")).lower() in self._favorite_users
            if self.library is not None and candidate.provider == "giphy" and favorite_user:
                # https://giphy.com/gifs/<slug>-<id> o https://giphy.com/gifs/<id>
                last_segment = candidate.page_url.rstrip("/").rsplit("/", 1)[-1] if candidate.page_url else ""
                item_id = last_segment.rsplit("-", 1)[-1]
                self.library.add_downloaded(path, query, candidate.provider, candidate.title, item_id)
            return Asset(
                scene=scene,
                path=path,
                media_kind=candidate.media_kind,
                width=width,
                height=height,
                source_url=candidate.url,
                extra=extra,
            )
        return None

    def _download_image(
        self, url: str, index: int, min_width: int | None = None, min_height: int | None = None
    ) -> tuple[Path, int, int]:
        """Descarga, valida y normaliza una imagen. Devuelve (ruta, ancho, alto)."""
        min_width = self.min_width if min_width is None else min_width
        min_height = self.min_height if min_height is None else min_height
        part = self._part_path(index)
        try:
            head = self._stream_to_file(url, part, "image", MAX_IMAGE_BYTES)
            if sniff_media_ext(head) in (None, ".mp4"):
                raise DownloadError("el contenido no es una imagen reconocible")

            with Image.open(part) as img:
                img.verify()
            with Image.open(part) as img:
                width, height = img.size
                if width < min_width or height < min_height:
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

    def _download_video(
        self, candidate: Candidate, index: int
    ) -> tuple[Path, int | None, int | None, float | None]:
        """Descarga un MP4 y obtiene sus dimensiones y duración reales con PyAV."""
        part = self._part_path(index)
        try:
            head = self._stream_to_file(candidate.url, part, "video", MAX_VIDEO_BYTES)
            if sniff_media_ext(head) != ".mp4":
                raise DownloadError("el contenido no es MP4")
            width, height, duration = probe_video(part)
            final = self._final_path(index, ".mp4")
            os.replace(part, final)
        except Exception:
            part.unlink(missing_ok=True)
            raise
        return (
            final,
            width or candidate.width,
            height or candidate.height,
            duration or candidate.duration_sec,
        )

    @staticmethod
    def _has_alpha(img: Image.Image) -> bool:
        return img.mode in ("RGBA", "LA", "PA") or (
            img.mode == "P" and "transparency" in img.info
        )

    # ---------------------------------------------------------------- común
    def _stream_to_file(self, url: str, dest: Path, media_kind: str, max_bytes: int) -> bytes:
        """Descarga ``url`` en ``dest`` por bloques. Devuelve los primeros bytes."""
        with self.session.get(url, stream=True, timeout=self.timeout) as response:
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "")
            if _is_rejected_content_type(content_type, media_kind):
                raise DownloadError(f"Content-Type no válido: {content_type!r}")
            declared = to_int(response.headers.get("Content-Length"))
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
                {
                    **asset.to_dict(),
                    "provider": asset.extra.get("provider", ""),
                    "page_url": asset.extra.get("page_url", ""),
                    "duration_sec": asset.extra.get("duration_sec"),
                }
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
