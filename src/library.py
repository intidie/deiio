"""Biblioteca local de GIFs e imágenes de reacción.

La carpeta se indica con ``GIF_LIBRARY_DIR`` en ``.env`` (o ``--library``).
Cada archivo se describe en ``library.json`` (dentro de la misma carpeta):

- **Etiquetado automático:** los archivos nuevos o modificados se describen con
  Gemini (visión, nivel gratuito) a partir de un fotograma. Así el nombre del
  archivo da igual: basta con soltar GIFs en la carpeta.
- Sin ``GEMINI_API_KEY`` se usan como etiquetas las palabras del nombre.
- Lo que se descarga de Giphy se copia a la biblioteca con sus etiquetas, de
  modo que crece sola y las búsquedas repetidas ya no gastan cuota.
- **Usuarios favoritos de GIPHY** (``GIPHY_PRIORITY_USERS``): sus GIFs se
  descargan enteros a la biblioteca (una vez al día se buscan los nuevos) y se
  marcan como favoritos, que el LLM y la búsqueda local eligen antes.
- **Tu humor:** ``estilo.txt`` (en la carpeta) describe con tus palabras qué
  tipo de humor buscas; ``notas.txt`` permite anotar GIFs concretos, una línea
  por archivo: ``nombre_del_archivo.mp4 = cuándo lo usarías``. Ambos se pasan
  al LLM y las notas pesan más que la descripción automática.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

logger = logging.getLogger(__name__)

INDEX_FILENAME = "library.json"
#: Análisis compartido dentro del repo: en otro equipo, los GIFs con el mismo nombre
#: recuperan su descripción sin volver a llamar a Gemini.
SHARED_ANALYSIS = Path(__file__).resolve().parents[1] / "biblioteca" / "analisis_gifs.json"
#: Carpeta por defecto si no hay GIF_LIBRARY_DIR (ignorada por git).
DEFAULT_LIBRARY_DIR = Path(__file__).resolve().parents[1] / "biblioteca_gifs"
_SHARED_FIELDS = ("file", "size", "kind", "title", "emotion", "tags", "description",
                  "use_when", "source", "tagged_by", "tag_version")
STYLE_FILENAME = "estilo.txt"
NOTES_FILENAME = "notas.txt"
#: Sube al cambiar el prompt de etiquetado: los archivos con versión menor se re-etiquetan.
TAG_VERSION = 2
VIDEO_EXTS = {".gif", ".mp4", ".webm", ".mov", ".m4v"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MEDIA_EXTS = VIDEO_EXTS | IMAGE_EXTS
TAG_BATCH_SIZE = 8
FRAME_MAX_SIDE = 320  # por fotograma; la hoja de 3 fotogramas mide ~960 px

_STOPWORDS = {
    "a", "an", "the", "of", "on", "in", "at", "to", "for", "with", "and", "or", "is",
    "gif", "gifs", "meme", "memes", "reaction", "giphy", "mp4", "image", "video",
    "this", "that", "person", "people", "someone", "funny",
}

TAG_PROMPT = """You catalogue reaction GIFs for a Spanish-language meme-heavy reels editor (Instagram/TikTok comment humour, ironic, absurd, internet culture).
You will receive {n} images in order (index 0..{last}). Each image is a strip of up to 3 frames (start, middle, end) of ONE GIF, read left to right, or a single meme image.
For EACH image return:
- "title": 2-5 word english slug describing the reaction (e.g. "picard facepalm", "cat shocked staring")
- "emotion": one or two words (e.g. "disappointment", "smug satisfaction", "awkward confusion")
- "tags": 5-10 english keywords someone would type in GIPHY to find it (reaction, action, character/meme/show if recognisable, mood)
- "description": one short english sentence of what happens across the frames
- "use_when": in SPANISH, 1-2 sentences on the concrete situations or kind of phrase in a narration where this GIF lands as a joke (the irony or subtext, not the literal content). E.g. "Cuando alguien dice algo obvio con mucha seguridad, o tras una mala decisión evidente."
Respond ONLY with JSON: {{"items": [{{"index": 0, "title": "...", "emotion": "...", "tags": ["..."], "description": "...", "use_when": "..."}}]}}"""


@dataclass(slots=True)
class LibraryEntry:
    """Un archivo de la biblioteca con su descripción."""

    file: str
    size: int
    mtime: float
    kind: str  # "video" | "image"
    title: str = ""
    emotion: str = ""
    tags: list[str] = field(default_factory=list)
    description: str = ""
    source: str = "local"  # "local" | "giphy" | "giphy:@usuario" | ...
    tagged_by: str = ""  # "gemini" | "filename" | "giphy"
    favorite: bool = False  # GIF de un usuario favorito de GIPHY
    low_priority: bool = False  # de un creador con marca de agua (GIPHY_LOW_PRIORITY_USERS)
    use_when: str = ""  # en español: situaciones en las que funciona como chiste
    tag_version: int = 0
    notes: str = field(default="", metadata={"transient": True})  # de notas.txt (no se guarda)

    def keywords(self) -> set[str]:
        text = " ".join([Path(self.file).stem, self.title, self.emotion, " ".join(self.tags), self.description, self.notes])
        return keywords(text)

    def catalog_line(self) -> str:
        """Línea compacta para el prompt del LLM."""
        parts = [self.title or Path(self.file).stem]
        if self.emotion:
            parts.append(self.emotion)
        if self.tags:
            parts.append(", ".join(self.tags[:5]))
        if self.notes:
            parts.append("NOTA DEL USUARIO: " + self.notes)
        if self.use_when:
            parts.append("usar: " + self.use_when)
        line = f"{self.file} :: " + " | ".join(parts)
        if self.low_priority:
            return line + " | MARCA DE AGUA"
        return line + " | FAVORITO" if self.favorite else line


def keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower().replace("_", " ").replace("-", " "))
            if w not in _STOPWORDS and len(w) > 1}


def slugify(text: str, max_len: int = 60) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len].rstrip("_") or "gif"


# --------------------------------------------------------------------------- #
# Fotogramas
# --------------------------------------------------------------------------- #
def extract_strip(path: Path) -> Image.Image | None:
    """Tira con 3 fotogramas (inicio, mitad, final) de un GIF/vídeo, o la imagen misma.

    Un solo fotograma pierde la acción (la cara de sorpresa, el giro final...),
    que es justo lo que hace gracioso a un GIF de reacción.
    """
    frames: list[Image.Image] = []
    try:
        if path.suffix.lower() not in IMAGE_EXTS:
            import av

            with av.open(str(path)) as container:
                for i, frame in enumerate(container.decode(video=0)):
                    frames.append(frame.to_image().convert("RGB"))
                    if i >= 300:  # tope: los GIFs de reacción duran pocos segundos
                        break
    except Exception as exc:  # noqa: BLE001
        logger.debug("No se pudieron leer fotogramas de %s: %s", path.name, exc)
        frames = []
    if len(frames) < 3:
        single = extract_frame(path)
        return None if single is None else _fit(single)
    picks = [frames[int(len(frames) * p)] for p in (0.1, 0.5, 0.9)]
    picks = [_fit(f) for f in picks]
    height = max(f.height for f in picks)
    strip = Image.new("RGB", (sum(f.width for f in picks) + 8 * 2, height), "white")
    x = 0
    for frame in picks:
        strip.paste(frame, (x, 0))
        x += frame.width + 8
    return strip


def _fit(img: Image.Image) -> Image.Image:
    img = img.copy()
    img.thumbnail((FRAME_MAX_SIDE, FRAME_MAX_SIDE))
    return img


def extract_frame(path: Path) -> Image.Image | None:
    """Fotograma representativo (~40% del clip) de un GIF/vídeo, o la imagen misma."""
    try:
        if path.suffix.lower() in IMAGE_EXTS:
            with Image.open(path) as img:
                img.seek(0)
                return img.convert("RGB")
        import av

        frames: list[Image.Image] = []
        with av.open(str(path)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i % 3 == 0:
                    frames.append(frame.to_image().convert("RGB"))
                if len(frames) >= 30:
                    break
        if frames:
            return frames[int(len(frames) * 0.4)]
    except Exception as exc:  # noqa: BLE001 - archivo dañado o formato raro
        logger.debug("No se pudo extraer fotograma de %s: %s", path.name, exc)
    try:  # último recurso para GIF: Pillow
        with Image.open(path) as img:
            img.seek(0)
            return img.convert("RGB")
    except Exception:  # noqa: BLE001
        return None


TAG_FALLBACK_MODEL = os.environ.get("GEMINI_TAG_FALLBACK_MODEL", "gemini-flash-lite-latest")


def _is_overloaded(exc: Exception) -> bool:
    """503/500/timeout de Gemini: servidor saturado, no un error de la petición."""
    import openai

    return isinstance(exc, (openai.APITimeoutError, openai.InternalServerError, openai.APIConnectionError))


def _to_data_uri(img: Image.Image) -> str:
    img = img.copy()
    img.thumbnail((FRAME_MAX_SIDE * 3 + 16, FRAME_MAX_SIDE))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


# --------------------------------------------------------------------------- #
# Biblioteca
# --------------------------------------------------------------------------- #
class GifLibrary:
    """Índice de la carpeta de GIFs con búsqueda por palabras clave."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index_path = self.folder / INDEX_FILENAME
        self.entries: dict[str, LibraryEntry] = {}
        #: Estado de la sincronización de usuarios de GIPHY: {usuario: {"synced": ts, "ids": [...]}}.
        self.giphy_users: dict[str, dict[str, Any]] = {}
        self._load_index()

    @classmethod
    def from_env(cls, override: Path | None = None) -> "GifLibrary | None":
        folder = override or (Path(os.environ["GIF_LIBRARY_DIR"]) if os.environ.get("GIF_LIBRARY_DIR") else None)
        if folder is None:
            folder = DEFAULT_LIBRARY_DIR  # instalación nueva: carpeta dentro del repo
            logger.info("GIF_LIBRARY_DIR no definido: se usa %s", folder)
        return cls(Path(folder).expanduser())

    # ---------------------------------------------------------- índice
    def _load_index(self) -> None:
        if not self.index_path.is_file():
            return
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            for item in data.get("entries", []):
                entry = LibraryEntry(**{k: v for k, v in item.items() if k in LibraryEntry.__slots__ and k != "notes"})
                self.entries[entry.file] = entry
            self.giphy_users = dict(data.get("giphy_users") or {})
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("library.json ilegible (%s); se reconstruye", exc)
            self.entries = {}

    def save(self) -> None:
        payload = {
            "giphy_users": self.giphy_users,
            "entries": [
                {k: v for k, v in asdict(e).items() if k != "notes"}
                for e in sorted(self.entries.values(), key=lambda e: e.file.lower())
            ],
        }
        tmp = self.index_path.with_suffix(".json.part")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.index_path)

    def scan(self) -> list[LibraryEntry]:
        """Sincroniza el índice con la carpeta. Devuelve las entradas sin etiquetar."""
        present: set[str] = set()
        for path in sorted(self.folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in MEDIA_EXTS:
                continue
            stat = path.stat()
            present.add(path.name)
            entry = self.entries.get(path.name)
            if entry is None or entry.size != stat.st_size or abs(entry.mtime - stat.st_mtime) > 1:
                self.entries[path.name] = LibraryEntry(
                    file=path.name,
                    size=stat.st_size,
                    mtime=stat.st_mtime,
                    kind="video" if path.suffix.lower() in VIDEO_EXTS else "image",
                    source=entry.source if entry else "local",
                    favorite=entry.favorite if entry else False,
                )
                if entry is None:
                    self._apply_shared(self.entries[path.name])
        for gone in set(self.entries) - present:
            del self.entries[gone]
        self._load_notes()
        from .sources import giphy_priority_users

        self.mark_favorites(giphy_priority_users())
        return [e for e in self.entries.values() if e.tag_version < TAG_VERSION]

    def _load_notes(self) -> None:
        """Lee ``notas.txt``: una línea ``archivo = nota`` por GIF (``#`` para comentarios)."""
        path = self.folder / NOTES_FILENAME
        if not path.is_file():
            path.write_text(
                "# Notas sobre GIFs concretos: una línea por archivo.\n"
                "# Formato:  nombre_del_archivo.mp4 = cuándo lo usarías / por qué es gracioso\n"
                "# Ejemplo:  michael_scott_no__giphy_abc123.mp4 = cuando alguien propone algo absurdo\n",
                encoding="utf-8",
            )
            return
        by_name = {e.file.lower(): e for e in self.entries.values()}
        by_name.update({Path(e.file).stem.lower(): e for e in self.entries.values()})
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, note = (part.strip() for part in line.split("=", 1))
            entry = by_name.get(name.lower())
            if entry is not None:
                entry.notes = note
            else:
                logger.warning("notas.txt: no existe el archivo %r", name)

    def style_notes(self) -> str:
        """Texto de ``estilo.txt`` (tu tipo de humor), sin comentarios. Lo crea con una plantilla."""
        path = self.folder / STYLE_FILENAME
        if not path.is_file():
            path.write_text(
                "# Describe aquí tu humor con tus palabras; la IA lo leerá antes de elegir cada GIF.\n"
                "# Las líneas que empiezan por # se ignoran. Ejemplos:\n"
                "# - Humor irónico y absurdo, nada de GIFs de oficina genéricos.\n"
                "# - Cuando digo una cifra exagerada, pon algo de shock o de dinero volando.\n"
                "# - Me gustan los GIFs de reacción raros, de nicho, tipo Wojak o caras de internet.\n",
                encoding="utf-8",
            )
            return ""
        lines = [ln for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        return "\n".join(lines).strip()

    def refresh(self, use_gemini: bool = True) -> None:
        """Escanea la carpeta y etiqueta lo nuevo (Gemini si hay clave; si no, el nombre)."""
        pending = self.scan()
        if pending:
            tagged = 0
            if use_gemini and os.environ.get("GEMINI_API_KEY"):
                logger.info("Biblioteca: describiendo %d GIF(s) con Gemini (3 fotogramas por GIF)...", len(pending))
                tagged = self._tag_with_gemini(pending)
            for entry in pending:
                if not entry.tagged_by or (entry.tag_version < TAG_VERSION and entry.tagged_by == "filename"):
                    entry.tags = sorted(keywords(Path(entry.file).stem))
                    entry.title = " ".join(entry.tags[:5])
                    entry.tagged_by = "filename"
            logger.info(
                "Biblioteca: %d archivo(s) nuevo(s); %d etiquetado(s) con Gemini, %d por nombre",
                len(pending), tagged, len(pending) - tagged,
            )
        self.save()
        self.export_shared()
        logger.info("Biblioteca: %d archivos en %s", len(self.entries), self.folder)

    # ---------------------------------------------------------- análisis compartido (repo)
    def _shared(self) -> dict[str, dict[str, Any]]:
        if not hasattr(self, "_shared_cache"):
            self._shared_cache: dict[str, dict[str, Any]] = {}
            try:
                data = json.loads(SHARED_ANALYSIS.read_text(encoding="utf-8"))
                self._shared_cache = {item["file"]: item for item in data.get("gifs", []) if item.get("file")}
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return self._shared_cache

    def _apply_shared(self, entry: LibraryEntry) -> None:
        """Recupera la descripción de un GIF ya analizado en otro equipo (mismo nombre)."""
        item = self._shared().get(entry.file)
        if not item or item.get("kind", entry.kind) != entry.kind:
            return
        for key in ("title", "emotion", "description", "use_when", "source", "tagged_by"):
            setattr(entry, key, str(item.get(key) or getattr(entry, key)))
        entry.tags = list(item.get("tags") or [])
        entry.tag_version = int(item.get("tag_version") or 0)

    def export_shared(self) -> None:
        """Guarda en el repo el análisis de Gemini (se suma a lo que ya hubiera)."""
        merged = dict(self._shared())
        for entry in self.entries.values():
            if entry.tagged_by == "gemini":
                merged[entry.file] = {k: v for k, v in asdict(entry).items() if k in _SHARED_FIELDS}
        if merged == self._shared() and SHARED_ANALYSIS.is_file():
            return
        try:
            SHARED_ANALYSIS.parent.mkdir(parents=True, exist_ok=True)
            payload = {"gifs": sorted(merged.values(), key=lambda item: item["file"].lower())}
            SHARED_ANALYSIS.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            self._shared_cache = merged
        except OSError as exc:
            logger.debug("No se pudo guardar el análisis compartido: %s", exc)

    def _tag_with_gemini(self, entries: list[LibraryEntry]) -> int:
        """Describe los archivos con Gemini en lotes. Devuelve cuántos se etiquetaron."""
        from .analyzer import GeminiProvider, _retry_delay

        try:
            provider = GeminiProvider()
        except RuntimeError as exc:
            logger.warning("Etiquetado automático desactivado: %s", exc)
            return 0

        tagged = 0
        for start in range(0, len(entries), TAG_BATCH_SIZE):
            batch = entries[start:start + TAG_BATCH_SIZE]
            frames = [(e, extract_strip(self.folder / e.file)) for e in batch]
            frames = [(e, f) for e, f in frames if f is not None]
            if not frames:
                continue
            content: list[dict[str, Any]] = [{
                "type": "text",
                "text": TAG_PROMPT.format(n=len(frames), last=len(frames) - 1),
            }]
            content += [{"type": "image_url", "image_url": {"url": _to_data_uri(f)}} for _, f in frames]
            logger.info("Etiquetando con Gemini %d-%d de %d...", start + 1, start + len(batch), len(entries))

            data: dict[str, Any] | None = None
            last_exc: Exception | None = None
            for attempt in range(1, 5):
                try:
                    response = provider.client.with_options(max_retries=0, timeout=90).chat.completions.create(
                        model=provider.model,
                        messages=[{"role": "user", "content": content}],
                        response_format={"type": "json_object"},
                    )
                    data = provider._parse_json(response.choices[0].message.content or "")
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if provider._handle_model_not_found(exc):
                        continue
                    if _is_overloaded(exc) and provider.model != TAG_FALLBACK_MODEL:
                        # gemini-flash-latest se satura a menudo (503 / timeout); la versión lite aguanta.
                        logger.info("Gemini %s saturado; etiquetando con %s", provider.model, TAG_FALLBACK_MODEL)
                        provider.model = TAG_FALLBACK_MODEL
                        continue
                    fatal = provider._translate_error(exc)
                    if fatal is not None:
                        logger.warning("Etiquetado automático desactivado: %s", fatal)
                        return tagged
                    time.sleep(_retry_delay(exc, attempt))
            if data is None:
                logger.warning("Gemini no pudo etiquetar este lote (%s); se usará el nombre", last_exc)
                continue

            for item in data.get("items") or []:
                try:
                    entry = frames[int(item.get("index", -1))][0]
                except (IndexError, TypeError, ValueError):
                    continue
                entry.title = str(item.get("title", "")).strip()
                entry.emotion = str(item.get("emotion", "")).strip()
                entry.tags = [str(t).strip().lower() for t in (item.get("tags") or []) if str(t).strip()][:12]
                entry.description = str(item.get("description", "")).strip()
                entry.use_when = str(item.get("use_when", "")).strip()
                entry.tagged_by = "gemini"
                entry.tag_version = TAG_VERSION
                tagged += 1
            self.save()  # guarda el progreso por si se interrumpe
        return tagged

    # ---------------------------------------------------------- usuarios de GIPHY
    def sync_giphy_users(self, users: list[str], api_key: str, max_age_hours: float = 24.0) -> int:
        """Descarga a la biblioteca todos los GIFs de ``users`` (búsqueda ``@usuario`` de GIPHY).

        Solo consulta la API si han pasado ``max_age_hours`` desde la última vez,
        y solo descarga los GIFs que aún no tiene. Devuelve cuántos descargó.
        """
        import requests

        from .sources import giphy_best_mp4

        session = requests.Session()
        added = 0
        favorites = {u.lower() for u in users}
        for user in users:
            state = self.giphy_users.setdefault(user.lower(), {"synced": 0, "ids": []})
            if time.time() - float(state.get("synced", 0)) < max_age_hours * 3600:
                continue
            known = set(state.get("ids") or [])
            items: list[dict[str, Any]] = []
            offset, total = 0, None
            try:
                while total is None or offset < min(total, 4999):
                    response = session.get("https://api.giphy.com/v1/gifs/search", params={
                        "api_key": api_key, "q": f"@{user}", "limit": 50, "offset": offset,
                    }, timeout=30)
                    response.raise_for_status()
                    data = response.json()
                    page = [it for it in data.get("data") or [] if str(it.get("username", "")).lower() in favorites]
                    items += page
                    total = int((data.get("pagination") or {}).get("total_count") or 0)
                    offset += 50
                    if not data.get("data"):
                        break
            except (requests.RequestException, ValueError) as exc:
                logger.warning("GIPHY @%s: no se pudo listar sus GIFs (%s)", user, exc)
                continue
            if not items and total == 0:
                logger.warning(
                    "GIPHY @%s: la API no devuelve GIFs (el perfil debe ser público y verificado). "
                    "Descarga sus GIFs a mano a la carpeta de la biblioteca.", user,
                )
            new = [it for it in items if str(it.get("id")) not in known]
            if new:
                logger.info("GIPHY @%s: descargando %d GIF(s) nuevo(s) a la biblioteca...", user, len(new))
            for item in new:
                rendition = giphy_best_mp4(item)
                if rendition is None:
                    continue
                title = re.sub(r"\s*(gif|by \S+)\s*$", "", str(item.get("title", "")), flags=re.I).strip()
                dest = self.folder / f"{slugify(title or 'gif', 50)}__giphy_{slugify(str(item['id']), 24)}.mp4"
                try:
                    if not dest.exists():
                        response = session.get(rendition["mp4"], timeout=60)
                        response.raise_for_status()
                        dest.write_bytes(response.content)
                except (requests.RequestException, OSError) as exc:
                    logger.debug("GIPHY @%s: fallo al descargar %s: %s", user, item.get("id"), exc)
                    continue
                stat = dest.stat()
                self.entries[dest.name] = LibraryEntry(
                    file=dest.name, size=stat.st_size, mtime=stat.st_mtime, kind="video",
                    title=title, tags=sorted(keywords(title))[:12],
                    source=f"giphy:@{user.lower()}", favorite=True,
                    # Sin 'tagged_by': refresh() lo describirá con Gemini (los títulos de GIPHY son pobres).
                )
                known.add(str(item["id"]))
                added += 1
            state["ids"] = sorted(known)
            state["synced"] = time.time()
            self.save()
        self.mark_favorites(users)
        return added

    def mark_favorites(self, users: list[str]) -> None:
        """Favoritos: lo descargado de esos usuarios y los archivos cuyo nombre los menciona
        (p. ej. "Itsburger010 GIF.gif" bajado a mano)."""
        from .sources import giphy_low_priority_users

        names = [u.lower() for u in users]
        low = giphy_low_priority_users()

        def belongs(entry: LibraryEntry, users_: list[str]) -> bool:
            from_user = entry.source.startswith("giphy:@") and entry.source[7:] in users_
            return from_user or any(n in entry.file.lower() for n in users_)

        for entry in self.entries.values():
            if belongs(entry, names):
                entry.favorite = True
            entry.low_priority = bool(low) and belongs(entry, low)

    # ---------------------------------------------------------- consulta
    def catalog(self, limit: int = 600, creators_only: bool = False) -> list[str]:
        """Líneas para que el LLM elija un archivo por su nombre exacto (favoritos primero).

        ``creators_only``: solo los creadores favoritos sin marca de agua (tono serio).
        """
        entries = [e for e in self.entries.values()
                   if not creators_only or (e.favorite and not e.low_priority)]
        ordered = sorted(entries, key=lambda e: (e.low_priority, not e.favorite, e.file.lower()))
        return [e.catalog_line() for e in ordered][:limit]

    def path_of(self, name: str) -> Path | None:
        """Ruta de un archivo por nombre exacto (sin distinguir mayúsculas)."""
        if not name:
            return None
        lowered = name.strip().lower()
        for entry in self.entries.values():
            if entry.file.lower() == lowered or Path(entry.file).stem.lower() == lowered:
                path = self.folder / entry.file
                return path if path.is_file() else None
        return None

    def search(self, query: str, exclude: Iterable[str] = (), limit: int = 5, min_score: float = 0.5) -> list[Path]:
        """Archivos ordenados por coincidencia de palabras con la consulta."""
        wanted = keywords(query)
        if not wanted:
            return []
        excluded = {x.lower() for x in exclude}
        scored: list[tuple[float, str]] = []
        for entry in self.entries.values():
            if entry.file.lower() in excluded:
                continue
            words = entry.keywords()
            common = wanted & words
            if not common:
                continue
            # Fracción de la consulta cubierta; las etiquetas/título pesan más que la descripción.
            strong = keywords(" ".join([entry.title, " ".join(entry.tags), Path(entry.file).stem]))
            score = len(common) / len(wanted) + 0.5 * len(wanted & strong) / len(wanted)
            if entry.low_priority:
                score -= 0.4  # marca de agua: solo si coincide claramente mejor
            elif entry.favorite:
                score += 0.3  # los GIFs de los usuarios favoritos ganan en igualdad de condiciones
            scored.append((score, entry.file))
        scored.sort(reverse=True)
        return [self.folder / name for score, name in scored[:limit] if score >= min_score]

    # ---------------------------------------------------------- crecer
    def add_downloaded(self, src: Path, query: str, provider: str, title: str = "", item_id: str = "") -> Path | None:
        """Copia a la biblioteca un recurso descargado (p. ej. de Giphy) con sus etiquetas."""
        try:
            base = slugify(f"{query} {title}".strip())
            suffix = f"__{provider}_{slugify(item_id, 24)}" if item_id else f"__{provider}"
            dest = self.folder / f"{base}{suffix}{src.suffix.lower()}"
            if dest.exists():
                return dest
            shutil.copy2(src, dest)
            stat = dest.stat()
            tags = sorted(keywords(f"{query} {title}"))
            self.entries[dest.name] = LibraryEntry(
                file=dest.name, size=stat.st_size, mtime=stat.st_mtime,
                kind="video" if dest.suffix.lower() in VIDEO_EXTS else "image",
                title=title or query, tags=tags[:12], description=f"{provider} result for '{query}'",
                source=provider, tagged_by=provider,
            )
            self.save()
            return dest
        except OSError as exc:
            logger.debug("No se pudo guardar en la biblioteca %s: %s", src, exc)
            return None
