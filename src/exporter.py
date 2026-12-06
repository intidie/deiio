"""Exportación de la línea de tiempo a XML de Final Cut Pro 7 (XMEML v4) para Premiere Pro.

Estructura de la secuencia generada:

* Secuencia vertical 1080x1920 a 30 fps (no NTSC), timecode desde 00:00:00:00.
* **V1 (pista de video 1): VACÍA.** Está reservada para el video subtitulado que
  el usuario genera con la herramienta LaFe; basta con arrastrarlo a V1 tras importar.
* **V2 (pista de video 2): todo el B-roll.** Cada asset es un ``clipitem`` colocado
  en los fotogramas exactos de su escena, escalado para cubrir el cuadro (cover) y
  con keyframes de "Basic Motion" (escala / centro) según la animación de la escena.
* **A1 (opcional):** si se pasa ``audio_path``, la voz en off ocupa toda la duración
  para poder alinear el resto del material.

Al importar el XML en Premiere (Archivo > Importar) se crea una secuencia nueva con
el B-roll ya situado en V2.
"""

from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote
from xml.dom import minidom

try:
    from .models import SEQ_FPS, SEQ_HEIGHT, SEQ_WIDTH, Asset
except ImportError:  # ejecución como script suelto (src/ en sys.path)
    from models import SEQ_FPS, SEQ_HEIGHT, SEQ_WIDTH, Asset  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

__all__ = ["export_timeline", "sec_to_frames", "path_to_pathurl"]

ZOOM_FACTOR = 1.15
PAN_OFFSET = 0.08
def _square_size() -> int:
    """Lado del cuadro 1:1 (``GIF_SQUARE_SIZE`` en .env; 1080 = ancho completo)."""
    try:
        value = int(os.environ.get("GIF_SQUARE_SIZE", "1080"))
    except ValueError:
        value = 1080
    return min(max(value, 200), SEQ_WIDTH)


#: Lado del cuadro 1:1 del diseño "square" (centrado en la secuencia vertical).
SQUARE_SIZE = _square_size()
LAYOUTS = ("original", "square", "cover")


def _box() -> tuple[int, int]:
    """Caja máxima del GIF en modo ``original`` (``GIF_MAX_WIDTH`` x ``GIF_MAX_HEIGHT``)."""
    def read(name: str, default: int, top: int) -> int:
        try:
            return min(max(int(os.environ.get(name, default)), 200), top)
        except ValueError:
            return default
    return read("GIF_MAX_WIDTH", SEQ_WIDTH, SEQ_WIDTH), read("GIF_MAX_HEIGHT", SEQ_HEIGHT, SEQ_HEIGHT)


BOX_WIDTH, BOX_HEIGHT = _box()


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def sec_to_frames(sec: float, fps: int = SEQ_FPS) -> int:
    """Convierte segundos a fotogramas (redondeo al más cercano, nunca negativo)."""
    return max(0, int(round(float(sec) * fps)))


def path_to_pathurl(path: Path) -> str:
    """Devuelve una URL ``file://localhost/...`` compatible con Premiere.

    Ejemplo: ``C:\\Users\\PC\\0 deiio\\a.jpg`` -> ``file://localhost/C:/Users/PC/0%20deiio/a.jpg``.
    """
    posix = Path(path).resolve().as_posix().lstrip("/")
    return "file://localhost/" + quote(posix, safe="/:")


def _sub(parent: ET.Element, tag: str, text: str | int | float | None = None) -> ET.Element:
    el = ET.SubElement(parent, tag)
    if text is not None:
        el.text = str(text)
    return el


def _rate(parent: ET.Element, fps: int = SEQ_FPS) -> ET.Element:
    rate = _sub(parent, "rate")
    _sub(rate, "timebase", fps)
    _sub(rate, "ntsc", "FALSE")
    return rate


def _fmt(value: float) -> str:
    """Formatea un float sin ruido (máx. 4 decimales)."""
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def _video_samplecharacteristics(parent: ET.Element, width: int, height: int) -> ET.Element:
    sc = _sub(parent, "samplecharacteristics")
    _rate(sc)
    _sub(sc, "width", width)
    _sub(sc, "height", height)
    _sub(sc, "anamorphic", "FALSE")
    _sub(sc, "pixelaspectratio", "square")
    _sub(sc, "fielddominance", "none")
    return sc


def _audio_samplecharacteristics(parent: ET.Element) -> ET.Element:
    sc = _sub(parent, "samplecharacteristics")
    _sub(sc, "depth", 16)
    _sub(sc, "samplerate", 48000)
    return sc


def _base_scale(width: int | None, height: int | None, fit: bool = False) -> float:
    """Escala (%) para que el asset CUBRA el cuadro 1080x1920 (o QUEPA entero si ``fit``).

    Los memes usan ``fit``: un GIF horizontal recortado a 9:16 pierde el chiste.
    """
    if not width or not height or width <= 0 or height <= 0:
        return 100.0
    ratios = (SEQ_WIDTH / width, SEQ_HEIGHT / height)
    return (min(ratios) if fit else max(ratios)) * 100.0


# ---------------------------------------------------------------------------
# Filtro Basic Motion
# ---------------------------------------------------------------------------

def square_crop(width: int | None, height: int | None) -> tuple[float, float, float, float]:
    """Recorte (izq, der, arriba, abajo) en % del original para dejarlo cuadrado y centrado."""
    if not width or not height or width == height:
        return (0.0, 0.0, 0.0, 0.0)
    if width > height:
        side = (width - height) / 2 / width * 100.0
        return (side, side, 0.0, 0.0)
    side = (height - width) / 2 / height * 100.0
    return (0.0, 0.0, side, side)


def _crop_filter(parent: ET.Element, crop: tuple[float, float, float, float]) -> None:
    """Efecto "Crop" de FCP7 (Premiere lo importa como Recortar), valores en %."""
    filt = _sub(parent, "filter")
    effect = _sub(filt, "effect")
    _sub(effect, "name", "Crop")
    _sub(effect, "effectid", "crop")
    _sub(effect, "effectcategory", "motion")
    _sub(effect, "effecttype", "motion")
    _sub(effect, "mediatype", "video")
    for name, value in zip(("left", "right", "top", "bottom"), crop):
        param = _sub(effect, "parameter")
        _sub(param, "parameterid", name)
        _sub(param, "name", name)
        _sub(param, "valuemin", 0)
        _sub(param, "valuemax", 100)
        _sub(param, "value", _fmt(value))


def _keyframe(parent: ET.Element, when: int, value: float | tuple[float, float]) -> None:
    kf = _sub(parent, "keyframe")
    _sub(kf, "when", when)
    val = _sub(kf, "value")
    if isinstance(value, tuple):
        _sub(val, "horiz", _fmt(value[0]))
        _sub(val, "vert", _fmt(value[1]))
    else:
        val.text = _fmt(value)


def _motion_filter(parent: ET.Element, animation: str, base: float, length: int) -> None:
    """Añade el efecto "Basic Motion" con escala/centro y sus keyframes."""
    zoomed = base * ZOOM_FACTOR
    scale_kfs: tuple[float, float] | None = None
    center_kfs: tuple[tuple[float, float], tuple[float, float]] | None = None
    static_scale = base
    static_center = (0.0, 0.0)

    if animation == "zoom_in":
        scale_kfs = (base, zoomed)
    elif animation == "zoom_out":
        scale_kfs = (zoomed, base)
        static_scale = zoomed
    elif animation == "pan_left":
        static_scale = zoomed
        static_center = (PAN_OFFSET, 0.0)
        center_kfs = ((PAN_OFFSET, 0.0), (-PAN_OFFSET, 0.0))

    filt = _sub(parent, "filter")
    effect = _sub(filt, "effect")
    _sub(effect, "name", "Basic Motion")
    _sub(effect, "effectid", "basic")
    _sub(effect, "effectcategory", "motion")
    _sub(effect, "effecttype", "motion")
    _sub(effect, "mediatype", "video")

    p_scale = _sub(effect, "parameter")
    _sub(p_scale, "parameterid", "scale")
    _sub(p_scale, "name", "Scale")
    _sub(p_scale, "valuemin", 0)
    _sub(p_scale, "valuemax", 1000)
    _sub(p_scale, "value", _fmt(static_scale))
    if scale_kfs is not None:
        _keyframe(p_scale, 0, scale_kfs[0])
        _keyframe(p_scale, length, scale_kfs[1])

    p_center = _sub(effect, "parameter")
    _sub(p_center, "parameterid", "center")
    _sub(p_center, "name", "Center")
    val = _sub(p_center, "value")
    _sub(val, "horiz", _fmt(static_center[0]))
    _sub(val, "vert", _fmt(static_center[1]))
    if center_kfs is not None:
        _keyframe(p_center, 0, center_kfs[0])
        _keyframe(p_center, length, center_kfs[1])


# ---------------------------------------------------------------------------
# Construcción del XML
# ---------------------------------------------------------------------------

def _compute_placements(assets: list[Asset]) -> list[tuple[Asset, int, int]]:
    """Calcula (asset, start, end) en fotogramas, sin solapes y con >= 1 frame."""
    valid: list[Asset] = []
    for asset in assets:
        if not Path(asset.path).is_file():
            logger.warning("Asset inexistente, se omite (escena %s): %s", asset.scene.id, asset.path)
            continue
        valid.append(asset)
    valid.sort(key=lambda a: (a.scene.start_sec, a.scene.end_sec))

    placements: list[tuple[Asset, int, int]] = []
    prev_end = 0
    for asset in valid:
        start = sec_to_frames(asset.scene.start_sec)
        end = sec_to_frames(asset.scene.end_sec)
        if start < prev_end:  # solape (por redondeo o por datos) -> empuja el inicio
            start = prev_end
        if end <= start:
            end = start + 1
        placements.append((asset, start, end))
        prev_end = end
    return placements


def source_frames(asset: Asset) -> int | None:
    """Duración del video fuente en fotogramas (``None`` si es imagen o se desconoce)."""
    if asset.media_kind != "video":
        return None
    duration = asset.extra.get("duration_sec") or asset.extra.get("duration")
    try:
        frames = sec_to_frames(float(duration))
    except (TypeError, ValueError):
        return None
    return frames if frames > 0 else None


def _split_for_loop(asset: Asset, start: int, end: int) -> list[tuple[int, int]]:
    """Trocea [start, end) en tramos de la duración del video para repetirlo en bucle.

    Un GIF convertido a MP4 suele durar 1-3 s; si la escena es más larga se
    repite en lugar de quedar en negro al acabarse el archivo.
    """
    frames = source_frames(asset)
    if frames is None or frames >= end - start:
        return [(start, end)]
    pieces: list[tuple[int, int]] = []
    cursor = start
    while cursor < end:
        piece_end = min(cursor + frames, end)
        pieces.append((cursor, piece_end))
        cursor = piece_end
    return pieces


def _clipitem(
    track: ET.Element,
    index: int,
    asset: Asset,
    start: int,
    end: int,
    file_ids: dict[str, str],
    animate: bool = True,
    layout: str = "cover",
) -> None:
    length = end - start
    path = Path(asset.path)
    width = asset.width or SEQ_WIDTH
    height = asset.height or SEQ_HEIGHT
    file_frames = source_frames(asset) or length

    clip = _sub(track, "clipitem")
    clip.set("id", f"clipitem-{index}")
    _sub(clip, "name", path.name)
    _sub(clip, "enabled", "TRUE")
    _sub(clip, "duration", file_frames)
    _rate(clip)
    _sub(clip, "start", start)
    _sub(clip, "end", end)
    _sub(clip, "in", 0)
    _sub(clip, "out", length)
    if asset.media_kind == "image":
        _sub(clip, "stillframe", "TRUE")

    key = str(path.resolve())
    if key in file_ids:
        ET.SubElement(clip, "file", {"id": file_ids[key]})  # referencia a file ya definido
    else:
        file_id = f"file-{len(file_ids) + 1}"
        file_ids[key] = file_id
        file_el = ET.SubElement(clip, "file", {"id": file_id})
        _sub(file_el, "name", path.name)
        _sub(file_el, "pathurl", path_to_pathurl(path))
        _rate(file_el)
        _sub(file_el, "duration", file_frames)
        media = _sub(file_el, "media")
        video = _sub(media, "video")
        _video_samplecharacteristics(video, width, height)

    source = _sub(clip, "sourcetrack")
    _sub(source, "mediatype", "video")
    _sub(source, "trackindex", 1)

    animation = asset.scene.animation if animate else "static"
    if layout == "original":
        # Proporción original, sin recortes, centrado: lo más grande que quepa en la caja
        # (por defecto 1080 de ancho x 1920 de alto: un GIF horizontal ocupa todo el ancho).
        w, h = asset.width or BOX_WIDTH, asset.height or BOX_WIDTH
        _motion_filter(clip, animation, min(BOX_WIDTH / w, BOX_HEIGHT / h) * 100.0, length)
    elif layout == "square":
        # Cuadro 1:1 de SQUARE_SIZE centrado: el lado corto ocupa 1080 px y el
        # sobrante se recorta a partes iguales (sin deformar).
        short_side = min(asset.width or SQUARE_SIZE, asset.height or SQUARE_SIZE)
        _motion_filter(clip, animation, SQUARE_SIZE / short_side * 100.0, length)
        _crop_filter(clip, square_crop(asset.width, asset.height))
    else:
        fit = asset.scene.visual_type == "meme"
        _motion_filter(clip, animation, _base_scale(asset.width, asset.height, fit=fit), length)


def _audio_track(audio: ET.Element, audio_path: Path, duration: int) -> None:
    track = _sub(audio, "track")
    clip = _sub(track, "clipitem")
    clip.set("id", "clipitem-audio-1")
    _sub(clip, "name", audio_path.name)
    _sub(clip, "enabled", "TRUE")
    _sub(clip, "duration", duration)
    _rate(clip)
    _sub(clip, "start", 0)
    _sub(clip, "end", duration)
    _sub(clip, "in", 0)
    _sub(clip, "out", duration)
    file_el = ET.SubElement(clip, "file", {"id": "file-audio-1"})
    _sub(file_el, "name", audio_path.name)
    _sub(file_el, "pathurl", path_to_pathurl(audio_path))
    _rate(file_el)
    _sub(file_el, "duration", duration)
    media = _sub(file_el, "media")
    a = _sub(media, "audio")
    _audio_samplecharacteristics(a)
    _sub(a, "channelcount", 2)
    source = _sub(clip, "sourcetrack")
    _sub(source, "mediatype", "audio")
    _sub(source, "trackindex", 1)
    _sub(track, "enabled", "TRUE")
    _sub(track, "locked", "FALSE")


def _build_tree(
    placements: list[tuple[Asset, int, int]],
    sequence_name: str,
    audio_path: Path | None,
    total_frames: int,
    layout: str = "cover",
) -> ET.Element:
    root = ET.Element("xmeml", {"version": "4"})
    seq = ET.SubElement(root, "sequence", {"id": "sequence-1"})
    _sub(seq, "name", sequence_name)
    _sub(seq, "duration", total_frames)
    _rate(seq)
    tc = _sub(seq, "timecode")
    _rate(tc)
    _sub(tc, "string", "00:00:00:00")
    _sub(tc, "frame", 0)
    _sub(tc, "displayformat", "NDF")

    media = _sub(seq, "media")
    video = _sub(media, "video")
    fmt = _sub(video, "format")
    _video_samplecharacteristics(fmt, SEQ_WIDTH, SEQ_HEIGHT)

    # V1: vacía (reservada al video subtitulado de LaFe).
    _sub(video, "track")
    # V2: B-roll.
    v2 = _sub(video, "track")
    file_ids: dict[str, str] = {}
    index = 0
    for asset, start, end in placements:
        pieces = _split_for_loop(asset, start, end)
        # En bucle, la animación reiniciaría a cada vuelta: el GIF ya se mueve solo.
        animate = len(pieces) == 1
        for piece_start, piece_end in pieces:
            index += 1
            _clipitem(v2, index, asset, piece_start, piece_end, file_ids, animate=animate, layout=layout)
    _sub(v2, "enabled", "TRUE")
    _sub(v2, "locked", "FALSE")

    audio = _sub(media, "audio")
    afmt = _sub(audio, "format")
    _audio_samplecharacteristics(afmt)
    if audio_path is not None:
        _audio_track(audio, audio_path, total_frames)
    return root


def _serialize(root: ET.Element) -> str:
    raw = ET.tostring(root, encoding="unicode")
    pretty = minidom.parseString(raw).documentElement.toprettyxml(indent="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + pretty.strip() + "\n"


def export_timeline(
    assets: list[Asset],
    output_path: Path,
    sequence_name: str = "auto-broll",
    audio_path: Path | None = None,
    total_duration_sec: float | None = None,
    layout: str = "cover",
) -> Path:
    """Escribe un XMEML v4 (FCP7 XML) importable en Premiere Pro.

    - V1 queda VACÍA (para el video subtitulado de LaFe); el B-roll va en V2.
    - Si ``audio_path`` se indica, se añade A1 con la voz en off de 0 al final.
    - Duración total = max(total_duration_sec, fin del último clip).
    - Los assets cuyo archivo no existe se omiten con un warning.

    Devuelve la ruta del archivo escrito.
    """
    output_path = Path(output_path)
    placements = _compute_placements(assets)
    last_end = placements[-1][2] if placements else 0
    total_frames = max(last_end, sec_to_frames(total_duration_sec or 0.0), 1)

    if audio_path is not None:
        audio_path = Path(audio_path)
        if not audio_path.is_file():
            logger.warning("Archivo de audio no encontrado (se incluye igualmente): %s", audio_path)

    if layout not in LAYOUTS:
        raise ValueError(f"layout desconocido: {layout!r} (usa {', '.join(LAYOUTS)})")
    root = _build_tree(placements, sequence_name, audio_path, total_frames, layout=layout)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_serialize(root), encoding="utf-8")
    logger.info(
        "Timeline exportado: %s (%d clips en V2, %d frames)", output_path, len(placements), total_frames
    )
    return output_path
