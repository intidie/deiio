"""Transcripción de audio con faster-whisper y timestamps exactos."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .models import Segment

logger = logging.getLogger(__name__)

TRANSCRIPT_FILENAME = "transcript.json"


def _cuda_available() -> bool:
    """Devuelve True si ctranslate2 detecta al menos una GPU CUDA."""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception as exc:  # noqa: BLE001 - cualquier fallo implica CPU
        logger.debug("No se pudo detectar CUDA: %s", exc)
        return False


def _load_model(model_size: str) -> Any:
    """Carga WhisperModel en CUDA (float16) si es posible; si no, CPU (int8)."""
    from faster_whisper import WhisperModel

    if _cuda_available():
        try:
            logger.info("Cargando Whisper '%s' en CUDA (float16)", model_size)
            return WhisperModel(model_size, device="cuda", compute_type="float16")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fallo al cargar el modelo en CUDA (%s); usando CPU int8", exc)

    logger.info("Cargando Whisper '%s' en CPU (int8)", model_size)
    return WhisperModel(model_size, device="cpu", compute_type="int8")


_BREAK_PUNCT = (".", ",", ";", ":", "?", "!", "…")


def split_words(
    words: list[dict[str, Any]],
    min_sec: float = 1.2,
    max_sec: float = 3.5,
) -> list[list[dict[str, Any]]]:
    """Agrupa palabras en sub-segmentos cortos.

    Corta tras puntuación si el grupo ya dura ``min_sec``, y fuerza el corte
    antes de superar ``max_sec``. Un resto final demasiado corto se fusiona
    con el grupo anterior.
    """
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for word in words:
        if current and word["end"] - current[0]["start"] > max_sec:
            groups.append(current)
            current = []
        current.append(word)
        duration = current[-1]["end"] - current[0]["start"]
        if duration >= min_sec and word["word"].endswith(_BREAK_PUNCT):
            groups.append(current)
            current = []
    if current:
        if groups and current[-1]["end"] - current[0]["start"] < min_sec / 2:
            groups[-1].extend(current)
        else:
            groups.append(current)
    return groups


def transcribe(
    audio_path: Path,
    output_dir: Path,
    model_size: str = "base",
    language: str = "es",
) -> list[Segment]:
    """Transcribe ``audio_path`` y guarda ``transcript.json`` en ``output_dir``."""
    audio_path = Path(audio_path)
    output_dir = Path(output_dir)
    if not audio_path.is_file():
        raise FileNotFoundError(f"No se encontró el audio: {audio_path}")

    model = _load_model(model_size)
    logger.info("Transcribiendo %s (idioma=%s)", audio_path.name, language)
    raw_segments, info = model.transcribe(
        str(audio_path),
        language=language,
        vad_filter=True,
        beam_size=5,
        word_timestamps=True,
    )

    segments: list[Segment] = []
    json_segments: list[dict[str, Any]] = []
    for raw in raw_segments:  # generador perezoso: aquí ocurre la transcripción
        text = (raw.text or "").strip()
        if not text:
            continue
        words = [
            {
                "word": w.word.strip(),
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                "probability": round(float(getattr(w, "probability", 0.0)), 3),
            }
            for w in (getattr(raw, "words", None) or [])
            if w.word.strip()
        ]
        # Whisper suele agrupar frases largas (8-10 s); para B-roll de shorts se
        # subdividen por palabra para ofrecer al LLM bordes de corte más finos.
        groups = split_words(words) if words else [[]]
        for group in groups:
            seg = Segment(
                id=len(segments) + 1,
                start_sec=group[0]["start"] if group else round(float(raw.start), 3),
                end_sec=group[-1]["end"] if group else round(float(raw.end), 3),
                text=" ".join(w["word"] for w in group) if group else text,
            )
            if seg.end_sec <= seg.start_sec:
                continue
            segments.append(seg)
            entry = seg.to_dict()
            if group:
                entry["words"] = group
            json_segments.append(entry)
            logger.debug("[%.2f-%.2f] %s", seg.start_sec, seg.end_sec, seg.text)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / TRANSCRIPT_FILENAME
    payload = {
        "audio": str(audio_path),
        "language": getattr(info, "language", language) or language,
        "duration": round(float(getattr(info, "duration", 0.0) or 0.0), 3),
        "segments": json_segments,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Transcripción: %d segmentos -> %s", len(segments), out_path)
    return segments


def load_transcript(path: Path) -> list[Segment]:
    """Carga los segmentos desde un ``transcript.json`` existente."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["segments"] if isinstance(data, dict) else data
    return [Segment.from_dict(item) for item in items]


def load_words(path: Path) -> list[dict[str, Any]]:
    """Palabras con tiempos (``word``, ``start``, ``end``) de un ``transcript.json``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    words: list[dict[str, Any]] = []
    for segment in data.get("segments", []) if isinstance(data, dict) else []:
        for w in segment.get("words") or []:
            text = str(w.get("word", "")).strip()
            if text and float(w.get("end", 0)) > float(w.get("start", 0)):
                words.append({"word": text, "start": float(w["start"]), "end": float(w["end"])})
    return words
