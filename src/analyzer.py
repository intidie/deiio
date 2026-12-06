"""Análisis semántico de la transcripción con un LLM (patrón Strategy).

Convierte segmentos transcritos en escenas de B-roll (tipo visual, query de
búsqueda en inglés y animación) y valida el resultado de forma determinista.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from abc import ABC
from pathlib import Path
from typing import Any

from .models import ANIMATIONS, Scene, Segment

logger = logging.getLogger(__name__)

SCENES_FILENAME = "scenes.json"
CHUNK_SIZE = 40
MAX_RETRIES = 3
MIN_SCENE_SEC = 0.3

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


class LLMResponseError(RuntimeError):
    """El LLM respondió, pero no se obtuvo JSON válido tras los reintentos."""


# --------------------------------------------------------------------------- #
# Proveedores LLM
# --------------------------------------------------------------------------- #
class LLMProvider(ABC):
    """Estrategia base: cualquier endpoint compatible con la API de OpenAI."""

    name: str = "base"

    def __init__(self, base_url: str, model: str, api_key: str) -> None:
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self._client: Any = None
        self._supports_json_mode = True

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        return self._client

    def _translate_error(self, exc: Exception) -> Exception | None:
        """Permite a cada proveedor convertir errores fatales en mensajes claros.

        Devuelve una excepción para abortar sin reintentar, o None para reintentar.
        """
        return None

    @staticmethod
    def _is_response_format_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return "response_format" in msg or "json_object" in msg or "json mode" in msg

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        """Parsea JSON; si falla, extrae el primer bloque ``{...}`` del texto."""
        text = (text or "").strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            match = _JSON_BLOCK_RE.search(text)
            if not match:
                raise
            data = json.loads(match.group(0))
        if not isinstance(data, dict):
            raise ValueError("La respuesta JSON no es un objeto")
        return data

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        """Envía el prompt y devuelve la respuesta parseada como dict."""
        last_exc: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.3,
            }
            if self._supports_json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                response = self.client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content or ""
                return self._parse_json(content)
            except (json.JSONDecodeError, ValueError) as exc:
                last_exc = exc
                logger.warning("Intento %d/%d: JSON inválido del LLM (%s)", attempt, MAX_RETRIES, exc)
            except Exception as exc:  # noqa: BLE001 - errores del SDK/red
                if self._supports_json_mode and self._is_response_format_error(exc):
                    logger.warning("El proveedor no acepta response_format; reintentando sin él")
                    self._supports_json_mode = False
                    last_exc = exc
                    continue
                fatal = self._translate_error(exc)
                if fatal is not None:
                    raise fatal from exc
                last_exc = exc
                logger.warning("Intento %d/%d falló: %s", attempt, MAX_RETRIES, exc)
            if attempt < MAX_RETRIES:
                time.sleep(1.5 * attempt)
        raise LLMResponseError(
            f"El LLM ({self.name}/{self.model}) no devolvió JSON válido tras {MAX_RETRIES} intentos: {last_exc}"
        )


class GroqProvider(LLMProvider):
    """Proveedor en la nube (Groq, API compatible con OpenAI)."""

    name = "groq"
    DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
    DEFAULT_MODEL = "llama-3.3-70b-versatile"

    def __init__(self) -> None:
        from dotenv import load_dotenv

        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "Falta la variable de entorno GROQ_API_KEY. Créala en tu archivo .env "
                "(GROQ_API_KEY=gsk_...) u obtén una clave en https://console.groq.com/keys. "
                "Como alternativa, usa el modo local (--llm local) con Ollama."
            )
        super().__init__(
            base_url=self.DEFAULT_BASE_URL,
            model=os.getenv("GROQ_MODEL", self.DEFAULT_MODEL),
            api_key=api_key,
        )

    def _translate_error(self, exc: Exception) -> Exception | None:
        import openai

        if isinstance(exc, openai.AuthenticationError):
            return RuntimeError("GROQ_API_KEY inválida o revocada. Revisa tu archivo .env.")
        return None


class OllamaProvider(LLMProvider):
    """Proveedor local (Ollama con endpoint compatible con OpenAI)."""

    name = "ollama"
    DEFAULT_BASE_URL = "http://localhost:11434/v1"
    DEFAULT_MODEL = "qwen2.5:7b"

    def __init__(self) -> None:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        super().__init__(
            base_url=os.getenv("OLLAMA_BASE_URL", self.DEFAULT_BASE_URL),
            model=os.getenv("OLLAMA_MODEL", self.DEFAULT_MODEL),
            api_key="ollama",
        )

    def _translate_error(self, exc: Exception) -> Exception | None:
        import openai

        if isinstance(exc, openai.APIConnectionError):
            return RuntimeError(
                f"No se pudo conectar con Ollama en {self.base_url}. "
                "¿Está Ollama en ejecución? Inícialo con 'ollama serve' y asegúrate de "
                f"haber descargado el modelo: 'ollama pull {self.model}'."
            )
        if isinstance(exc, openai.NotFoundError):
            return RuntimeError(
                f"Ollama no encuentra el modelo '{self.model}'. Descárgalo con: ollama pull {self.model}"
            )
        return None


def get_provider(name: str) -> LLMProvider:
    """Fábrica de proveedores: 'cloud' -> Groq, 'local' -> Ollama."""
    key = name.strip().lower()
    if key in ("cloud", "groq"):
        return GroqProvider()
    if key in ("local", "ollama"):
        return OllamaProvider()
    raise ValueError(f"Proveedor LLM desconocido: {name!r} (usa 'cloud' o 'local')")


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """Eres un editor experto de B-roll para videos verticales cortos (TikTok / Reels / Shorts) narrados en español.

Recibirás una lista JSON de segmentos transcritos con "id", "start_sec", "end_sec" y "text".
Tu tarea: dividir la narración en escenas de B-roll y, para cada una, decidir qué recurso visual mostrar.

REGLAS DE TIEMPO (obligatorias):
- Usa EXCLUSIVAMENTE los tiempos de los segmentos transcritos. Nunca inventes tiempos.
- Una escena puede agrupar varios segmentos consecutivos (idealmente 1.5 a 6 segundos por escena).
- "start_sec" de cada escena debe ser exactamente el start_sec de un segmento, y "end_sec" exactamente el end_sec de un segmento.
- Sin solapamientos, en orden cronológico, cubriendo la narración.

TIPO VISUAL ("visual_type"):
- "meme": humor, ironía, reacciones, exageraciones.
- "image": personas, lugares, objetos, marcas o cosas concretas y reconocibles.
- "stock_video": acciones genéricas, ambientes, conceptos abstractos.

BÚSQUEDA ("search_query"): SIEMPRE EN INGLÉS, 2 a 6 palabras, concreta y fácil de encontrar en un buscador de imágenes / bancos de video (ej.: "elon musk smiling", "crowded tokyo street night", "surprised pikachu meme").

ANIMACIÓN ("animation"): uno de "zoom_in", "zoom_out", "pan_left", "static". Varíalas; evita repetir la misma en escenas consecutivas.

Responde SOLO con un objeto JSON con este formato exacto:
{"scenes": [{"id": 1, "text_segment": "texto en español cubierto por la escena", "start_sec": 0.0, "end_sec": 3.2, "visual_type": "image", "search_query": "english query", "animation": "zoom_in"}]}"""

SCRIPT_INSTRUCTIONS = """GUION ORIGINAL (escrito por el creador):
<<<
{script}
>>>

Cómo usar el guion:
- Úsalo para corregir la ortografía y los nombres propios mal transcritos.
- Las anotaciones entre corchetes como [meme de ...] o [imagen de ...] son pistas FUERTES: respeta el visual_type indicado y basa la search_query (en inglés) en ellas.
- Úsalo para entender el contexto exacto de cada frase.
- PERO los tiempos (start_sec / end_sec) deben salir ÚNICAMENTE de los segmentos transcritos. Nunca inventes tiempos a partir del guion."""


def _build_user_prompt(chunk: list[Segment], script_text: str | None) -> str:
    parts: list[str] = []
    if script_text and script_text.strip():
        parts.append(SCRIPT_INSTRUCTIONS.format(script=script_text.strip()))
    else:
        parts.append("No hay guion: básate solo en la transcripción.")
    segs_json = json.dumps([s.to_dict() for s in chunk], ensure_ascii=False, indent=1)
    parts.append(f"SEGMENTOS TRANSCRITOS:\n{segs_json}")
    parts.append('Devuelve el objeto JSON {"scenes": [...]} siguiendo todas las reglas.')
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# Validación determinista
# --------------------------------------------------------------------------- #
def _nearest(value: float, candidates: list[float]) -> float:
    return min(candidates, key=lambda c: abs(c - value))


def _text_between(start: float, end: float, segments: list[Segment]) -> str:
    """Concatena el texto de los segmentos que se solapan con [start, end]."""
    return " ".join(s.text for s in segments if s.end_sec > start and s.start_sec < end).strip()


def normalize_scenes(raw: list[dict[str, Any]], segments: list[Segment]) -> list[Scene]:
    """Valida y corrige escenas crudas del LLM contra los límites de los segmentos.

    - descarta escenas inválidas (sin query, end <= start, campos ausentes)
    - ajusta start/end al límite de segmento más cercano y los acota al rango total
    - ordena, resuelve solapamientos y renumera ids 1..N
    """
    if not segments or not raw:
        return []

    starts = sorted({s.start_sec for s in segments})
    ends = sorted({s.end_sec for s in segments})
    boundaries = sorted(set(starts) | set(ends))
    lo, hi = min(starts), max(ends)

    candidates: list[Scene] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            scene = Scene.from_dict({"id": 0, **item})
        except (KeyError, TypeError, ValueError) as exc:
            logger.debug("Escena descartada (formato inválido): %s -> %s", item, exc)
            continue
        if not scene.search_query or scene.end_sec <= scene.start_sec:
            continue

        start = min(max(_nearest(scene.start_sec, boundaries), lo), hi)
        end = min(max(_nearest(scene.end_sec, boundaries), lo), hi)
        if end <= start:
            # Si el ajuste colapsó la escena, extiéndela al siguiente límite.
            following = [b for b in boundaries if b > start]
            if not following:
                continue
            end = following[0]
        scene.start_sec, scene.end_sec = round(start, 3), round(end, 3)
        if not scene.text_segment.strip():
            scene.text_segment = _text_between(start, end, segments)
        candidates.append(scene)

    candidates.sort(key=lambda s: (s.start_sec, s.end_sec))

    result: list[Scene] = []
    for scene in candidates:
        if result and scene.start_sec < result[-1].end_sec:
            scene.start_sec = result[-1].end_sec
        if scene.end_sec - scene.start_sec < MIN_SCENE_SEC:
            continue
        result.append(scene)

    for idx, scene in enumerate(result, start=1):
        scene.id = idx
    return result


def _fallback_scenes(chunk: list[Segment], offset: int = 0) -> list[dict[str, Any]]:
    """Una escena 'image' por segmento, usando el texto como query rudimentaria."""
    return [
        {
            "id": i + 1,
            "text_segment": seg.text,
            "start_sec": seg.start_sec,
            "end_sec": seg.end_sec,
            "visual_type": "image",
            "search_query": seg.text,
            "animation": ANIMATIONS[(offset + i) % len(ANIMATIONS)],
        }
        for i, seg in enumerate(chunk)
    ]


# --------------------------------------------------------------------------- #
# Analizador
# --------------------------------------------------------------------------- #
class SceneAnalyzer:
    """Genera escenas de B-roll a partir de segmentos usando un LLMProvider."""

    def __init__(self, provider: LLMProvider, chunk_size: int = CHUNK_SIZE) -> None:
        self.provider = provider
        self.chunk_size = max(1, chunk_size)

    def _analyze_chunk(
        self, chunk: list[Segment], script_text: str | None, offset: int
    ) -> list[dict[str, Any]]:
        user = _build_user_prompt(chunk, script_text)
        raw: list[dict[str, Any]] = []
        try:
            data = self.provider.complete_json(SYSTEM_PROMPT, user)
            scenes = data.get("scenes", [])
            if isinstance(scenes, list):
                raw = [s for s in scenes if isinstance(s, dict)]
        except LLMResponseError as exc:
            # Otros errores (clave inválida, Ollama caído) se propagan y abortan.
            logger.warning("%s", exc)

        valid = normalize_scenes(raw, chunk)
        if not valid:
            logger.warning(
                "El LLM no devolvió escenas utilizables para los segmentos %d-%d; usando fallback",
                chunk[0].id,
                chunk[-1].id,
            )
            return _fallback_scenes(chunk, offset)
        return [s.to_dict() for s in valid]

    def analyze(
        self,
        segments: list[Segment],
        output_dir: Path,
        script_text: str | None = None,
    ) -> list[Scene]:
        """Analiza los segmentos, valida las escenas y guarda ``scenes.json``."""
        output_dir = Path(output_dir)
        used_script = bool(script_text and script_text.strip())
        all_raw: list[dict[str, Any]] = []

        if segments:
            total = (len(segments) + self.chunk_size - 1) // self.chunk_size
            for n, i in enumerate(range(0, len(segments), self.chunk_size), start=1):
                chunk = segments[i : i + self.chunk_size]
                logger.info(
                    "Analizando bloque %d/%d (%d segmentos) con %s/%s",
                    n, total, len(chunk), self.provider.name, self.provider.model,
                )
                all_raw.extend(self._analyze_chunk(chunk, script_text, offset=len(all_raw)))
        else:
            logger.warning("No hay segmentos que analizar")

        scenes = normalize_scenes(all_raw, segments)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / SCENES_FILENAME
        payload = {
            "provider": self.provider.name,
            "model": self.provider.model,
            "used_script": used_script,
            "scenes": [s.to_dict() for s in scenes],
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Escenas: %d -> %s", len(scenes), out_path)
        return scenes


def load_scenes(path: Path) -> list[Scene]:
    """Carga escenas desde un ``scenes.json`` existente."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data["scenes"] if isinstance(data, dict) else data
    return [Scene.from_dict(item) for item in items]
