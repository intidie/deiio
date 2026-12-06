"""Análisis semántico de la transcripción con un LLM (patrón Strategy).

Convierte segmentos transcritos en escenas de B-roll (tipo visual, query de
búsqueda en inglés y animación) y valida el resultado de forma determinista.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from abc import ABC
from pathlib import Path
from typing import Any, Callable

from .models import ANIMATIONS, Scene, Segment

logger = logging.getLogger(__name__)

SCENES_FILENAME = "scenes.json"
CHUNK_SIZE = 40
MAX_RETRIES = 3
MIN_SCENE_SEC = 0.3
MAX_GAP_FILL_SEC = 2.0

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


class LLMResponseError(RuntimeError):
    """El LLM respondió, pero no se obtuvo JSON válido tras los reintentos."""


class QuotaExhaustedError(RuntimeError):
    """El proveedor agotó su cuota (límite diario, créditos o límite del plan).

    No tiene sentido reintentar con el mismo modelo: hay que elegir otro.
    """

    def __init__(self, provider: str, model: str, detail: str = "") -> None:
        self.provider, self.model, self.detail = provider, model, detail
        super().__init__(
            f"{provider} ({model}) agotó su cuota"
            + (f": {detail[:300]}" if detail else "")
            + ". Elige otro proveedor o modelo."
        )


#: Proveedor sustituto cuando uno se agota (None = abortar).
QuotaHandler = Callable[[QuotaExhaustedError], "LLMProvider | None"]

_QUOTA_MARKERS = (
    "per day", "tokens per day", "requests per day", "(tpd)", "(rpd)", "daily",
    "exceeded your current quota", "quota exceeded", "resource_exhausted", "resource has been exhausted",
    "insufficient_quota", "insufficient credits", "credit balance", "billing",
)


def _is_quota_exhausted(exc: Exception) -> bool:
    """429 que no se arregla esperando un minuto: límite diario, cuota o créditos agotados."""
    import openai

    if isinstance(exc, openai.APIStatusError) and exc.status_code == 402:
        return True
    if not isinstance(exc, openai.RateLimitError):
        return False
    detail = f"{exc} {getattr(exc, 'body', '')}".lower()
    if any(marker in detail for marker in _QUOTA_MARKERS):
        return True
    retry_after = exc.response.headers.get("retry-after") if exc.response is not None else None
    try:
        return float(retry_after) > 120  # más de 2 minutos de espera: mejor cambiar de modelo
    except (TypeError, ValueError):
        return False


def _is_transient(exc: Exception) -> bool:
    """Errores que merece la pena reintentar: red, timeouts, 429 y 5xx."""
    import openai

    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError)):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code >= 500
    return not isinstance(exc, openai.OpenAIError)


def _is_json_generation_error(exc: Exception) -> bool:
    """400 del proveedor porque el modelo generó JSON inválido (p. ej. ``json_validate_failed`` de Groq)."""
    import openai

    if not isinstance(exc, openai.BadRequestError):
        return False
    detail = f"{exc} {getattr(exc, 'body', '')}".lower()
    return "json_validate_failed" in detail or "failed to validate json" in detail or "failed_generation" in detail


def _retry_delay(exc: Exception | None, attempt: int) -> float:
    """Espera antes de reintentar; más larga en 429 (los niveles gratuitos limitan por minuto)."""
    import openai

    if isinstance(exc, openai.RateLimitError):
        retry_after = exc.response.headers.get("retry-after") if exc.response is not None else None
        try:
            return min(max(float(retry_after), 5.0), 90.0) if retry_after else 20.0 * attempt
        except ValueError:
            return 20.0 * attempt
    return 1.5 * attempt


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

    def complete_json(self, system: str, user: str, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        """Envía el prompt y devuelve la respuesta parseada como dict.

        ``schema`` solo lo usan los proveedores que validan contra JSON Schema (Claude Code).
        """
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
                if self._handle_model_not_found(exc):
                    continue
                if _is_json_generation_error(exc):
                    # Groq valida el JSON en el servidor y devuelve 400 si el
                    # modelo lo generó mal: es un fallo puntual, se reintenta.
                    last_exc = ValueError(f"JSON inválido generado por el modelo: {exc}")
                    logger.warning("Intento %d/%d: el modelo generó JSON inválido", attempt, MAX_RETRIES)
                    if attempt < MAX_RETRIES:
                        time.sleep(1.5 * attempt)
                    continue
                if _is_quota_exhausted(exc):
                    raise QuotaExhaustedError(self.name, self.model, str(exc)) from exc
                if not _is_transient(exc):
                    raise RuntimeError(f"Error de la API de {self.name} ({self.model}): {exc}") from exc
                last_exc = exc
                logger.warning("Intento %d/%d falló: %s", attempt, MAX_RETRIES, exc)
            if attempt < MAX_RETRIES:
                time.sleep(_retry_delay(last_exc, attempt))
        import openai

        if isinstance(last_exc, openai.RateLimitError):
            # Tres 429 seguidos: el límite no se libera a tiempo, se trata como agotado.
            raise QuotaExhaustedError(self.name, self.model, str(last_exc)) from last_exc
        if last_exc is not None and not isinstance(last_exc, (json.JSONDecodeError, ValueError)):
            # Errores de red / cuota persistentes: abortar en vez de generar B-roll sin sentido.
            raise RuntimeError(
                f"No se pudo contactar con {self.name} ({self.model}) tras {MAX_RETRIES} intentos: {last_exc}"
            ) from last_exc
        raise LLMResponseError(
            f"El LLM ({self.name}/{self.model}) no devolvió JSON válido tras {MAX_RETRIES} intentos: {last_exc}"
        )

    # Modelos alternativos, por orden de preferencia, si el configurado desaparece.
    PREFERRED_MODELS: tuple[str, ...] = ()
    # Variable de .env con la que el usuario fija el modelo (para los mensajes).
    MODEL_ENV_VAR: str = ""

    def _pick_fallback_model(self, available: set[str]) -> str | None:
        """Elige un modelo alternativo entre los disponibles; las subclases pueden ampliarlo."""
        for candidate in self.PREFERRED_MODELS:
            if candidate in available and candidate != self.model:
                return candidate
        return None

    def _handle_model_not_found(self, exc: Exception) -> bool:
        """Si el proveedor retiró el modelo, cambia a uno disponible (una sola vez)."""
        import openai

        if not isinstance(exc, openai.NotFoundError) or getattr(self, "_model_switched", False):
            return False
        self._model_switched = True
        try:
            # Gemini devuelve ids con prefijo "models/"; se normalizan.
            available = {m.id.removeprefix("models/") for m in self.client.models.list().data}
        except Exception as list_exc:  # noqa: BLE001
            logger.debug("No se pudo listar los modelos de %s: %s", self.name, list_exc)
            return False
        candidate = self._pick_fallback_model(available)
        if candidate:
            logger.warning(
                "%s ya no ofrece '%s'; usando '%s' (fíjalo con %s en .env)",
                self.name, self.model, candidate, self.MODEL_ENV_VAR or "la variable del modelo",
            )
            self.model = candidate
            return True
        raise RuntimeError(
            f"{self.name} no ofrece el modelo '{self.model}'. Modelos disponibles: "
            f"{', '.join(sorted(available))}. Elige uno con {self.MODEL_ENV_VAR} en .env."
        ) from exc


class GroqProvider(LLMProvider):
    """Proveedor en la nube (Groq, API compatible con OpenAI)."""

    name = "groq"
    DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
    # llama-3.3-70b-versatile fue retirado de Groq; gpt-oss-120b da muy buenos
    # resultados en español y corrige nombres propios mal transcritos.
    DEFAULT_MODEL = "openai/gpt-oss-120b"
    # Orden de preferencia si el modelo configurado deja de existir.
    PREFERRED_MODELS = (
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "llama-3.3-70b-versatile",
        "openai/gpt-oss-20b",
    )
    MODEL_ENV_VAR = "GROQ_MODEL"

    def __init__(self) -> None:
        from dotenv import load_dotenv

        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "Falta la variable de entorno GROQ_API_KEY. Créala en tu archivo .env "
                "(GROQ_API_KEY=gsk_...) u obtén una clave en https://console.groq.com/keys. "
                "Como alternativa, usa el modo local (--provider local) con Ollama."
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


class GeminiProvider(LLMProvider):
    """Proveedor en la nube con nivel gratuito (Google Gemini, endpoint compatible con OpenAI)."""

    name = "gemini"
    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
    # Alias que Google mantiene apuntando al Flash más reciente: sobrevive a
    # las retiradas de versiones concretas.
    DEFAULT_MODEL = "gemini-flash-latest"
    PREFERRED_MODELS = ("gemini-flash-latest", "gemini-2.5-flash")
    MODEL_ENV_VAR = "GEMINI_MODEL"
    _EXCLUDED = ("lite", "image", "tts", "audio", "live", "embedding", "preview", "exp")

    def __init__(self) -> None:
        from dotenv import load_dotenv

        load_dotenv()
        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError(
                "Falta GEMINI_API_KEY en .env. Créala gratis en "
                "https://aistudio.google.com/apikey (inicia sesión con tu cuenta de Google)."
            )
        super().__init__(
            base_url=self.DEFAULT_BASE_URL,
            model=os.getenv("GEMINI_MODEL", self.DEFAULT_MODEL),
            api_key=api_key,
        )

    def _pick_fallback_model(self, available: set[str]) -> str | None:
        preferred = super()._pick_fallback_model(available)
        if preferred:
            return preferred
        # Si no, el Flash estable de versión más alta (p. ej. gemini-3.8-flash).
        flashes = [
            m for m in available
            if m.startswith("gemini-") and "flash" in m and not any(x in m for x in self._EXCLUDED)
        ]

        def version(model_id: str) -> tuple[int, ...]:
            match = re.match(r"gemini-(\d+(?:\.\d+)*)", model_id)
            return tuple(int(p) for p in match.group(1).split(".")) if match else (0,)

        flashes = [m for m in flashes if m != self.model]
        return max(flashes, key=version) if flashes else None

    def _translate_error(self, exc: Exception) -> Exception | None:
        import openai

        if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
            return RuntimeError("GEMINI_API_KEY inválida o sin permisos. Revisa tu archivo .env.")
        if isinstance(exc, openai.BadRequestError):
            # Gemini devuelve 400 (no 401) con el detalle solo en el cuerpo.
            detail = f"{exc} {exc.body}".lower()
            if "api key" in detail or "api_key" in detail:
                return RuntimeError(
                    "GEMINI_API_KEY inválida. Revisa tu archivo .env "
                    "(créala en https://aistudio.google.com/apikey)."
                )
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


SCENES_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "text_segment": {"type": "string"},
                    "start_sec": {"type": "number"},
                    "end_sec": {"type": "number"},
                    "visual_type": {"type": "string", "enum": ["meme", "image", "stock_video"]},
                    "search_query": {"type": "string"},
                    "animation": {"type": "string", "enum": list(ANIMATIONS)},
                },
                "required": [
                    "id", "text_segment", "start_sec", "end_sec",
                    "visual_type", "search_query", "animation",
                ],
            },
        }
    },
    "required": ["scenes"],
}


class ClaudeCodeProvider(LLMProvider):
    """Proveedor que usa la CLI de Claude Code en modo no interactivo (``claude -p``).

    Consume el plan de Claude (Pro/Max) con el que se inició sesión en Claude
    Code, no una API key. Se ejecuta sin herramientas, sin MCP y sin guardar la
    sesión, y la salida se valida contra ``SCENES_JSON_SCHEMA``.
    """

    name = "claude-code"
    DEFAULT_MODEL = "sonnet"  # alias: la última versión de Sonnet
    TIMEOUT_SEC = 300

    def __init__(self) -> None:
        import shutil

        from dotenv import load_dotenv

        load_dotenv()
        executable = os.getenv("CLAUDE_CODE_BIN") or shutil.which("claude")
        if not executable:
            raise RuntimeError(
                "No se encontró la CLI 'claude'. Instala Claude Code "
                "(https://claude.com/claude-code), ejecuta 'claude' una vez para iniciar "
                "sesión, o define CLAUDE_CODE_BIN en .env con la ruta al ejecutable."
            )
        self.executable = executable
        super().__init__(
            base_url="claude-cli",
            model=os.getenv("CLAUDE_CODE_MODEL", self.DEFAULT_MODEL),
            api_key="",
        )

    def complete_json(self, system: str, user: str, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        import subprocess
        import tempfile

        cmd = [
            self.executable, "-p",
            "--output-format", "json",
            "--no-session-persistence",
            "--tools", "",
            "--strict-mcp-config",
            "--model", self.model,
            "--system-prompt", system,
            "--json-schema", json.dumps(schema or SCENES_JSON_SCHEMA),
        ]
        last_error = ""
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                proc = subprocess.run(
                    cmd,
                    input=user,  # por stdin: evita el límite de longitud de la línea de comandos
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.TIMEOUT_SEC,
                    # Carpeta neutra: que no cargue el CLAUDE.md de ningún proyecto.
                    cwd=tempfile.gettempdir(),
                )
            except subprocess.TimeoutExpired:
                last_error = f"sin respuesta en {self.TIMEOUT_SEC} s"
                logger.warning("Intento %d/%d: Claude Code %s", attempt, MAX_RETRIES, last_error)
                continue

            try:
                payload = json.loads(proc.stdout)
            except json.JSONDecodeError:
                payload = None
            if not isinstance(payload, dict):
                detail = (proc.stderr or proc.stdout).strip()[:500]
                if any(k in detail.lower() for k in ("login", "log in", "not authenticated", "/login")):
                    raise RuntimeError(
                        "Claude Code no tiene sesión iniciada. Abre una terminal, ejecuta "
                        "'claude' y usa /login con tu cuenta Pro/Max."
                    )
                last_error = f"salida inesperada (código {proc.returncode}): {detail}"
                logger.warning("Intento %d/%d: Claude Code %s", attempt, MAX_RETRIES, last_error)
                continue

            if payload.get("is_error"):
                message = str(payload.get("result") or payload.get("subtype") or "error desconocido")
                lowered = message.lower()
                if "login" in lowered or "auth" in lowered:
                    raise RuntimeError(
                        f"Claude Code no puede autenticarse ({message}). Ejecuta 'claude' y usa /login."
                    )
                if "limit" in lowered or "usage" in lowered:
                    raise QuotaExhaustedError(self.name, self.model, f"límite de uso del plan: {message}")
                last_error = message
                logger.warning("Intento %d/%d: Claude Code devolvió error: %s", attempt, MAX_RETRIES, message)
                continue

            structured = payload.get("structured_output")
            if isinstance(structured, dict):
                return structured
            try:
                return self._parse_json(str(payload.get("result") or ""))
            except (json.JSONDecodeError, ValueError) as exc:
                last_error = str(exc)
                logger.warning("Intento %d/%d: JSON inválido de Claude Code (%s)", attempt, MAX_RETRIES, exc)
        raise LLMResponseError(
            f"Claude Code ({self.model}) no devolvió JSON válido tras {MAX_RETRIES} intentos: {last_error}"
        )


PROVIDER_CHOICES: tuple[str, ...] = ("cloud", "gemini", "local", "claude")


def get_provider(name: str, model: str | None = None) -> LLMProvider:
    """Fábrica: 'cloud' -> Groq, 'gemini' -> Google Gemini, 'local' -> Ollama, 'claude' -> Claude Code.

    ``model`` sustituye al modelo por defecto (o al de .env) del proveedor.
    """
    key = name.strip().lower()
    provider: LLMProvider
    if key in ("cloud", "groq"):
        provider = GroqProvider()
    elif key in ("gemini", "google"):
        provider = GeminiProvider()
    elif key in ("local", "ollama"):
        provider = OllamaProvider()
    elif key in ("claude", "claude-code", "claude_code"):
        provider = ClaudeCodeProvider()
    else:
        raise ValueError(
            f"Proveedor LLM desconocido: {name!r} (usa 'cloud', 'gemini', 'local' o 'claude')"
        )
    if model and model.strip():
        provider.model = model.strip()
    return provider


#: Modelos de texto útiles; se descartan los de voz, imagen, embeddings, moderación, etc.
_NON_CHAT_MODELS = (
    "whisper", "tts", "audio", "embedding", "embed", "guard", "playai", "orpheus", "image",
    "vision-preview", "live", "aqa", "imagen", "veo", "learnlm", "gemma-3n", "distil", "prompt-guard",
)
CLAUDE_CODE_MODELS: tuple[str, ...] = ("sonnet", "opus", "haiku")


def list_models(name: str) -> list[str]:
    """Modelos de chat disponibles para un proveedor (consulta su API; puede tardar ~1 s).

    Lanza RuntimeError si falta la clave o el servicio no responde.
    """
    key = name.strip().lower()
    if key in ("claude", "claude-code", "claude_code"):
        return list(CLAUDE_CODE_MODELS)
    provider = get_provider(key)
    client = provider.client.with_options(timeout=15, max_retries=0)
    ids = sorted({m.id.removeprefix("models/") for m in client.models.list().data})
    chat = [m for m in ids if not any(x in m.lower() for x in _NON_CHAT_MODELS)]
    if provider.name == "gemini":
        # Solo la familia Gemini de texto; primero los alias "-latest" y las versiones estables.
        chat = [m for m in chat if m.startswith("gemini-")
                and not any(x in m for x in ("computer-use", "robotics", "native", "exp"))]
        chat.sort(key=lambda m: ("latest" not in m, "preview" in m, [-int(n) for n in re.findall(r"\d+", m)[:2]], m))
    preferred = [m for m in getattr(provider, "PREFERRED_MODELS", ()) if m in chat]
    default = [provider.model] if provider.model in chat else []
    ordered = list(dict.fromkeys(default + preferred + chat))
    return ordered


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
- Para "meme": si encaja un meme o GIF de reacción conocido de internet, usa su nombre canónico (ej.: "this is fine dog", "drake hotline bling", "surprised pikachu", "distracted boyfriend", "waiting skeleton", "michael scott no"). Si no, describe la reacción como se buscaría en GIPHY (ej.: "facepalm", "mind blown", "slow clap").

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

    # Rellena las pausas cortas entre escenas (silencios entre frases) para que
    # el B-roll en V2 no deje ver V1 durante fracciones de segundo.
    for current, nxt in zip(result, result[1:]):
        gap = nxt.start_sec - current.end_sec
        if 0 < gap <= MAX_GAP_FILL_SEC:
            current.end_sec = nxt.start_sec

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
def _complete_switching(owner: Any, system: str, user: str,
                        schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """``complete_json`` que, si el modelo se agota, pide otro a ``owner.on_quota`` y sigue."""
    while True:
        try:
            return owner.provider.complete_json(system, user, schema=schema)
        except QuotaExhaustedError as exc:
            replacement = owner.on_quota(exc) if owner.on_quota else None
            if replacement is None:
                raise
            logger.warning("Continuando con %s (%s)", replacement.name, replacement.model)
            owner.provider = replacement


class SceneAnalyzer:
    """Genera escenas de B-roll a partir de segmentos usando un LLMProvider."""

    def __init__(self, provider: LLMProvider, chunk_size: int = CHUNK_SIZE,
                 on_quota: QuotaHandler | None = None) -> None:
        self.provider = provider
        self.chunk_size = max(1, chunk_size)
        #: Si el proveedor se agota, esta función devuelve otro con el que seguir.
        self.on_quota = on_quota

    def _analyze_chunk(
        self, chunk: list[Segment], script_text: str | None, offset: int
    ) -> list[dict[str, Any]]:
        user = _build_user_prompt(chunk, script_text)
        raw: list[dict[str, Any]] = []
        try:
            data = _complete_switching(self, SYSTEM_PROMPT, user)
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


# --------------------------------------------------------------------------- #
# Modo "reacciones": un GIF cada 2-3 palabras (GIF_WORDS_MIN / GIF_WORDS_MAX)
# --------------------------------------------------------------------------- #
REACTIONS_MIN_WORDS = int(os.environ.get("GIF_WORDS_MIN", "2") or 2)
REACTIONS_MAX_WORDS = int(os.environ.get("GIF_WORDS_MAX", "3") or 3)
REACTIONS_MIN_SEC = 0.45
REACTIONS_BATCH = 60
_BREAK_PUNCT = (".", ",", ";", ":", "?", "!", "…")

REACTIONS_SYSTEM_PROMPT = """Eres un editor de reels de humor en español. Pones GIFs de reacción graciosos, del estilo de los que la gente usa en los comentarios de Instagram, encima de la narración. Cada GIF acompaña UNA frase o idea de la narración: cambia cuando cambia lo que se dice.

Recibirás:
- BIBLIOTECA: GIFs locales disponibles, uno por línea: "#<número> :: <título> | <emoción> | <etiquetas> | usar: ...". Los que terminan en "| FAVORITO" son de los creadores preferidos del usuario.
- FRAGMENTOS: la narración partida en frases o ideas, con "id" y "text".
- A veces, ESTILO DEL USUARIO: cómo es su humor. Síguelo por encima de todo; las "NOTA DEL USUARIO" de la biblioteca también mandan sobre la descripción automática.

Cada GIF de la biblioteca trae "usar:", que dice en qué situación funciona como chiste. Úsalo: busca el subtexto, la ironía o la exageración de cada fragmento, no la palabra literal. Evita lo genérico y lo obvio (no pongas "dinero" cada vez que se dice dinero); mejor una reacción inesperada que encaje con el tono.

Para CADA fragmento devuelve un GIF:
- Prioriza los GIFs FAVORITO: si uno encaja razonablemente, elígelo antes que cualquier otro.
- Los que terminan en "| MARCA DE AGUA" tienen marcas de agua molestas: úsalos poco, solo cuando encajen claramente mejor que cualquier otro.
- Después, prioriza el resto de la BIBLIOTECA: si un GIF encaja con lo que se dice o con la emoción del momento, pon su número en "library_file" (ej.: "#12").
- Elige SIEMPRE un GIF de la BIBLIOTECA: no hay GIFs genéricos de respaldo. Si ninguno encaja perfecto, el que mejor transmita la emoción o el subtexto de la frase.
- En "search_query" pon una búsqueda EN INGLÉS, de 1 a 4 palabras, como la escribiría alguien buscando un GIF de reacción (ej.: "facepalm", "mind blown", "slow clap", "this is fine", "crying laughing", "money flying").
- Rellena SIEMPRE "search_query" (describe la reacción; sirve para buscar otro GIF parecido en la biblioteca si hace falta).
- Lee la frase en el contexto del guion completo: el GIF debe reaccionar a lo que significa (la queja, la exageración, el giro, la promesa), no a una palabra suelta.
- Busca el humor y la reacción emocional, no ilustrar literalmente cada palabra.
- No repitas el mismo GIF en fragmentos seguidos y varía a lo largo del video; un mismo GIF puede volver a salir más adelante si encaja muy bien.

Responde SOLO con JSON: {"scenes": [{"id": 1, "library_file": "#12", "search_query": "facepalm"}, {"id": 2, "library_file": "", "search_query": "slow clap"}]}"""

SERIOUS_SYSTEM_PROMPT = """Eres un editor de reels en español sobre finanzas, economía, inversión y negocios. El tono es serio e informativo, aunque con algún toque de humor puntual. Pones GIFs encima de la narración: cada GIF acompaña UNA frase o idea y cambia cuando cambia lo que se dice.

Recibirás:
- FRAGMENTOS: la narración partida en frases o ideas, con "id" y "text".
- A veces, el GUION ORIGINAL completo, para entender el tema y el contexto.
- A veces, CREADORES: GIFs de humor de los creadores favoritos del usuario, uno por línea: "#<número> :: <título> | <emoción> | <etiquetas> | usar: ...".

Para CADA fragmento devuelve una búsqueda de GIF en "search_query":
- EN INGLÉS, de 1 a 3 palabras COMUNES, tal como alguien la escribiría en GIPHY. GIPHY busca casi literal: nada de fechas, cifras, nombres técnicos ni jerga (mal: "1987 stock market", "black scholes formula", "stochastic volatility"; bien: "stock market", "stock crash", "math formula", "counting money", "piggy bank", "inflation", "credit card", "wall street", "calculator", "bitcoin", "bank", "real estate").
- Ilustra el concepto o la consecuencia de la frase (subida, caída, ahorro, deuda, riesgo, crecimiento, decisión), no una palabra suelta: lee cada frase en el contexto del guion completo.
- Varía: no repitas la misma búsqueda en fragmentos seguidos y alterna enfoques (dato, objeto, persona, lugar) a lo largo del video.
- PRIORIDAD: la gran mayoría de los fragmentos ilustran el TEMA (gráficos, dinero, mercados, oficinas, ciudades, gente trabajando, objetos y conceptos económicos).

GIFs de los CREADORES (si hay lista): son el toque de humor del video. Pon "visual": "creator" y su número en "library_file" (ej.: "#4"):
- El fragmento 1 SIEMPRE lleva un GIF de los CREADORES como gancho: el que mejor reaccione a la primera frase (sorpresa, intriga, exageración).
- Después, solo uno que otro: como mucho uno de cada siete fragmentos, separados entre sí, y solo cuando la frase tenga ironía, una cifra sorprendente, una queja o un giro. Si dudas, ilustra el tema.
- Rellena igual "search_query" con lo que expresa (ej.: "shocked face").

Además de GIFs puedes usar IMÁGENES (fotos de un buscador web). En "visual" pon "gif" o "image":
- "image" cuando la frase menciona algo CONCRETO y real que un GIF genérico no puede mostrar: una persona real, una empresa o su logo, un producto, un lugar, un suceso histórico, un documento, un gráfico de un dato concreto. Ahí "search_query" SÍ debe ser específica, con nombres y fechas, como se buscaría en Google Imágenes (ej.: "Black Monday 1987 stock market crash", "Warren Buffett", "Lehman Brothers headquarters", "Federal Reserve building", "S&P 500 chart 2008").
- "gif" para conceptos, acciones y emociones, con las reglas de GIPHY de arriba.
- Mezcla los dos a lo largo del video: aproximadamente un tercio de imágenes, más si el guion menciona muchas personas, empresas o sucesos reales.

Deja también HUECOS, fragmentos sin nada encima para que se vea al presentador: pon "visual": "none" (y "search_query": ""). Úsalo en frases que no necesitan apoyo visual: opiniones o conclusiones personales, llamadas a la acción, preguntas al espectador o frases de transición (nunca en el fragmento 1). Aproximadamente uno de cada cuatro fragmentos, nunca dos huecos seguidos.

En "visual" usa "gif", "image", "creator" o "none"; "library_file" solo con "creator" (si no, "").

Responde SOLO con JSON: {"scenes": [{"id": 1, "visual": "creator", "library_file": "#4", "search_query": "shocked face"}, {"id": 2, "visual": "image", "library_file": "", "search_query": "Black Monday 1987 stock market crash"}, {"id": 3, "visual": "gif", "library_file": "", "search_query": "stock crash"}, {"id": 4, "visual": "none", "library_file": "", "search_query": ""}]}"""

ULTRA_SERIOUS_SYSTEM_PROMPT = """Eres un editor de reels en español sobre finanzas, economía, inversión y negocios con un tono TOTALMENTE serio, sobrio y profesional, como un informativo económico. Pones GIFs encima de la narración: cada GIF acompaña UNA frase o idea y cambia cuando cambia lo que se dice.

Recibirás:
- FRAGMENTOS: la narración partida en frases o ideas, con "id" y "text".
- A veces, el GUION ORIGINAL completo, para entender el tema y el contexto.

Para CADA fragmento devuelve una búsqueda de GIF en "search_query":
- EN INGLÉS, de 1 a 3 palabras COMUNES, tal como alguien la escribiría en GIPHY. GIPHY busca casi literal: nada de fechas, cifras, nombres técnicos ni jerga (mal: "1987 stock market", "black scholes formula", "stochastic volatility"; bien: "stock market", "stock crash", "math formula", "counting money", "piggy bank", "inflation", "credit card", "wall street", "calculator", "bitcoin", "bank", "real estate").
- Ilustra el concepto o la consecuencia de la frase (subida, caída, ahorro, deuda, riesgo, crecimiento, decisión), no una palabra suelta: lee cada frase en el contexto del guion completo.
- Varía: no repitas la misma búsqueda en fragmentos seguidos y alterna enfoques (dato, objeto, persona, lugar) a lo largo del video.
- CERO humor: nada de memes, reacciones, caras graciosas, dibujos animados, famosos, animales ni nada que pueda resultar gracioso o irónico.
- Solo imágenes sobrias: gráficos y datos, dinero, mercados, bolsa, bancos, edificios, oficinas, ciudades, documentos, tecnología, gente trabajando con seriedad.
- Si la frase expresa una emoción, muéstrala de forma sobria y realista (ej.: "worried businessman", "analyst reviewing data"), nunca exagerada.

Responde SOLO con JSON: {"scenes": [{"id": 1, "search_query": "stock market chart"}, {"id": 2, "search_query": "bank building"}]}"""

SERIOUS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "search_query": {"type": "string"}},
                "required": ["id", "search_query"],
            },
        }
    },
    "required": ["scenes"],
}

#: humor = biblioteca y creadores; serio = finanzas con algún toque de humor; ultra_serio = cero humor.
TONES: tuple[str, ...] = ("humor", "serio", "ultra_serio")
TONE_PROMPTS: dict[str, str] = {"serio": SERIOUS_SYSTEM_PROMPT, "ultra_serio": ULTRA_SERIOUS_SYSTEM_PROMPT}

#: Tono serio: el LLM elige por fragmento entre GIF (Giphy) e imagen (DuckDuckGo).
SERIOUS_MIXED_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "visual": {"type": "string", "enum": ["gif", "image", "creator", "none"]},
                    "library_file": {"type": "string"},
                    "search_query": {"type": "string"},
                },
                "required": ["id", "visual", "library_file", "search_query"],
            },
        }
    },
    "required": ["scenes"],
}

REACTIONS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "library_file": {"type": "string"},
                    "search_query": {"type": "string"},
                },
                "required": ["id", "library_file", "search_query"],
            },
        }
    },
    "required": ["scenes"],
}


def group_words(
    words: list[dict[str, Any]],
    min_words: int = REACTIONS_MIN_WORDS,
    max_words: int = REACTIONS_MAX_WORDS,
    min_sec: float = REACTIONS_MIN_SEC,
) -> list[list[dict[str, Any]]]:
    """Agrupa palabras en fragmentos de ``min_words``-``max_words``.

    Corta antes en la puntuación (si ya hay ``min_words``) y nunca supera
    ``max_words``. Un fragmento final demasiado corto (en palabras o en tiempo)
    se une al anterior.
    """
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for word in words:
        current.append(word)
        text = str(word["word"])
        sentence_end = text.endswith((".", "?", "!", "…"))
        if len(current) >= max_words or (
            len(current) >= min_words and text.endswith(_BREAK_PUNCT)
        ) or (sentence_end and len(current) >= 2):
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    # Fusiona fragmentos demasiado cortos con el anterior.
    merged: list[list[dict[str, Any]]] = []
    for group in groups:
        too_short = len(group) < min_words or (group[-1]["end"] - group[0]["start"]) < min_sec
        if merged and too_short and len(merged[-1]) + len(group) <= max_words + 2:
            merged[-1] = merged[-1] + group
        else:
            merged.append(group)
    return merged


PHRASE_MIN_SEC = 0.9
PHRASE_MAX_SEC = 4.0
PHRASE_MAX_WORDS = 12


def group_phrases(
    words: list[dict[str, Any]],
    min_sec: float = PHRASE_MIN_SEC,
    max_sec: float = PHRASE_MAX_SEC,
    max_words: int = PHRASE_MAX_WORDS,
) -> list[list[dict[str, Any]]]:
    """Agrupa palabras por FRASE: corta en la puntuación (. , ; : ? ! …) del guion.

    Una frase corta (< ``min_sec``) se une a la siguiente idea; una muy larga se
    parte al llegar a ``max_sec`` o ``max_words`` para que el GIF no se eternice.
    """
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for word in words:
        if current and (
            word["end"] - current[0]["start"] > max_sec or len(current) >= max_words
        ):
            groups.append(current)
            current = []
        current.append(word)
        duration = current[-1]["end"] - current[0]["start"]
        if str(word["word"]).endswith(_BREAK_PUNCT) and duration >= min_sec and len(current) >= 2:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    merged: list[list[dict[str, Any]]] = []
    for group in groups:
        too_short = group[-1]["end"] - group[0]["start"] < min_sec
        if merged and too_short and group[-1]["end"] - merged[-1][0]["start"] <= max_sec + 1.0:
            merged[-1] = merged[-1] + group
        else:
            merged.append(group)
    return merged


def segment_words(words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """``GIF_SEGMENTATION=phrase`` (por defecto): un GIF por frase; ``words``: cada 2-3 palabras."""
    if os.environ.get("GIF_SEGMENTATION", "phrase").strip().lower() == "words":
        return group_words(words)
    return group_phrases(words)


def groups_to_timings(groups: list[list[dict[str, Any]]]) -> list[tuple[float, float, str]]:
    """(inicio, fin, texto) por fragmento; cada uno dura hasta que empieza el siguiente."""
    timings: list[tuple[float, float, str]] = []
    for i, group in enumerate(groups):
        start = float(group[0]["start"])
        end = float(groups[i + 1][0]["start"]) if i + 1 < len(groups) else float(group[-1]["end"])
        timings.append((round(start, 3), round(max(end, start + 0.1), 3), " ".join(w["word"] for w in group)))
    return timings


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


_ES_STOPWORDS = {
    "que", "de", "la", "el", "en", "y", "a", "los", "las", "un", "una", "unos", "unas", "por", "con",
    "para", "es", "se", "no", "lo", "al", "del", "su", "sus", "como", "más", "mas", "pero", "o", "si",
    "ya", "le", "les", "me", "te", "mi", "tu", "yo", "muy", "cuando", "algo", "alguien", "este", "esta",
    "eso", "esto", "ese", "esa", "hay", "son", "fue", "ser", "está", "están", "todo", "toda", "porque",
}

#: Tokens de entrada que admite cada proveedor por petición. Groq gratis limita a
#: ~8000 tokens/minuto (entrada + salida); los demás aceptan catálogos enormes.
INPUT_TOKEN_BUDGET = {"groq": 5500, "ollama": 6000}
DEFAULT_TOKEN_BUDGET = 200_000


def _estimate_tokens(text: str) -> int:
    return len(text) // 3 + 1  # estimación conservadora para español y nombres raros


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-záéíóúñü0-9]+", text.lower()) if len(w) > 2 and w not in _ES_STOPWORDS}


def _shortlist(catalog: list[tuple[str, str, bool]], batch_text: str, budget: int) -> list[int]:
    """Índices del catálogo que caben en ``budget`` tokens, los más afines primero.

    Afinidad = palabras en común entre los fragmentos y la descripción del GIF,
    más un plus a los favoritos y algo de azar para que no salgan siempre los mismos.
    """
    wanted = _words(batch_text)
    scored = []
    for i, (_, line, favorite) in enumerate(catalog):
        bonus = -1.5 if line.rstrip().endswith("MARCA DE AGUA") else (1.5 if favorite else 0.0)
        score = len(wanted & _words(line)) + bonus + random.random() * 1.2
        scored.append((score, i))
    scored.sort(reverse=True)
    chosen: list[int] = []
    used = 0
    for _, i in scored:
        cost = _estimate_tokens(catalog[i][1]) + 4
        if used + cost > budget:
            continue
        chosen.append(i)
        used += cost
    return sorted(chosen)


#: Tono serio: como mucho un GIF de los creadores cada tantos fragmentos (además del gancho).
SERIOUS_CREATOR_EVERY = 7


def _serious_creators(
    picks: dict[int, dict[str, Any]],
    timings: list[tuple[float, float, str]],
    catalog: list[tuple[str, str, bool]],
    resolve: Callable[[dict[str, Any]], str],
) -> dict[int, str]:
    """Fragmentos del tono serio que llevan un GIF de los creadores favoritos.

    - El 1 siempre (gancho): el que eligió el LLM o, si no, el más afín a la primera frase.
    - Después, los que marcó el LLM, como mucho uno cada ``SERIOUS_CREATOR_EVERY`` fragmentos
      y separados entre sí; el resto se queda con su GIF o imagen del tema.
    """
    total = len(timings)
    if not total or not catalog:
        return {}
    chosen: dict[int, str] = {}
    first = picks.get(1, {})
    hook = resolve(first) if str(first.get("visual") or "").lower() == "creator" else ""
    if not hook:
        wanted = _words(timings[0][2] + " " + str(first.get("search_query") or ""))
        best = max(range(len(catalog)),
                   key=lambda i: len(wanted & _words(catalog[i][1])) + random.random() * 1.5)
        hook = catalog[best][0]
    chosen[1] = hook
    limit = max(1, total // SERIOUS_CREATOR_EVERY)
    gap = max(3, SERIOUS_CREATOR_EVERY // 2)
    for i in range(2, total + 1):
        if len(chosen) - 1 >= limit:
            break
        item = picks.get(i, {})
        if str(item.get("visual") or "").lower() != "creator" or i - max(chosen) < gap:
            continue
        hint = resolve(item)
        if hint and hint not in chosen.values():
            chosen[i] = hint
    return chosen


#: Tono serio: proporción mínima de fragmentos sin nada encima (huecos).
SERIOUS_MIN_GAP_RATIO = 0.15


def _serious_gaps(picks: dict[int, dict[str, Any]], total: int) -> set[int]:
    """Fragmentos que quedan vacíos: los que el LLM marcó "none" y, si fueron muy pocos,
    otros repartidos a lo largo del video (nunca dos seguidos ni el primero)."""
    gaps = {
        i for i, item in picks.items()
        if 1 <= i <= total and str(item.get("visual") or "").strip().lower() == "none"
    }
    # Nunca dos huecos seguidos.
    for i in sorted(gaps):
        if i - 1 in gaps:
            gaps.discard(i)
    wanted = int(total * _env_float("SERIO_GAP_RATIO", SERIOUS_MIN_GAP_RATIO))
    if len(gaps) < wanted:
        step = total / (wanted + 1)
        for k in range(1, wanted + 1):
            if len(gaps) >= wanted:
                break
            for i in (round(k * step) + d for d in (0, 1, -1, 2, -2)):
                if 2 <= i <= total and not {i - 1, i, i + 1} & gaps:
                    gaps.add(i)
                    break
    return gaps


class ReactionAnalyzer:
    """Asigna un GIF de reacción (biblioteca local o búsqueda en Giphy) a cada frase de la narración."""

    def __init__(self, provider: LLMProvider, tone: str = "humor",
                 on_quota: QuotaHandler | None = None) -> None:
        self.provider = provider
        #: Si el proveedor se agota, esta función devuelve otro con el que seguir.
        self.on_quota = on_quota
        #: "humor" = GIFs de reacción de la biblioteca; "serio"/"ultra_serio" = búsquedas genéricas de Giphy.
        self.tone = tone if tone in TONES else "humor"

    def analyze(
        self,
        words: list[dict[str, Any]],
        output_dir: Path,
        script_text: str | None = None,
        library_catalog: list[str] | None = None,
        library_files: set[str] | None = None,
        style_notes: str = "",
    ) -> list[Scene]:
        timings = groups_to_timings(segment_words(words))
        serious = self.tone != "humor"
        if serious:
            # El estilo del usuario es de humor. En "serio" la biblioteca trae solo los GIFs de los
            # creadores favoritos (gancho y algún toque); en "ultra_serio" no se usa.
            style_notes = ""
            if self.tone == "ultra_serio":
                library_catalog, library_files = None, None
        system_prompt = TONE_PROMPTS.get(self.tone, REACTIONS_SYSTEM_PROMPT)
        schema = {"serio": SERIOUS_MIXED_JSON_SCHEMA, "ultra_serio": SERIOUS_JSON_SCHEMA}.get(
            self.tone, REACTIONS_JSON_SCHEMA)
        # Catálogo con números cortos (#1, #2...) en vez de nombres de archivo: ahorra tokens.
        catalog: list[tuple[str, str, bool]] = []
        for line in library_catalog or []:
            file, _, desc = line.partition(" :: ")
            catalog.append((file.strip(), desc.strip(), desc.rstrip().endswith("FAVORITO")))
        real_names = {f.lower(): f for f in (library_files or set())}
        by_number = {f"#{i + 1}": file for i, (file, _, _) in enumerate(catalog)}
        logger.info(
            "Modo reacciones, tono %s: %d fragmentos (%s); biblioteca con %d GIFs",
            self.tone, len(timings), os.environ.get("GIF_SEGMENTATION", "phrase"), len(catalog),
        )

        full_catalog_cost = sum(_estimate_tokens(desc) + 4 for _, desc, _ in catalog)
        sized_for = ""

        picks: dict[int, dict[str, Any]] = {}
        start = 0
        while start < len(timings):
            # Presupuesto del proveedor actual (puede cambiar a mitad si uno se agota).
            budget = _env_int("LLM_INPUT_TOKENS", INPUT_TOKEN_BUDGET.get(self.provider.name, DEFAULT_TOKEN_BUDGET))
            # Con presupuesto corto, tandas más pequeñas: cada tanda recibe su propia selección del catálogo.
            batch_size = REACTIONS_BATCH if full_catalog_cost + 2500 <= budget else 15
            if batch_size != REACTIONS_BATCH and sized_for != self.provider.name:
                logger.info(
                    "El catálogo (~%d tokens) no cabe entero en %s: cada tanda de %d fragmentos recibe los GIFs más afines",
                    full_catalog_cost, self.provider.name, batch_size,
                )
            sized_for = self.provider.name
            batch = [
                {"id": i + 1, "text": text}
                for i, (_, _, text) in enumerate(timings)
                if start <= i < start + batch_size
            ]
            parts = []
            if script_text and script_text.strip():
                parts.append(
                    "GUION ORIGINAL (para entender el contexto y el tono; ignora sus tiempos):\n<<<\n"
                    + script_text.strip() + "\n>>>"
                )
            if style_notes.strip():
                parts.append("ESTILO DEL USUARIO:\n" + style_notes.strip())
            fragments = "FRAGMENTOS:\n" + json.dumps(batch, ensure_ascii=False, indent=1)
            if not serious or catalog:
                fixed = _estimate_tokens(system_prompt + "\n".join(parts) + fragments) + 60 * len(batch)
                indexes = _shortlist(catalog, " ".join(b["text"] for b in batch), budget - fixed)
                lines = [f"#{i + 1} :: {catalog[i][1]}" for i in indexes]
                header = "CREADORES" if serious else "BIBLIOTECA"
                parts.append(f"{header}:\n" + ("\n".join(lines) if lines else "(vacía: usa siempre search_query)"))
            parts.append(fragments)
            parts.append('Devuelve {"scenes": [...]} con un elemento por fragmento.')
            try:
                data = self.provider.complete_json(system_prompt, "\n\n".join(parts), schema=schema)
            except LLMResponseError as exc:
                logger.warning("%s", exc)
                data = {}
            except QuotaExhaustedError as exc:
                replacement = self.on_quota(exc) if self.on_quota else None
                if replacement is None:
                    raise
                logger.warning(
                    "Continuando con %s (%s) desde el fragmento %d", replacement.name, replacement.model, start + 1,
                )
                self.provider = replacement
                continue  # la misma tanda, con el nuevo modelo
            for item in data.get("scenes") or []:
                try:
                    picks[int(item["id"])] = item
                except (KeyError, TypeError, ValueError):
                    continue
            start += batch_size

        scenes: list[Scene] = []
        used_library = 0
        gaps = _serious_gaps(picks, len(timings)) if self.tone == "serio" else set()

        def resolve(item: dict[str, Any]) -> str:
            raw = str(item.get("library_file") or "").strip()
            number = "#" + raw.lstrip("#").split()[0] if raw and raw.lstrip("#")[:1].isdigit() else ""
            hint = by_number.get(number) or real_names.get(raw.lower(), "")
            if raw and not hint:
                logger.debug("El LLM eligió un GIF que no existe: %r", raw)
            return hint

        creators: dict[int, str] = {}
        if self.tone == "serio" and catalog:
            creators = _serious_creators(picks, timings, catalog, resolve)
            gaps -= set(creators)
        for i, (start_sec, end_sec, text) in enumerate(timings, start=1):
            if i in gaps:
                continue  # hueco: sin GIF, se ve el presentador
            item = picks.get(i, {})
            hint = creators.get(i, "") if serious else resolve(item)
            used_library += bool(hint)
            query = str(item.get("search_query") or "").strip() or ("business finance" if serious else "reaction")
            # Tono serio: "image" = foto de DuckDuckGo; el resto, GIF.
            image = (self.tone == "serio" and not hint
                     and str(item.get("visual") or "").strip().lower() == "image")
            scenes.append(Scene(
                id=i, text_segment=text, start_sec=start_sec, end_sec=end_sec,
                visual_type="image" if image else "meme", search_query=query, animation="static",
                asset_hint=hint,
            ))
        missing = len(timings) - len(picks)
        if missing:
            logger.warning("El LLM no asignó GIF a %d fragmento(s); usarán una búsqueda genérica", missing)
        images = sum(s.visual_type == "image" for s in scenes)
        if self.tone == "serio":
            logger.info(
                "Tono serio: %d GIFs del tema, %d imágenes de DuckDuckGo, %d de tus creadores (%s) y %d huecos",
                len(scenes) - images - len(creators), images, len(creators),
                ", ".join(f"#{i}" for i in sorted(creators)) or "-", len(gaps),
            )
        else:
            logger.info("GIFs: %d de la biblioteca, %d a buscar en Giphy", used_library, len(scenes) - used_library)

        output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": "reactions",
            "tone": self.tone,
            "provider": self.provider.name,
            "model": self.provider.model,
            "used_script": bool(script_text and script_text.strip()),
            "scenes": [s.to_dict() for s in scenes],
        }
        (output_dir / SCENES_FILENAME).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return scenes
