"""auto-broll: genera B-roll sincronizado + timeline.xml (XMEML v4) para Premiere Pro.

Flujo:
    audio (.mp3/.wav) ──► transcriber (faster-whisper) ──► transcript.json
                     [+ guion .txt opcional]
                         ──► analyzer (Groq / Ollama) ──► scenes.json
                         ──► fetcher (DDG / Pexels)   ──► assets/broll_NNN.*
                         ──► exporter                 ──► timeline.xml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

SUPPORTED_AUDIO = {".mp3", ".wav"}

logger = logging.getLogger("auto-broll")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="auto-broll",
        description=(
            "Descarga B-roll sincronizado con la locución de LaFe-tool y "
            "exporta timeline.xml (XMEML v4, 1080x1920 @ 30fps) para Premiere Pro."
        ),
    )
    parser.add_argument("--audio", required=True, type=Path, help="Audio de locución (.mp3 o .wav).")
    parser.add_argument("--script", type=Path, default=None, help="Guion original (.txt) opcional.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Carpeta donde se crea la carpeta del proyecto, con el nombre del audio "
             "(por defecto, la carpeta actual). Cada vídeo va en su propia carpeta.",
    )
    parser.add_argument(
        "--provider",
        choices=("cloud", "gemini", "local", "claude"),
        default="cloud",
        help=(
            "cloud = Groq (gpt-oss-120b, gratis), gemini = Google Gemini Flash (gratis), "
            "local = Ollama (qwen2.5:7b), claude = Claude Code con tu plan Pro/Max."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Modelo concreto del proveedor (p. ej. openai/gpt-oss-20b, gemini-flash-lite-latest, opus). "
             "Por defecto, el de .env o el del proveedor.",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Modelo de faster-whisper (tiny, base, small, medium, large-v3...). Por defecto: base.",
    )
    parser.add_argument(
        "--mode",
        choices=("reactions", "classic"),
        default="reactions",
        help=(
            "reactions (por defecto) = un GIF de reacción cada 2-3 palabras, biblioteca local "
            "primero y Giphy después; classic = escenas de 1.5-6 s con memes, imágenes y vídeo stock."
        ),
    )
    parser.add_argument(
        "--tone",
        choices=("humor", "serio", "ultra_serio"),
        default="humor",
        help=(
            "Tono del guion (modo reactions). humor = biblioteca local y creadores favoritos; "
            "serio = finanzas: gancho con un GIF de tus creadores, GIFs genéricos e imágenes del tema, cortes secos y huecos; "
            "ultra_serio = totalmente serio, sin nada de humor y con movimiento sobrio."
        ),
    )
    parser.add_argument(
        "--library",
        type=Path,
        default=None,
        help="Carpeta de la biblioteca de GIFs (por defecto GIF_LIBRARY_DIR de .env).",
    )
    parser.add_argument(
        "--layout",
        choices=("original", "square", "cover"),
        default=None,
        help="original = proporción original del GIF, centrado; square = cuadro 1:1 centrado; "
             "cover = pantalla completa. Por defecto: original en reactions, cover en classic.",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Reutiliza transcript.json / scenes.json existentes en la carpeta de salida.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Logs detallados.")
    return parser.parse_args(argv)


def validate_inputs(args: argparse.Namespace) -> tuple[Path, Path | None, Path]:
    audio: Path = args.audio.expanduser().resolve()
    if not audio.is_file():
        raise SystemExit(f"[error] No existe el audio: {audio}")
    if audio.suffix.lower() not in SUPPORTED_AUDIO:
        raise SystemExit(f"[error] Formato no soportado '{audio.suffix}'. Usa .mp3 o .wav.")

    script: Path | None = None
    if args.script is not None:
        script = args.script.expanduser().resolve()
        if not script.is_file():
            raise SystemExit(f"[error] No existe el guion: {script}")

    from src.projects import project_dir

    base: Path = (args.output or Path.cwd()).expanduser().resolve()
    # <carpeta elegida>/<nombre del audio>/: nueva para cada vídeo; con --reuse, la existente.
    output = project_dir(base, audio.stem, args.reuse)
    output.mkdir(parents=True, exist_ok=True)
    return audio, script, output


def read_script(path: Path) -> str:
    """Lee el guion tolerando UTF-8 con BOM y archivos guardados en ANSI (cp1252)."""
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=encoding).strip()
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace").strip()


def _scenes_mode(path: Path) -> str:
    """Modo (y tono, en reactions) con el que se generó un scenes.json ("classic" si es antiguo)."""
    try:
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
        mode = str(data.get("mode") or "classic")
        return f"{mode}:{data.get('tone') or 'humor'}" if mode == "reactions" else mode
    except (OSError, ValueError, AttributeError):
        return "classic"


#: Prefijo de las líneas para la interfaz gráfica (protocolo por stdout/stdin).
GUI_MARK = "@@"
_PROVIDER_CLI = {"groq": "cloud", "gemini": "gemini", "ollama": "local", "claude-code": "claude"}


def ask_replacement(exc: "Exception") -> "object | None":
    """Un modelo se agotó: pide otro por stdin (terminal o interfaz) y lo devuelve; None = cancelar.

    Respuesta aceptada: ``proveedor`` o ``proveedor:modelo`` (cloud, gemini, local, claude),
    o una línea JSON ``{"provider": ..., "model": ...}``. Línea vacía = cancelar.
    """
    import json

    from src.analyzer import get_provider

    info = {
        "provider": _PROVIDER_CLI.get(getattr(exc, "provider", ""), getattr(exc, "provider", "")),
        "model": getattr(exc, "model", ""),
        "detail": str(getattr(exc, "detail", ""))[:300],
    }
    print(f"{GUI_MARK}QUOTA {json.dumps(info, ensure_ascii=False)}", flush=True)
    logger.warning("%s", exc)
    for _ in range(5):
        print(
            "Elige otro para continuar: proveedor[:modelo] (cloud, gemini, local, claude; "
            "p. ej. gemini o cloud:openai/gpt-oss-20b). Enter = cancelar: ",
            end="", flush=True,
        )
        try:
            line = sys.stdin.readline()
        except (OSError, ValueError):
            return None
        if not sys.stdin.isatty():
            print(flush=True)  # sin eco en una tubería: cierra la línea de la pregunta
        line = (line or "").strip()
        if not line:
            return None
        try:
            if line.startswith("{"):
                choice = json.loads(line)
                name, model = str(choice.get("provider") or ""), str(choice.get("model") or "")
            else:
                name, _, model = line.partition(":")
            provider = get_provider(name.strip(), model.strip() or None)
        except (RuntimeError, ValueError) as err:
            print(f"{GUI_MARK}QUOTA_ERROR {err}", flush=True)
            logger.error("%s", err)
            continue
        print(f"{GUI_MARK}PROVIDER {_PROVIDER_CLI.get(provider.name, provider.name)}:{provider.model}", flush=True)
        return provider
    return None


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Silencia librerías ruidosas salvo en modo verbose.
    if not args.verbose:
        for noisy in (
            "httpx", "httpx2", "httpcore", "urllib3", "openai",
            "faster_whisper", "primp", "ddgs", "duckduckgo_search",
        ):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    load_dotenv()
    audio, script_path, output = validate_inputs(args)
    logger.info("Audio:   %s", audio)
    logger.info("Guion:   %s", script_path or "(no) -> solo transcripción")
    logger.info("Salida:  %s", output)

    # Imports diferidos: --help funciona aunque falten dependencias pesadas.
    from src.analyzer import ReactionAnalyzer, SceneAnalyzer, get_provider, load_scenes
    from src.exporter import export_timeline
    from src.fetcher import AssetFetcher
    from src.library import GifLibrary
    from src.transcriber import load_transcript, load_words, transcribe

    reactions = args.mode == "reactions"
    tone = args.tone if reactions else "humor"
    layout = args.layout or ("original" if reactions else "cover")
    logger.info("Modo:    %s (encuadre %s)", args.mode, layout)
    if reactions:
        logger.info("Tono:    %s", tone.replace("_", " "))

    # Biblioteca local (se sincroniza y etiqueta lo nuevo con Gemini). Es de humor:
    # en los tonos serios no se usa y los GIFs salen de Giphy genérico.
    library = None
    if tone != "ultra_serio":  # en "serio" solo se usan los GIFs de los creadores favoritos
        library = GifLibrary.from_env(args.library.expanduser().resolve() if args.library else None)
    if library is not None:
        from src.sources import giphy_priority_users

        users = giphy_priority_users()
        if users and os.environ.get("GIPHY_API_KEY"):
            library.sync_giphy_users(users, os.environ["GIPHY_API_KEY"])
        library.refresh()
    elif reactions and tone == "humor":
        logger.warning("Sin biblioteca (define GIF_LIBRARY_DIR en .env o usa --library): todo saldrá de Giphy")

    # 1) Transcripción
    transcript_json = output / "transcript.json"
    if args.reuse and transcript_json.is_file():
        logger.info("[1/4] Reutilizando %s", transcript_json.name)
        segments = load_transcript(transcript_json)
    else:
        logger.info("[1/4] Transcribiendo con faster-whisper (%s)...", args.whisper_model)
        segments = transcribe(audio, output, model_size=args.whisper_model)
    if not segments:
        logger.error("La transcripción no produjo segmentos. ¿El audio tiene voz?")
        return 1
    logger.info("      %d segmentos (%.1fs)", len(segments), segments[-1].end_sec)

    # 2) Análisis con LLM
    scenes_json = output / "scenes.json"
    if args.reuse and scenes_json.is_file() and _scenes_mode(scenes_json) == (f"reactions:{tone}" if reactions else args.mode):
        logger.info("[2/4] Reutilizando %s", scenes_json.name)
        scenes = load_scenes(scenes_json)
    else:
        script_text = read_script(script_path) if script_path else None
        provider = get_provider(args.provider, args.model)
        logger.info("[2/4] Generando escenas con %s (%s)...", args.provider, provider.model)
        if reactions:
            words = load_words(transcript_json)
            if not words:
                logger.error("transcript.json no tiene tiempos por palabra; vuelve a transcribir sin --reuse.")
                return 1
            scenes = ReactionAnalyzer(provider, tone=tone, on_quota=ask_replacement).analyze(
                words,
                output,
                script_text=script_text,
                library_catalog=library.catalog(creators_only=tone == "serio") if library else None,
                library_files=set(library.entries) if library else None,
                style_notes=library.style_notes() if library and tone == "humor" else "",
            )
        else:
            scenes = SceneAnalyzer(provider, on_quota=ask_replacement).analyze(segments, output, script_text=script_text)
    if not scenes:
        logger.error("El LLM no generó escenas válidas.")
        return 1
    logger.info("      %d escenas", len(scenes))

    # 3) Descarga de recursos
    # Nunca se borra ni se sobrescribe nada: Premiere puede tener abiertos los clips de una
    # ejecución anterior. Si ya hay recursos (p. ej. con --reuse), se usa assets_2, assets_3...
    from src.projects import unique_dir, unique_file

    assets_dir = unique_dir(output, "assets")
    logger.info("[3/4] Descargando recursos en %s", assets_dir)
    fetcher = AssetFetcher(assets_dir, library=library, tone=tone)
    if reactions:
        # Las imágenes y GIFs sin movimiento duran menos: su fragmento se reparte entre varios.
        fetcher.static_max_sec = float(os.environ.get("GIF_STATIC_MAX_SEC", "2.0") or 2.0)
    assets = fetcher.fetch_all(scenes)
    logger.info("      %d clips para %d fragmentos (las imágenes fijas se reparten con otros GIFs)", len(assets), len(scenes))
    if not assets:
        logger.error("No se pudo descargar ningún recurso; no se genera timeline.xml.")
        return 1

    # 4) Exportación XMEML
    logger.info("[4/4] Exportando timeline.xml")
    timeline = export_timeline(
        assets,
        unique_file(output, "timeline", ".xml"),
        sequence_name=f"auto-broll_{audio.stem}",
        audio_path=audio,
        total_duration_sec=segments[-1].end_sec,
        layout=layout,
        calm=tone == "ultra_serio",
        cuts=tone == "serio",
    )
    logger.info("Listo: %s", timeline)
    print(f"{GUI_MARK}DONE {timeline}", flush=True)
    return 0


def main() -> None:
    try:
        sys.exit(run())
    except KeyboardInterrupt:
        logger.warning("Cancelado por el usuario.")
        sys.exit(130)
    except RuntimeError as exc:  # errores de configuración (API key, Ollama caído, etc.)
        logger.error("%s", exc)
        # 3 = modelo agotado y no se eligió otro (la transcripción queda guardada: usa --reuse).
        sys.exit(3 if type(exc).__name__ == "QuotaExhaustedError" else 1)


if __name__ == "__main__":
    main()
