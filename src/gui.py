"""Interfaz gráfica de auto-broll (CustomTkinter).

La ventana solo configura y vigila: el pipeline (Whisper, LLM, descargas) corre en
un subproceso ``main.py``, así la interfaz nunca se congela y se puede cancelar.

Protocolo con ``main.py`` (líneas de stdout que empiezan por ``@@``):
- ``@@QUOTA {json}``: un modelo se agotó; la interfaz pide otro y lo manda por stdin
  como ``{"provider": ..., "model": ...}`` (línea vacía = cancelar).
- ``@@QUOTA_ERROR msg``: el sustituto no se pudo usar (p. ej. falta su clave).
- ``@@PROVIDER prov:modelo``: se continúa con ese modelo.
- ``@@DONE ruta``: timeline.xml escrito.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any, Callable

import customtkinter as ctk

from .projects import project_dir, safe_name

REPO = Path(__file__).resolve().parent.parent
ENV_FILE = REPO / ".env"
ENV_EXAMPLE = REPO / ".env.example"
SETTINGS_FILE = Path.home() / ".auto-broll" / "gui.json"
MODEL_CACHE_HOURS = 24
MAX_LOG_LINES = 4000

#: Proveedor (valor de --provider) -> (nombre visible, variable de la clave, dónde conseguirla).
PROVIDERS: dict[str, tuple[str, str | None, str]] = {
    "cloud": ("Groq · nube, gratis", "GROQ_API_KEY", "https://console.groq.com/keys"),
    "gemini": ("Gemini · nube, gratis", "GEMINI_API_KEY", "https://aistudio.google.com/apikey"),
    "local": ("Ollama · en tu PC", None, "https://ollama.com"),
    "claude": ("Claude Code · plan Pro/Max", None, "https://claude.com/claude-code"),
}
PROVIDER_BY_LABEL = {label: key for key, (label, _, _) in PROVIDERS.items()}

TONES: dict[str, tuple[str, str]] = {
    "humor": ("Humor", "Tu biblioteca de GIFs y tus creadores favoritos. Movimiento dinámico con transiciones."),
    "serio": ("Serio", "Finanzas y temas serios: gancho inicial con un GIF de tus creadores y alguno suelto; "
                       "el resto, GIFs e imágenes del tema y huecos sin nada. Cortes secos."),
    "ultra_serio": ("Ultra serio", "Cero humor: vídeo stock o GIFs filtrados de finanzas. Movimiento sobrio."),
}
TONE_BY_LABEL = {label: key for key, (label, _) in TONES.items()}

API_KEYS: list[tuple[str, str, str]] = [
    ("GROQ_API_KEY", "Groq (IA principal)", "https://console.groq.com/keys"),
    ("GEMINI_API_KEY", "Gemini (IA y análisis de GIFs)", "https://aistudio.google.com/apikey"),
    ("GIPHY_API_KEY", "Giphy (GIFs)", "https://developers.giphy.com/dashboard/"),
    ("PEXELS_API_KEY", "Pexels (vídeo stock, opcional)", "https://www.pexels.com/api/"),
    ("PIXABAY_API_KEY", "Pixabay (opcional)", "https://pixabay.com/api/docs/"),
]

WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v3")
LAYOUTS = {"Automático": "", "Proporción original": "original", "Cuadrado 1:1": "square",
           "Pantalla completa": "cover"}
MODES = {"Reacciones (GIF por frase)": "reactions", "Clásico (escenas largas)": "classic"}
STEPS = ("Transcribir", "Analizar", "Descargar", "Exportar")

COLORS = {
    "bg": ("#f3f4f6", "#16171b"),
    "card": ("#ffffff", "#1f2126"),
    "muted": ("#6b7280", "#8b909a"),
    "ok": ("#15803d", "#5fd68a"),
    "warn": ("#b45309", "#e8b45a"),
    "error": ("#b91c1c", "#ff7070"),
    "accent": ("#2563eb", "#4f8cff"),
}

_LOG_PREFIX = re.compile(r"^(\d\d:\d\d:\d\d) (\w+)\s+[\w.\-]+: ")
_STEP = re.compile(r"\[(\d)/4\]")
_FETCH = re.compile(r"src\.fetcher: \[(\d+)/(\d+)\]")


# --------------------------------------------------------------------------- #
# .env y ajustes
# --------------------------------------------------------------------------- #
def _read_env_lines() -> list[str]:
    if not ENV_FILE.exists():
        if ENV_EXAMPLE.exists():
            shutil.copyfile(ENV_EXAMPLE, ENV_FILE)
        else:
            ENV_FILE.write_text("", encoding="utf-8")
    return ENV_FILE.read_text(encoding="utf-8-sig").splitlines()


def env_has(key: str) -> bool:
    """¿Tiene ``key`` un valor en .env? (nunca se lee ni se muestra el valor)."""
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=\s*\S")
    try:
        return any(pattern.match(line) for line in _read_env_lines())
    except OSError:
        return False


def env_set(key: str, value: str) -> None:
    """Escribe ``KEY=valor`` en .env (sustituye la línea existente, aunque esté comentada)."""
    lines = _read_env_lines()
    pattern = re.compile(rf"^\s*#?\s*{re.escape(key)}\s*=")
    for i, line in enumerate(lines):
        if pattern.match(line):
            lines[i] = f"{key}={value}"
            break
    else:
        lines.append(f"{key}={value}")
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_settings() -> dict[str, Any]:
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(data: dict[str, Any]) -> None:
    try:
        SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def default_output(audio: Path) -> Path:
    """Carpeta donde se crea la del proyecto (por defecto, junto al audio)."""
    return audio.parent


# --------------------------------------------------------------------------- #
# Subproceso del pipeline
# --------------------------------------------------------------------------- #
class PipelineRun:
    """``main.py`` en un subproceso; sus líneas llegan a ``lines`` desde un hilo lector."""

    def __init__(self, args: list[str]) -> None:
        python = Path(sys.executable)
        console_python = python.with_name("python.exe")  # pythonw no tiene consola, python sí
        exe = str(console_python if console_python.exists() else python)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        self.lines: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.cancelled = False
        self.started = time.monotonic()
        self.proc = subprocess.Popen(
            [exe, "-u", str(REPO / "main.py"), *args],
            cwd=REPO,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.put(("line", line.rstrip("\r\n")))
        self.lines.put(("exit", self.proc.wait()))

    def send(self, text: str) -> None:
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(text + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            pass

    @property
    def running(self) -> bool:
        return self.proc.poll() is None

    def cancel(self) -> None:
        self.cancelled = True
        if not self.running:
            return
        if os.name == "nt":
            # /T: también los hijos (p. ej. la CLI de Claude Code).
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                           capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            self.proc.terminate()


# --------------------------------------------------------------------------- #
# Ventana base con arrastrar y soltar (si tkinterdnd2 está instalado)
# --------------------------------------------------------------------------- #
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD

    class _Window(ctk.CTk, TkinterDnD.DnDWrapper):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.TkdndVersion = TkinterDnD._require(self)

    HAS_DND = True
except Exception:  # noqa: BLE001 - dependencia opcional
    _Window = ctk.CTk  # type: ignore[misc,assignment]
    DND_FILES = ""
    HAS_DND = False


# --------------------------------------------------------------------------- #
# Diálogos
# --------------------------------------------------------------------------- #
class _Dialog(ctk.CTkToplevel):
    def __init__(self, app: "App", title: str, width: int, height: int) -> None:
        super().__init__(app)
        self.app = app
        self.title(title)
        self.geometry(f"{width}x{height}+{app.winfo_x() + 120}+{app.winfo_y() + 90}")
        self.resizable(False, False)
        self.transient(app)
        self.after(50, self._modal)

    def _modal(self) -> None:
        try:
            self.grab_set()
            self.focus_force()
        except Exception:  # noqa: BLE001 - la ventana pudo cerrarse ya
            pass


class KeysDialog(_Dialog):
    """Claves de API: muestra solo si están puestas y permite pegar nuevas (no muestra las actuales)."""

    def __init__(self, app: "App", on_saved: Callable[[], None] | None = None) -> None:
        super().__init__(app, "Claves de API", 620, 120 + 62 * len(API_KEYS))
        self.on_saved = on_saved
        self.entries: dict[str, ctk.CTkEntry] = {}
        ctk.CTkLabel(
            self, text="Pega una clave solo si quieres ponerla o cambiarla. Se guardan en .env, en tu PC.",
            text_color=COLORS["muted"], wraplength=580, justify="left",
        ).pack(anchor="w", padx=20, pady=(16, 8))
        for key, label, url in API_KEYS:
            row = ctk.CTkFrame(self, fg_color="transparent")
            row.pack(fill="x", padx=20, pady=4)
            present = env_has(key)
            ctk.CTkLabel(row, text=label, width=190, anchor="w").pack(side="left")
            entry = ctk.CTkEntry(row, show="•", width=230,
                                 placeholder_text="✓ configurada" if present else "sin configurar")
            entry.pack(side="left", padx=6)
            self.entries[key] = entry
            ctk.CTkLabel(row, text="✓" if present else "—", width=20,
                         text_color=COLORS["ok"] if present else COLORS["muted"]).pack(side="left")
            ctk.CTkButton(row, text="Conseguir", width=86, fg_color="transparent", border_width=1,
                          command=lambda u=url: webbrowser.open(u)).pack(side="left", padx=(6, 0))
        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.pack(fill="x", padx=20, pady=16)
        ctk.CTkButton(buttons, text="Guardar", width=110, command=self._save).pack(side="right")
        ctk.CTkButton(buttons, text="Cerrar", width=90, fg_color="transparent", border_width=1,
                      command=self.destroy).pack(side="right", padx=8)

    def _save(self) -> None:
        changed = False
        for key, entry in self.entries.items():
            value = entry.get().strip()
            if value:
                if re.search(r"\s", value):
                    messagebox.showerror("Clave no válida", f"{key} no puede tener espacios.", parent=self)
                    return
                env_set(key, value)
                changed = True
        self.destroy()
        if changed and self.on_saved:
            self.on_saved()


class QuotaDialog(_Dialog):
    """Un modelo se agotó a mitad: elegir otro con el que continuar."""

    def __init__(self, app: "App", info: dict[str, Any], error: str = "") -> None:
        super().__init__(app, "Modelo agotado", 560, 330 if error else 300)
        self.answered = False
        exhausted = str(info.get("provider") or "")
        model = str(info.get("model") or "")
        name = PROVIDERS.get(exhausted, (exhausted,))[0].split(" ·")[0]
        ctk.CTkLabel(self, text=f"{name} ({model}) se agotó",
                     font=ctk.CTkFont(size=17, weight="bold")).pack(anchor="w", padx=22, pady=(18, 2))
        ctk.CTkLabel(
            self, text="El trabajo está en pausa. Elige otro proveedor o modelo y seguirá desde donde se quedó, "
                       "sin repetir la transcripción.",
            text_color=COLORS["muted"], wraplength=510, justify="left",
        ).pack(anchor="w", padx=22)
        if error:
            ctk.CTkLabel(self, text=error[:220], text_color=COLORS["error"], wraplength=510,
                         justify="left").pack(anchor="w", padx=22, pady=(8, 0))

        form = ctk.CTkFrame(self, fg_color="transparent")
        form.pack(fill="x", padx=22, pady=14)
        suggestion = next((p for p in ("gemini", "cloud", "claude", "local")
                           if p != exhausted and app.provider_ready(p)), exhausted)
        self.provider_menu = ctk.CTkOptionMenu(form, values=[v[0] for v in PROVIDERS.values()], width=240,
                                               command=lambda _: self._provider_changed())
        self.provider_menu.set(PROVIDERS[suggestion][0])
        self.provider_menu.grid(row=0, column=0, sticky="w")
        self.model_box = ctk.CTkComboBox(form, values=[], width=240)
        self.model_box.grid(row=0, column=1, padx=(10, 0))
        self.status = ctk.CTkLabel(form, text="", text_color=COLORS["muted"], anchor="w")
        self.status.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self._exhausted = (exhausted, model)
        self._provider_changed()

        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.pack(fill="x", padx=22, pady=(0, 16), side="bottom")
        ctk.CTkButton(buttons, text="Continuar", width=120, command=self._continue).pack(side="right")
        ctk.CTkButton(buttons, text="Cancelar el trabajo", width=150, fg_color="transparent", border_width=1,
                      command=self._cancel).pack(side="right", padx=8)
        ctk.CTkButton(buttons, text="Claves API", width=100, fg_color="transparent", border_width=1,
                      command=lambda: KeysDialog(self.app, self._provider_changed)).pack(side="left")
        self.protocol("WM_DELETE_WINDOW", self._cancel)

    def _provider(self) -> str:
        return PROVIDER_BY_LABEL[self.provider_menu.get()]

    def _provider_changed(self) -> None:
        provider = self._provider()
        if not self.app.provider_ready(provider):
            self.status.configure(text=f"Falta {PROVIDERS[provider][1]}: pulsa «Claves API».",
                                  text_color=COLORS["warn"])
        else:
            self.status.configure(text="Cargando modelos…", text_color=COLORS["muted"])

        def filled(models: list[str], error: str) -> None:
            if not self.winfo_exists() or self._provider() != provider:
                return
            # El modelo agotado, al final: probablemente siga sin cuota.
            if provider == self._exhausted[0]:
                models = [m for m in models if m != self._exhausted[1]] + [self._exhausted[1]]
            self.model_box.configure(values=models)
            self.model_box.set(models[0] if models else "")
            if error:
                self.status.configure(text=error[:120], text_color=COLORS["warn"])
            elif self.app.provider_ready(provider):
                self.status.configure(text=f"{len(models)} modelos disponibles", text_color=COLORS["muted"])

        self.app.load_models(provider, filled)

    def _continue(self) -> None:
        provider = self._provider()
        if not self.app.provider_ready(provider):
            KeysDialog(self.app, self._provider_changed)
            return
        self.answered = True
        self.app.answer_quota(provider, self.model_box.get().strip())
        self.destroy()

    def _cancel(self) -> None:
        if not self.answered:
            self.answered = True
            self.app.answer_quota(None, "")
        self.destroy()


# --------------------------------------------------------------------------- #
# Ventana principal
# --------------------------------------------------------------------------- #
class App(_Window):
    def __init__(self, files: list[str] | None = None) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        super().__init__(fg_color=COLORS["bg"])
        self.title("auto-broll")
        self.geometry("1180x780")
        self.minsize(1000, 660)

        self.settings = load_settings()
        self.run: PipelineRun | None = None
        self.timeline: Path | None = None
        self._ui_calls: queue.Queue[Callable[[], None]] = queue.Queue()
        self._models_loading: dict[str, list[Callable[[list[str], str], None]]] = {}
        self._output_custom = False
        self._last_error = ""
        self._summary = ""
        self._quota_info: dict[str, Any] = {}
        self._fonts = {
            "title": ctk.CTkFont(size=22, weight="bold"),
            "h": ctk.CTkFont(size=14, weight="bold"),
            "small": ctk.CTkFont(size=12),
            "mono": ctk.CTkFont(family="Consolas", size=12),
        }

        self.grid_columnconfigure(0, weight=0, minsize=450)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_settings()
        self._build_progress()
        self._restore()
        if files:
            self._take_files(files)
        if HAS_DND:
            self.drop_target_register(DND_FILES)
            self.dnd_bind("<<Drop>>", lambda e: self._take_files(list(self.tk.splitlist(e.data))))

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(40, self._pump)
        self.after(300, lambda: self._refresh_models(force=False))

    # ------------------------------------------------------------ construcción
    def _card(self, parent: Any, title: str) -> ctk.CTkFrame:
        card = ctk.CTkFrame(parent, fg_color=COLORS["card"], corner_radius=12)
        card.pack(fill="x", padx=4, pady=(0, 12))
        ctk.CTkLabel(card, text=title, font=self._fonts["h"]).pack(anchor="w", padx=16, pady=(12, 6))
        return card

    def _build_settings(self) -> None:
        left = ctk.CTkScrollableFrame(self, fg_color="transparent", width=430)
        left.grid(row=0, column=0, sticky="nsew", padx=(16, 8), pady=16)

        head = ctk.CTkFrame(left, fg_color="transparent")
        head.pack(fill="x", padx=4, pady=(0, 12))
        ctk.CTkLabel(head, text="auto-broll", font=self._fonts["title"]).pack(side="left")
        ctk.CTkButton(head, text="Claves API", width=100, fg_color="transparent", border_width=1,
                      command=lambda: KeysDialog(self, self._keys_saved)).pack(side="right")

        # Archivos
        files = self._card(left, "Archivos")
        self.audio_var = ctk.StringVar()
        self.script_var = ctk.StringVar()
        self.output_var = ctk.StringVar()
        self._file_row(files, "Audio", self.audio_var, self._pick_audio)
        self._file_row(files, "Guion (opcional)", self.script_var, self._pick_script, clear=True)
        self._file_row(files, "Guardar en", self.output_var, self._pick_output)
        self.project_label = ctk.CTkLabel(files, text="", text_color=COLORS["muted"], font=self._fonts["small"],
                                          anchor="w", justify="left", wraplength=390)
        self.project_label.pack(anchor="w", padx=16, pady=(0, 6))
        hint = "Arrastra el audio y el guion a esta ventana." if HAS_DND else "Elige el audio (.mp3 o .wav)."
        ctk.CTkLabel(files, text=hint, text_color=COLORS["muted"], font=self._fonts["small"]).pack(
            anchor="w", padx=16, pady=(0, 4))
        self.reuse_var = ctk.BooleanVar(value=False)
        self.reuse_check = ctk.CTkCheckBox(files, text="Reutilizar lo ya generado en esa carpeta",
                                           variable=self.reuse_var, font=self._fonts["small"],
                                           command=lambda: self._output_changed())
        self.reuse_check.pack(anchor="w", padx=16, pady=(2, 14))
        self.audio_var.trace_add("write", lambda *_: self._audio_changed())
        self.output_var.trace_add("write", lambda *_: self._output_changed())

        # Tono
        tone = self._card(left, "Tono del guion")
        self.tone_buttons = ctk.CTkSegmentedButton(
            tone, values=[label for label, _ in TONES.values()], command=lambda _: self._tone_changed())
        self.tone_buttons.pack(fill="x", padx=16)
        self.tone_desc = ctk.CTkLabel(tone, text="", text_color=COLORS["muted"], wraplength=390,
                                      justify="left", font=self._fonts["small"])
        self.tone_desc.pack(anchor="w", padx=16, pady=(8, 14))

        # IA
        ai = self._card(left, "Inteligencia artificial")
        row = ctk.CTkFrame(ai, fg_color="transparent")
        row.pack(fill="x", padx=16)
        self.provider_menu = ctk.CTkOptionMenu(row, values=[v[0] for v in PROVIDERS.values()], width=176,
                                               command=lambda _: self._provider_changed())
        self.provider_menu.pack(side="left")
        self.refresh_btn = ctk.CTkButton(row, text="⟳", width=34, command=lambda: self._refresh_models(True))
        self.refresh_btn.pack(side="right")
        self.model_box = ctk.CTkComboBox(row, values=[], width=196)
        self.model_box.pack(side="right", padx=6)
        self.ai_status = ctk.CTkLabel(ai, text="", font=self._fonts["small"], anchor="w",
                                      text_color=COLORS["muted"])
        self.ai_status.pack(fill="x", padx=16, pady=(6, 2))
        ctk.CTkLabel(ai, text="Si el modelo se agota a mitad, podrás elegir otro y seguirá donde se quedó.",
                     text_color=COLORS["muted"], font=self._fonts["small"], wraplength=390,
                     justify="left").pack(anchor="w", padx=16, pady=(0, 14))

        # Opciones avanzadas (plegables)
        adv = ctk.CTkFrame(left, fg_color=COLORS["card"], corner_radius=12)
        adv.pack(fill="x", padx=4, pady=(0, 12))
        self.adv_toggle = ctk.CTkButton(adv, text="Opciones avanzadas  ▸", anchor="w", fg_color="transparent",
                                        hover=False, font=self._fonts["h"], text_color=("gray10", "gray90"),
                                        command=self._toggle_advanced)
        self.adv_toggle.pack(fill="x", padx=6, pady=6)
        self.adv_body = ctk.CTkFrame(adv, fg_color="transparent")
        self.whisper_menu = self._option_row(self.adv_body, "Transcripción (Whisper)", list(WHISPER_MODELS))
        self.mode_menu = self._option_row(self.adv_body, "Modo", list(MODES))
        self.layout_menu = self._option_row(self.adv_body, "Encuadre", list(LAYOUTS))
        ctk.CTkLabel(self.adv_body, text="Whisper «small» o mayor transcribe mejor, pero tarda más.",
                     text_color=COLORS["muted"], font=self._fonts["small"]).pack(anchor="w", padx=10, pady=(2, 10))

    def _file_row(self, parent: Any, label: str, var: ctk.StringVar, pick: Callable[[], None],
                  clear: bool = False) -> None:
        ctk.CTkLabel(parent, text=label, font=self._fonts["small"], text_color=COLORS["muted"]).pack(
            anchor="w", padx=16)
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 8))
        ctk.CTkEntry(row, textvariable=var).pack(side="left", fill="x", expand=True)
        if clear:
            ctk.CTkButton(row, text="✕", width=30, fg_color="transparent", border_width=1,
                          command=lambda: var.set("")).pack(side="right", padx=(6, 0))
        ctk.CTkButton(row, text="Elegir…", width=74, command=pick).pack(side="right", padx=(6, 0))

    def _option_row(self, parent: Any, label: str, values: list[str]) -> ctk.CTkOptionMenu:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=4)
        ctk.CTkLabel(row, text=label, font=self._fonts["small"]).pack(side="left")
        menu = ctk.CTkOptionMenu(row, values=values, width=210)
        menu.pack(side="right")
        return menu

    def _build_progress(self) -> None:
        right = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=12)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 16), pady=16)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(3, weight=1)

        top = ctk.CTkFrame(right, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=18, pady=(16, 4))
        self.status_label = ctk.CTkLabel(top, text="Listo para generar", font=self._fonts["h"], anchor="w")
        self.status_label.pack(side="left")
        self.elapsed_label = ctk.CTkLabel(top, text="", text_color=COLORS["muted"])
        self.elapsed_label.pack(side="right")

        steps = ctk.CTkFrame(right, fg_color="transparent")
        steps.grid(row=1, column=0, sticky="ew", padx=18, pady=(4, 6))
        self.step_labels = []
        for i, name in enumerate(STEPS):
            steps.grid_columnconfigure(i, weight=1)
            lbl = ctk.CTkLabel(steps, text=f"○  {name}", text_color=COLORS["muted"], anchor="w")
            lbl.grid(row=0, column=i, sticky="w")
            self.step_labels.append(lbl)

        self.progress = ctk.CTkProgressBar(right, height=10)
        self.progress.grid(row=2, column=0, sticky="new", padx=18, pady=(2, 10))
        self.progress.set(0)

        self.log = ctk.CTkTextbox(right, font=self._fonts["mono"], wrap="word", activate_scrollbars=True)
        self.log.grid(row=3, column=0, sticky="nsew", padx=18)
        for tag, color in (("warn", COLORS["warn"]), ("error", COLORS["error"]),
                           ("ok", COLORS["ok"]), ("dim", COLORS["muted"]), ("accent", COLORS["accent"])):
            self.log.tag_config(tag, foreground=color[1] if ctk.get_appearance_mode() == "Dark" else color[0])
        self.log.configure(state="disabled")

        bar = ctk.CTkFrame(right, fg_color="transparent")
        bar.grid(row=4, column=0, sticky="ew", padx=18, pady=16)
        self.run_btn = ctk.CTkButton(bar, text="Generar timeline", height=42, width=200,
                                     font=ctk.CTkFont(size=15, weight="bold"), command=self._start)
        self.run_btn.pack(side="left")
        self.cancel_btn = ctk.CTkButton(bar, text="Cancelar", height=42, width=110, state="disabled",
                                        fg_color="transparent", border_width=1, command=self._cancel)
        self.cancel_btn.pack(side="left", padx=10)
        self.open_btn = ctk.CTkButton(bar, text="Abrir carpeta", height=42, width=140, state="disabled",
                                      fg_color="transparent", border_width=1, command=self._open_output)
        self.open_btn.pack(side="right")
        self._log_line("Elige el audio, el tono y la IA, y pulsa «Generar timeline».", "dim")

    # ---------------------------------------------------------------- estado
    def _restore(self) -> None:
        s = self.settings
        self.tone_buttons.set(TONES.get(s.get("tone", "humor"), TONES["humor"])[0])
        self.provider_menu.set(PROVIDERS.get(s.get("provider", "cloud"), PROVIDERS["cloud"])[0])
        self.whisper_menu.set(s.get("whisper", "base") if s.get("whisper") in WHISPER_MODELS else "base")
        self.mode_menu.set(next((k for k, v in MODES.items() if v == s.get("mode")), next(iter(MODES))))
        self.layout_menu.set(next((k for k, v in LAYOUTS.items() if v == s.get("layout")), "Automático"))
        self._tone_changed()
        self._provider_changed(load=False)

    def _collect_settings(self) -> None:
        provider = self._provider()
        models = self.settings.setdefault("model", {})
        models[provider] = self.model_box.get().strip()
        self.settings.update({
            "tone": self._tone(), "provider": provider, "whisper": self.whisper_menu.get(),
            "mode": MODES[self.mode_menu.get()], "layout": LAYOUTS[self.layout_menu.get()],
        })
        if self.audio_var.get():
            self.settings["last_dir"] = str(Path(self.audio_var.get()).parent)
        save_settings(self.settings)

    def _tone(self) -> str:
        return TONE_BY_LABEL.get(self.tone_buttons.get(), "humor")

    def _provider(self) -> str:
        return PROVIDER_BY_LABEL.get(self.provider_menu.get(), "cloud")

    def provider_ready(self, provider: str) -> bool:
        key = PROVIDERS[provider][1]
        return key is None or env_has(key)

    def _tone_changed(self) -> None:
        self.tone_desc.configure(text=TONES[self._tone()][1])

    def _toggle_advanced(self) -> None:
        if self.adv_body.winfo_ismapped():
            self.adv_body.pack_forget()
            self.adv_toggle.configure(text="Opciones avanzadas  ▸")
        else:
            self.adv_body.pack(fill="x", padx=6, pady=(0, 6))
            self.adv_toggle.configure(text="Opciones avanzadas  ▾")

    # --------------------------------------------------------------- archivos
    def _take_files(self, paths: list[str]) -> None:
        for raw in paths:
            path = Path(raw.strip("{}\""))
            suffix = path.suffix.lower()
            if suffix in (".mp3", ".wav"):
                self.audio_var.set(str(path))
            elif suffix == ".txt":
                self.script_var.set(str(path))

    def _pick_audio(self) -> None:
        path = filedialog.askopenfilename(title="Audio de la locución", initialdir=self.settings.get("last_dir"),
                                          filetypes=[("Audio", "*.mp3 *.wav")])
        if path:
            self.audio_var.set(path)

    def _pick_script(self) -> None:
        start = str(Path(self.audio_var.get()).parent) if self.audio_var.get() else self.settings.get("last_dir")
        path = filedialog.askopenfilename(title="Guion original (opcional)", initialdir=start,
                                          filetypes=[("Guion", "*.txt")])
        if path:
            self.script_var.set(path)

    def _pick_output(self) -> None:
        path = filedialog.askdirectory(title="Carpeta de salida")
        if path:
            self._output_custom = True
            self.output_var.set(path)

    def _audio_changed(self) -> None:
        audio = self.audio_var.get().strip()
        if audio and not self._output_custom:
            self.output_var.set(str(default_output(Path(audio))))
        self._output_changed()

    def _output_changed(self) -> None:
        base = Path(self.output_var.get().strip() or ".")
        audio = self.audio_var.get().strip()
        name = safe_name(Path(audio).stem) if audio else ""
        out = project_dir(base, name, reuse=True) if name else base
        if name:
            exists = out.is_dir() and any(out.iterdir())
            self.project_label.configure(
                text=f"Se guardará en: {out}" if exists and self.reuse_var.get()
                else f"Se creará la carpeta: {project_dir(base, name)}")
        else:
            self.project_label.configure(text="Dentro se crea una carpeta con el nombre del audio.")
        has_transcript = (out / "transcript.json").is_file()
        has_scenes = (out / "scenes.json").is_file()
        if has_transcript or has_scenes:
            parts = [name for name, ok in (("transcripción", has_transcript), ("análisis", has_scenes)) if ok]
            self.reuse_check.configure(state="normal", text=f"Reutilizar lo ya generado ({' y '.join(parts)})")
        else:
            self.reuse_var.set(False)
            self.reuse_check.configure(state="disabled", text="Reutilizar lo ya generado en esa carpeta")

    # ----------------------------------------------------------------- modelos
    def _provider_changed(self, load: bool = True) -> None:
        provider = self._provider()
        saved = self.settings.get("model", {}).get(provider, "")
        cached = self.settings.get("models_cache", {}).get(provider, {}).get("models", [])
        self.model_box.configure(values=cached)
        self.model_box.set(saved or (cached[0] if cached else ""))
        self._update_ai_status()
        if load:
            self._refresh_models(force=False)

    def _update_ai_status(self, error: str = "") -> None:
        provider = self._provider()
        key = PROVIDERS[provider][1]
        if key and not env_has(key):
            self.ai_status.configure(text=f"Falta {key}: pulsa «Claves API».", text_color=COLORS["warn"])
        elif error:
            self.ai_status.configure(text=error[:110], text_color=COLORS["warn"])
        else:
            self.ai_status.configure(text="✓ Listo" + (" · clave configurada" if key else ""),
                                     text_color=COLORS["ok"])

    def _refresh_models(self, force: bool) -> None:
        provider = self._provider()
        if not self.provider_ready(provider):
            self._update_ai_status()
            return

        def filled(models: list[str], error: str) -> None:
            if self._provider() != provider:
                return
            current = self.model_box.get().strip()
            if models:
                self.model_box.configure(values=models)
                if not current:
                    self.model_box.set(models[0])
            self._update_ai_status(error)

        self.refresh_btn.configure(state="disabled")
        self.load_models(provider, filled, force=force)

    def load_models(self, provider: str, callback: Callable[[list[str], str], None], force: bool = False) -> None:
        """Lista de modelos (caché de 24 h); la consulta a la API va en un hilo."""
        cache = self.settings.setdefault("models_cache", {}).get(provider)
        if cache and not force and time.time() - cache.get("at", 0) < MODEL_CACHE_HOURS * 3600:
            callback(cache["models"], "")
            self.refresh_btn.configure(state="normal")
            return
        waiting = self._models_loading.setdefault(provider, [])
        waiting.append(callback)
        if len(waiting) > 1:
            return  # ya hay una consulta en marcha para este proveedor

        def work() -> None:
            models: list[str] = []
            error = ""
            try:
                from dotenv import load_dotenv

                load_dotenv(ENV_FILE, override=True)
                sys.path.insert(0, str(REPO))
                from src.analyzer import list_models

                models = list_models(provider)
            except Exception as exc:  # noqa: BLE001 - se muestra en la interfaz
                error = {"local": "Ollama no responde: ábrelo o instala el modelo."}.get(provider, "") or \
                    f"No se pudo consultar los modelos: {str(exc).splitlines()[0][:90]}"

            def done() -> None:
                if models:
                    self.settings["models_cache"][provider] = {"models": models, "at": time.time()}
                    save_settings(self.settings)
                fallback = models or self.settings["models_cache"].get(provider, {}).get("models", [])
                for cb in self._models_loading.pop(provider, []):
                    cb(fallback, error)
                self.refresh_btn.configure(state="normal")

            self._ui_calls.put(done)

        threading.Thread(target=work, daemon=True).start()

    def _keys_saved(self) -> None:
        self._update_ai_status()
        self._refresh_models(force=True)

    # --------------------------------------------------------------- ejecución
    def _start(self) -> None:
        audio = Path(self.audio_var.get().strip())
        if not audio.is_file() or audio.suffix.lower() not in (".mp3", ".wav"):
            messagebox.showwarning("Falta el audio", "Elige un audio .mp3 o .wav que exista.", parent=self)
            return
        script = self.script_var.get().strip()
        if script and not Path(script).is_file():
            messagebox.showwarning("Guion no encontrado", f"No existe:\n{script}", parent=self)
            return
        provider = self._provider()
        if not self.provider_ready(provider):
            if messagebox.askyesno("Falta la clave", f"Falta {PROVIDERS[provider][1]}. ¿La configuras ahora?",
                                   parent=self):
                KeysDialog(self, self._keys_saved)
            return
        self._collect_settings()
        output = Path(self.output_var.get().strip() or default_output(audio))  # la carpeta del proyecto la crea main.py
        args = ["--audio", str(audio), "--output", str(output), "--provider", provider,
                "--tone", self._tone(), "--mode", MODES[self.mode_menu.get()],
                "--whisper-model", self.whisper_menu.get()]
        if script:
            args += ["--script", script]
        model = self.model_box.get().strip()
        if model:
            args += ["--model", model]
        if LAYOUTS[self.layout_menu.get()]:
            args += ["--layout", LAYOUTS[self.layout_menu.get()]]
        if self.reuse_var.get():
            args.append("--reuse")

        self._clear_log()
        self._log_line(f"Audio: {audio.name}" + (f"  ·  Guion: {Path(script).name}" if script else ""), "dim")
        self._log_line(f"Tono: {TONES[self._tone()][0]}  ·  IA: {PROVIDERS[provider][0].split(' ·')[0]}"
                       + (f" ({model})" if model else ""), "dim")
        self.timeline, self._last_error, self._summary = None, "", ""
        self._set_steps(0)
        self._set_status("Preparando…")
        self.progress.configure(mode="indeterminate")
        self.progress.start()
        self.run_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.open_btn.configure(state="disabled")
        try:
            self.run = PipelineRun(args)
        except OSError as exc:
            self._finish_ui()
            messagebox.showerror("No se pudo iniciar", str(exc), parent=self)
            return
        self._tick()

    def _cancel(self) -> None:
        if self.run and self.run.running:
            self.run.cancel()
            self._set_status("Cancelando…")

    def _tick(self) -> None:
        if self.run and self.run.running:
            secs = int(time.monotonic() - self.run.started)
            self.elapsed_label.configure(text=f"{secs // 60}:{secs % 60:02d}")
            self.after(1000, self._tick)

    def _pump(self) -> None:
        """Bucle de la interfaz: llamadas de hilos y líneas del subproceso, por lotes."""
        while not self._ui_calls.empty():
            self._ui_calls.get_nowait()()
        if self.run is not None:
            batch: list[tuple[str, str]] = []
            exit_code: int | None = None
            for _ in range(400):
                try:
                    kind, value = self.run.lines.get_nowait()
                except queue.Empty:
                    break
                if kind == "exit":
                    exit_code = value
                    break
                styled = self._handle_line(value)
                if styled:
                    batch.append(styled)
            if batch:
                self._log_lines(batch)
            if exit_code is not None:
                self._finished(exit_code)
        self.after(40, self._pump)

    def _handle_line(self, line: str) -> tuple[str, str] | None:
        if "@@" in line:
            marker = line[line.index("@@") + 2:]
            kind, _, payload = marker.partition(" ")
            if kind == "QUOTA":
                try:
                    self._quota_info = json.loads(payload)
                except ValueError:
                    self._quota_info = {}
                self._set_status("En pausa: el modelo se agotó")
                self.after(10, lambda: QuotaDialog(self, self._quota_info))
                return (f"⏸  {self._quota_info.get('model', 'El modelo')} se agotó: elige otro para continuar", "warn")
            if kind == "QUOTA_ERROR":
                self.after(10, lambda: QuotaDialog(self, self._quota_info, error=payload))
                return (f"✕  {payload}", "error")
            if kind == "PROVIDER":
                return (f"▶  Continuando con {payload}", "accent")
            if kind == "DONE":
                self.timeline = Path(payload.strip())
            return None
        if line.startswith("Elige otro para continuar"):
            return None
        step = _STEP.search(line)
        if step and "fetcher" not in line:
            self._set_steps(int(step.group(1)))
        fetch = _FETCH.search(line)
        if fetch:
            done, total = int(fetch.group(1)), max(int(fetch.group(2)), 1)
            self.progress.set(0.5 + 0.45 * done / total)
            self._set_status(f"Paso 3 de 4 · Descargando GIFs ({done}/{total})")
        if "Timeline exportado" in line:
            match = re.search(r"\((\d+) clips", line)
            self._summary = f"{match.group(1)} clips" if match else ""
        m = _LOG_PREFIX.match(line)
        level = m.group(2) if m else ""
        text = f"{m.group(1)}  {line[m.end():]}" if m else line
        if level == "ERROR" or line.startswith("Traceback"):
            self._last_error = line[m.end():] if m else line
            return (text, "error")
        if level == "WARNING":
            return (text, "warn")
        if "Listo:" in line:
            return (text, "ok")
        return (text, "")

    def _set_steps(self, current: int) -> None:
        for i, label in enumerate(self.step_labels, start=1):
            if i < current:
                label.configure(text=f"✓  {STEPS[i - 1]}", text_color=COLORS["ok"])
            elif i == current:
                label.configure(text=f"●  {STEPS[i - 1]}", text_color=COLORS["accent"])
            else:
                label.configure(text=f"○  {STEPS[i - 1]}", text_color=COLORS["muted"])
        if 1 <= current <= 4:
            names = {1: "Transcribiendo el audio", 2: "Analizando el guion con la IA",
                     3: "Descargando GIFs", 4: "Exportando timeline.xml"}
            self._set_status(f"Paso {current} de 4 · {names[current]}")
            if current >= 3:
                self.progress.stop()
                self.progress.configure(mode="determinate")
                self.progress.set(0.5 if current == 3 else 0.95)

    def _set_status(self, text: str) -> None:
        self.status_label.configure(text=text)

    def _finished(self, code: int) -> None:
        run, self.run = self.run, None
        self._finish_ui()
        if run is not None and run.cancelled:
            self._set_status("Cancelado")
            self._log_line("Cancelado por ti.", "warn")
        elif code == 0:
            self._set_steps(5)
            self.progress.set(1)
            self._set_status("✓ Timeline listo" + (f" · {self._summary}" if self._summary else ""))
            self._log_line("Listo. En Premiere: Archivo › Importar (Ctrl+I) › timeline.xml y doble clic en la "
                           "secuencia.", "ok")
            self.open_btn.configure(state="normal")
            self.bell()
        elif code == 3:
            self._set_status("Detenido: el modelo se agotó")
            self._log_line("La transcripción quedó guardada. Elige otro modelo y vuelve a generar: se reutiliza.",
                           "warn")
            self._output_changed()
            self.reuse_var.set(True)
        else:
            self._set_status("Terminó con errores")
            if self._last_error:
                messagebox.showerror("auto-broll", self._last_error[:600], parent=self)
        self._output_changed()

    def _finish_ui(self) -> None:
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.progress.set(0)
        self.run_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")

    def answer_quota(self, provider: str | None, model: str) -> None:
        if not self.run:
            return
        if provider is None:
            self.run.send("")
            self._log_line("Cancelado: no se eligió otro modelo.", "warn")
            return
        self.run.send(json.dumps({"provider": provider, "model": model}))
        self._set_status("Paso 2 de 4 · Analizando el guion con la IA")

    def _open_output(self) -> None:
        folder = self.timeline.parent if self.timeline else Path(self.output_var.get())
        if folder.exists():
            if os.name == "nt" and self.timeline and self.timeline.exists():
                subprocess.Popen(["explorer", "/select,", str(self.timeline)])
            else:
                os.startfile(str(folder)) if os.name == "nt" else webbrowser.open(folder.as_uri())

    # ---------------------------------------------------------------- registro
    def _clear_log(self) -> None:
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _log_line(self, text: str, tag: str = "") -> None:
        self._log_lines([(text, tag)])

    def _log_lines(self, lines: list[tuple[str, str]]) -> None:
        self.log.configure(state="normal")
        for text, tag in lines:
            self.log.insert("end", text + "\n", tag or ())
        extra = int(self.log.index("end-1c").split(".")[0]) - MAX_LOG_LINES
        if extra > 0:
            self.log.delete("1.0", f"{extra + 1}.0")
        self.log.configure(state="disabled")
        self.log.see("end")

    # ------------------------------------------------------------------ cierre
    def _on_close(self) -> None:
        if self.run and self.run.running:
            if not messagebox.askyesno("Trabajo en marcha", "Hay un trabajo en marcha. ¿Cancelarlo y salir?",
                                       parent=self):
                return
            self.run.cancel()
        self._collect_settings()
        self.destroy()


def main(argv: list[str] | None = None) -> None:
    App(files=list(sys.argv[1:] if argv is None else argv)).mainloop()


if __name__ == "__main__":
    main()
