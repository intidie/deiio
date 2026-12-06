"""Contratos de datos compartidos entre las etapas del pipeline auto-broll."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

VisualType = Literal["meme", "image", "stock_video"]
Animation = Literal["zoom_in", "zoom_out", "pan_left", "static"]

VISUAL_TYPES: tuple[str, ...] = ("meme", "image", "stock_video")
ANIMATIONS: tuple[str, ...] = ("zoom_in", "zoom_out", "pan_left", "static")

# Parámetros de la secuencia de Premiere (vertical 9:16).
SEQ_WIDTH = 1080
SEQ_HEIGHT = 1920
SEQ_FPS = 30


@dataclass(slots=True)
class Segment:
    """Segmento transcrito del audio con tiempos exactos."""

    id: int
    start_sec: float
    end_sec: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Segment":
        return cls(
            id=int(data["id"]),
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            text=str(data["text"]),
        )


@dataclass(slots=True)
class Scene:
    """Escena de B-roll generada por el LLM."""

    id: int
    text_segment: str
    start_sec: float
    end_sec: float
    visual_type: VisualType
    search_query: str
    animation: Animation
    #: Archivo de la biblioteca local elegido por el LLM (vacío = buscar en las fuentes).
    asset_hint: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Scene":
        visual = str(data.get("visual_type", "image"))
        anim = str(data.get("animation", "static"))
        return cls(
            id=int(data["id"]),
            text_segment=str(data.get("text_segment", "")),
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            visual_type=visual if visual in VISUAL_TYPES else "image",  # type: ignore[arg-type]
            search_query=str(data.get("search_query", "")).strip(),
            animation=anim if anim in ANIMATIONS else "static",  # type: ignore[arg-type]
            asset_hint=str(data.get("asset_hint") or data.get("library_file") or "").strip(),
        )


@dataclass(slots=True)
class Asset:
    """Recurso descargado y asociado a una escena."""

    scene: Scene
    path: Path
    media_kind: Literal["image", "video"]
    width: int | None = None
    height: int | None = None
    source_url: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene.id,
            "path": str(self.path),
            "media_kind": self.media_kind,
            "width": self.width,
            "height": self.height,
            "source_url": self.source_url,
        }
