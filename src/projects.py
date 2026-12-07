"""Carpetas de proyecto: cada vídeo en su propia carpeta, sin tocar nunca las anteriores.

Así se puede seguir con Premiere abierto en un vídeo anterior (que mantiene sus clips
en uso) y empezar otro sin choques ni sobrescrituras.
"""

from __future__ import annotations

import re
from pathlib import Path

_INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_name(name: str) -> str:
    """Nombre válido de carpeta en Windows."""
    return _INVALID.sub("", name).strip(" .")[:80] or "proyecto"


def is_used(folder: Path) -> bool:
    """¿Existe la carpeta y tiene algo dentro?"""
    return folder.is_dir() and any(folder.iterdir())


def unique_dir(base: Path, name: str) -> Path:
    """``base/name``, o ``base/name_2``, ``name_3``... si ya hay algo dentro."""
    path, i = base / name, 2
    while is_used(path):
        path, i = base / f"{name}_{i}", i + 1
    return path


def unique_file(folder: Path, stem: str, suffix: str) -> Path:
    """``folder/stem.suffix``, o con ``_2``, ``_3``... si ya existe."""
    path, i = folder / f"{stem}{suffix}", 2
    while path.exists():
        path, i = folder / f"{stem}_{i}{suffix}", i + 1
    return path


def project_dir(base: Path, name: str, reuse: bool = False) -> Path:
    """Carpeta del proyecto ``name`` dentro de ``base``.

    - Sin ``reuse``: una carpeta nueva (si ya existe una con ese nombre, ``nombre_2``...).
    - Con ``reuse``: la existente, para recuperar su transcripción y su análisis. Si ``base``
      es una carpeta de salida antigua (con ``transcript.json`` dentro), se usa tal cual.
    """
    name = safe_name(name)
    existing = base / name
    if reuse:
        if existing.is_dir():
            return existing
        if (base / "transcript.json").is_file() or (base / "scenes.json").is_file():
            return base
    return unique_dir(base, name)
