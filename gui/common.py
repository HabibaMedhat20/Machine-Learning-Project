"""
Common helper utilities for ML Studio GUI.
Provides robust artifact path resolution across project root, gui/, and Part folders.
"""
import pathlib
from typing import Optional, List, Tuple


def get_project_root() -> pathlib.Path:
    """Returns the project root directory."""
    # This file is in <root>/gui/common.py
    return pathlib.Path(__file__).resolve().parent.parent


def get_models_dir() -> pathlib.Path:
    """
    Locates the unified models directory, checking multiple plausible locations:
    1. <root>/models
    2. <script_dir>/models (if gui/models exists)
    3. current working directory / models
    """
    root = get_project_root()
    candidates = [
        root / "models",
        pathlib.Path(__file__).resolve().parent / "models",
        pathlib.Path.cwd() / "models",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return root / "models"


def resolve_model_path(filename: str, part_subfolder: Optional[str] = None) -> pathlib.Path:
    """
    Resolves the path to a specific model artifact, checking:
    1. Central models directory (<root>/models/<filename>)
    2. Part specific subfolder (<root>/Part X/models/<filename> or <root>/Part X/<filename>)
    3. Current working directory
    """
    root = get_project_root()
    central_dir = get_models_dir()
    
    # 1. Central directory
    central_file = central_dir / filename
    if central_file.is_file():
        return central_file

    # 2. Part subfolder if specified
    if part_subfolder:
        part_candidates = [
            root / part_subfolder / "models" / filename,
            root / part_subfolder / filename,
            pathlib.Path.cwd() / part_subfolder / "models" / filename,
            pathlib.Path.cwd() / part_subfolder / filename,
        ]
        for p in part_candidates:
            if p.is_file():
                return p

    # Default to central path even if missing (for clear error messaging)
    return central_file
