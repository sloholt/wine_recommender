"""Project paths, in one place (nothing else should count parent folders)."""

import os
from pathlib import Path

# backend/src/wine_recommender/config.py -> the repository root.
# Set WINE_RECOMMENDER_ROOT when the package runs from elsewhere (e.g. a container).
PROJECT_ROOT = Path(
    os.environ.get("WINE_RECOMMENDER_ROOT") or Path(__file__).resolve().parents[3]
).resolve()

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = Path(os.environ.get("ARTIFACT_DIR") or PROJECT_ROOT / "artifacts")
