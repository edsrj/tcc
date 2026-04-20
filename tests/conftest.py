"""Torna `app/` importável via `from tasks import ...`, `from documents import ...`, etc."""
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "app"))
