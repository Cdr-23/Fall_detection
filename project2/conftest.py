"""Make `fallagent` importable when running `pytest project2/tests` from the repository root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
