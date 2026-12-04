"""Settings from project2/.env and the shared paths; also makes project 1 importable (src/)."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

P2 = Path(__file__).resolve().parents[1]          # project2/
ROOT = P2.parent                                  # repository root (project 1)
SRC = ROOT / "src"
RUNTIME = P2 / "runtime"
RESULTS = P2 / "results"
MODELS = P2 / "models"
DATA = P2 / "data"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

load_dotenv(P2 / ".env")


def env(key, default=None):
    return os.environ.get(key, default)


OLLAMA_HOST = env("OLLAMA_HOST", "http://127.0.0.1:11434")
LLM_MODEL = env("LLM_MODEL", "qwen2.5vl:3b")
VISUAL_VARIANT = env("VISUAL_VARIANT", "raw")
KEEP_INCIDENT_MEDIA = env("KEEP_INCIDENT_MEDIA", "0") == "1"
SERVER_PORT = int(env("SERVER_PORT", "8443"))
EMERGENCY_DEMO_LABEL = env("EMERGENCY_DEMO_LABEL", "Telecare emergency line (DEMO)")
RESIDENT_ID = env("RESIDENT_ID", "margaret")


def emergency_numbers() -> list[str]:
    """Allow-listed demo numbers (never committed). Checking them is B24's job."""
    raw = env("EMERGENCY_DEMO_NUMBERS", "")
    return [n.strip() for n in raw.split(",") if n.strip()]
