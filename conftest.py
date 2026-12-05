"""Make `helpers/` and `eval/` importable for the tests (the scripts are plain modules, not packages)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for sub in ("helpers", "eval"):
    sys.path.insert(0, str(ROOT / sub))
