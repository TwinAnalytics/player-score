import sys
from pathlib import Path

# make `src` and the top-level pipeline scripts importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
