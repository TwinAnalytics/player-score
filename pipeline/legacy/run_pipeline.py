# legacy/ liegt eine Ebene unter pipeline/: src-Paket importierbar machen
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from pathlib import Path
from src.pipeline import run_full_pipeline

if __name__ == "__main__":
    season = "2024-2025"

    root = Path(__file__).resolve().parents[2]
    raw_dir = root / "Data" / "Raw"
    processed_dir = root / "Data" / "Processed"

    out = run_full_pipeline(season, raw_dir, processed_dir)
    print(f"Fertiger Score-Export: {out}")