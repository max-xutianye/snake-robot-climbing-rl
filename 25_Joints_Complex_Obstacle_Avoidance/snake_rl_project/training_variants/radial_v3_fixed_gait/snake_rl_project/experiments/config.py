"""Write experiment metadata and measurements as JSON."""
import json
from pathlib import Path


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(obj):
        if hasattr(obj, "tolist"):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Cannot encode {type(obj).__name__}")
    path.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False) + "\n")
