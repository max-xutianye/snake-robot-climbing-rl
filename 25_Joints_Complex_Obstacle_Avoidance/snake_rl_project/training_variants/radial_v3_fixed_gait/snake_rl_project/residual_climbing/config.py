"""Load the default YAML config and merge an override file on top."""
from pathlib import Path
from copy import deepcopy
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None, *, base=None):
    config = (deepcopy(base) if base is not None else
              yaml.safe_load((ROOT / "configs/a072.yaml").read_text()))
    if path:
        def merge(base, update):
            for key, value in update.items():
                if isinstance(value, dict) and isinstance(base.get(key), dict):
                    merge(base[key], value)
                else:
                    base[key] = value
        merge(config, yaml.safe_load(Path(path).read_text()) or {})
    return config
