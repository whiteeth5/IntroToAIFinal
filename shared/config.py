"""Loads config.toml (project root): the one place for every tunable value.

    from shared.config import get, config_defaults

    get("rl.episodes")            # -> 3000
    get("mdp.sensitivity")        # -> dict of lists

    @dataclass(frozen=True)
    @config_defaults("mdp")       # field defaults now come from [mdp]
    class WarehouseParams: ...

Set WAREHOUSE_CONFIG=path/to/other.toml to override some values for a run; it
is merged on top of config.toml, and any key that config.toml doesn't have is
an error (catches typos).
"""
from __future__ import annotations

import inspect
import os
try:
    import tomllib                     # Python 3.11+
except ModuleNotFoundError:            # older Python: pip install tomli
    import tomli as tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "config.toml"
ENV_VAR = "WAREHOUSE_CONFIG"


def _read(path: Path) -> Dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _merge(base: Dict[str, Any], over: Dict[str, Any], where: str = "") -> Dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        key = f"{where}{k}"
        if k not in base:
            raise KeyError(f"{ENV_VAR}: unknown config key '{key}' (not in config.toml)")
        if isinstance(base[k], dict) and isinstance(v, dict):
            out[k] = _merge(base[k], v, key + ".")
        else:
            out[k] = v
    return out


@lru_cache(maxsize=None)
def load() -> Dict[str, Any]:
    cfg = _read(DEFAULT_PATH)
    extra = os.environ.get(ENV_VAR)
    if extra:
        cfg = _merge(cfg, _read(Path(extra)))
    return cfg


def get(dotted: str) -> Any:
    """Value at a dotted path, e.g. get("bayes.cpts.p_rough")."""
    node: Any = load()
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"config.toml has no key '{dotted}'")
        node = node[part]
    return _freeze(node)


def _freeze(v: Any) -> Any:
    """TOML arrays -> tuples, so they can be dataclass defaults / dict keys."""
    if isinstance(v, list):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, dict):
        return {k: _freeze(x) for k, x in v.items()}
    return v


def config_defaults(section: str):
    """Class decorator, placed *under* @dataclass: replaces the field defaults
    with the scalar keys of a config section (sub-tables are skipped). A key
    that isn't a field of the class is an error."""
    def wrap(cls):
        fields = inspect.get_annotations(cls)
        for k, v in get(section).items():
            if isinstance(v, dict):
                continue
            if k not in fields:
                raise KeyError(f"config.toml [{section}] key '{k}' is not a field of {cls.__name__}")
            setattr(cls, k, v)
        return cls
    return wrap
