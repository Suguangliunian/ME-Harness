"""Zero-dependency TOML/JSON configuration loader with deep merge."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

DS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = DS_ROOT / "config" / "sandbox.default.toml"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_mapping(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if path.suffix.lower() == ".json":
        data = json.loads(raw.decode("utf-8"))
    else:
        data = tomllib.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def _resolve_rel(base_dir: Path, raw: str) -> str:
    if not raw:
        return ""
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    return str((base_dir / p).resolve())


def load_config(config_path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = _read_mapping(DEFAULT_CONFIG_PATH)
    base_dir = DS_ROOT
    if config_path:
        cp = Path(config_path).resolve()
        cfg = deep_merge(cfg, _read_mapping(cp))
        base_dir = cp.parent.parent if cp.parent.name == "config" else cp.parent
    if overrides:
        cfg = deep_merge(cfg, overrides)

    paths = cfg.setdefault("paths", {})
    for key in ("harness", "vaults", "credentials_dir"):
        if paths.get(key):
            paths[key] = _resolve_rel(base_dir, str(paths[key]))
    paths["ds_root"] = str(DS_ROOT)
    return cfg
