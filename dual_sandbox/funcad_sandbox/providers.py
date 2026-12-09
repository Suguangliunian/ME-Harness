"""Strict role-separated provider credential resolution (Gen vs Eval).

Gen containers may ONLY receive credentials from config/credentials/gen/.
Eval Reviewer containers may ONLY receive credentials from config/credentials/eval/.
Eval Compute containers NEVER receive any provider credentials.
"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

SUPPORTED_PROVIDERS = frozenset({
    "deterministic",
    "codex",
    "claude_code",
    "kimi",
    "cursor",
    "openai_compatible",
})

ALLOWED_ENV_KEYS = frozenset({
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "MOONSHOT_API_KEY",
    "KIMI_API_KEY",
    "CURSOR_API_KEY",
    "FUNCAD_MODEL",
    "FUNCAD_REASONING",
})


def load_role_provider_env(
    *,
    credentials_dir: Path | str,
    role: str,
    provider: str,
    model: str | None = None,
    credential_file: str | None = None,
) -> dict[str, str]:
    """Load strictly role-scoped provider credentials as an env dict.

    Raises ValueError if role is invalid, provider is unsupported, or path escapes role dir.
    """
    if role not in ("gen", "eval"):
        raise ValueError(f"Unsupported credential role: {role!r} (must be 'gen' or 'eval')")
    prov = str(provider or "deterministic").strip().lower()
    if prov not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Unsupported provider: {prov!r}")
    if prov == "deterministic":
        env: dict[str, str] = {"FUNCAD_PROVIDER": "deterministic"}
        if model:
            env["FUNCAD_MODEL"] = str(model)
        return env

    role_root = (Path(credentials_dir).resolve() / role).resolve()
    env = {"FUNCAD_PROVIDER": prov}
    if model:
        env["FUNCAD_MODEL"] = str(model)

    candidates: list[Path] = []
    if credential_file:
        cf = (role_root / credential_file).resolve()
        if not cf.is_relative_to(role_root):
            raise ValueError(f"Credential file escapes role directory {role}: {credential_file!r}")
        candidates.append(cf)
    else:
        for ext in (".toml", ".json", ".env"):
            candidates.append(role_root / f"{prov}{ext}")
            candidates.append(role_root / f"provider{ext}")

    loaded: dict[str, Any] | None = None
    for cand in candidates:
        if cand.is_symlink():
            raise ValueError(f"Symlink credential file rejected: {cand}")
        if not cand.is_file():
            continue
        if not cand.resolve().is_relative_to(role_root):
            raise ValueError(f"Credential file escapes role directory {role}: {cand}")
        raw = cand.read_text(encoding="utf-8")
        if cand.suffix == ".toml":
            loaded = tomllib.loads(raw)
        elif cand.suffix == ".json":
            loaded = json.loads(raw)
        else:
            parsed: dict[str, str] = {}
            for line in raw.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                parsed[k.strip()] = v.strip().strip('"').strip("'")
            loaded = parsed
        break

    if isinstance(loaded, dict):
        # Support either flat KEY=VAL or [env] section or [provider] section
        src_map = loaded.get("env") if isinstance(loaded.get("env"), dict) else loaded
        for k, v in src_map.items():
            if k in ALLOWED_ENV_KEYS and v not in (None, ""):
                env[str(k)] = str(v)
        if not model and isinstance(loaded.get("model"), str) and loaded["model"]:
            env["FUNCAD_MODEL"] = loaded["model"]

    return env
