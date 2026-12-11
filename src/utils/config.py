"""config.yaml 로딩과 경로 해석, 로깅 설정."""
from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


def _deep_update(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """YAML 설정을 읽고 상대 경로를 설정 파일 기준 절대 경로로 바꾼다.

    `extends` 키가 있으면 해당 파일을 먼저 읽고 현재 파일 값으로 덮어쓴다.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:  # pragma: no cover
        pass

    cfg_path = Path(path) if path else DEFAULT_CONFIG
    cfg_path = cfg_path.resolve()
    with open(cfg_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    base_dir = cfg_path.parent
    if "extends" in raw:
        parent = load_config(base_dir / raw.pop("extends"))
        _deep_update(parent, _resolve_paths(raw, base_dir))
        cfg = parent
    else:
        cfg = _resolve_paths(raw, base_dir)

    if overrides:
        _deep_update(cfg, copy.deepcopy(overrides))
    return cfg


def _resolve_paths(cfg: dict, base_dir: Path) -> dict:
    cfg = copy.deepcopy(cfg)
    for section, key in (
        ("documents", "path"), ("vectordb", "persist_directory"), ("logging", "file"), ("conversations", "path")
    ):
        value = cfg.get(section, {}).get(key)
        if value and not Path(value).is_absolute():
            cfg[section][key] = str((base_dir / value).resolve())
    return cfg


def setup_logging(cfg: dict) -> None:
    log_cfg = cfg.get("logging", {})
    level = getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_cfg.get("file"):
        Path(log_cfg["file"]).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_cfg["file"], encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        handlers=handlers,
        force=True,
    )
    # 외부 라이브러리의 상세 로그는 줄인다
    for noisy in ("httpx", "chromadb", "sentence_transformers", "urllib3", "pypdf"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def resolve_device(device: str | None) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"
