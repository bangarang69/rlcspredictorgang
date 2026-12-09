"""Shared helpers: project paths, config loading, logging, database connection."""
from __future__ import annotations

import logging
import re
import sqlite3
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative: str) -> Path:
    """Turn a config path like 'data/raw' into an absolute path (works on Windows and Mac)."""
    return PROJECT_ROOT / Path(relative)


def get_logger(name: str) -> logging.Logger:
    """Logger that writes to the console and to outputs/logs/pipeline.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    log_dir = project_path("outputs/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def connect_db() -> sqlite3.Connection:
    config = load_config()
    db_path = project_path(config["paths"]["db"])
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


SEASON_SEGMENT = re.compile(r"\d{4}(-\d{2})?")    # "2024", "2021-22"


def title_season(title: str) -> tuple[str | None, str | None]:
    """Season and split from a Liquipedia page title, wherever the season sits in the path:
    'Rocket League Championship Series/2026/Major 1' -> ('2026', 'Major 1')
    'Rocket League Championship Series/Club Championship/2027/Kick-Off' -> ('2027', 'Kick-Off')"""
    parts = title.split("/")[1:]
    for i, part in enumerate(parts):
        if SEASON_SEGMENT.fullmatch(part):
            return part, parts[i + 1] if i + 1 < len(parts) else None
    return None, None
