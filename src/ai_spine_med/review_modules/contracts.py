"""Versioned records exchanged by sources and the episode composer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CONTRACT_VERSION = "1.0"
LEVELS = ("L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1")
SIDES = ("left", "right", "bilateral", "midline")


@dataclass(frozen=True)
class Capability:
    id: str
    title: str
    version: str
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class Feature:
    source: str
    kind: str
    code: str
    status: str
    value: Any
    source_ref: str
    observed_at: str | None = None
    level: str | None = None
    side: str | None = None
    units: dict[str, str] | None = None
    quality: str | None = None
    source_revision: str | None = None
