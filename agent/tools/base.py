"""Base definitions for realtime agent tools."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class Tool(Protocol):
    name: str

    def __call__(self, *args, **kwargs):
        ...


@dataclass
class ToolResult:
    name: str
    output: str
