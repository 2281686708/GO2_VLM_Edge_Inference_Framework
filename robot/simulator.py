"""Toy simulator logging commands and state."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class RobotSimulator:
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    log: List[str] = field(default_factory=list)

    def apply(self, command: str) -> None:
        self.log.append(command)
        if command == "forward":
            self.y += 1.0
        elif command == "back":
            self.y -= 1.0
        elif command == "left":
            self.x -= 1.0
        elif command == "right":
            self.x += 1.0
        elif command == "stop":
            pass
        else:
            self.log.append(f"unknown:{command}")
