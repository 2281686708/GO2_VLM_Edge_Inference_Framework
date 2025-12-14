"""Simplified Go2 command client with simulator fallback."""
from __future__ import annotations

from robot.simulator import RobotSimulator


class Go2Client:
    def __init__(self, simulator: RobotSimulator | None = None) -> None:
        self.simulator = simulator or RobotSimulator()

    def send_cmd(self, command: str) -> None:
        self.simulator.apply(command)
