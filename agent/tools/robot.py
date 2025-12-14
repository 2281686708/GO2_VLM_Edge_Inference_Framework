"""Tool to send robot commands via the go2 client."""
from __future__ import annotations

from robot.go2_client import Go2Client


class RobotTool:
    name = "robot"

    def __init__(self, client: Go2Client) -> None:
        self.client = client

    def __call__(self, command: str) -> str:
        self.client.send_cmd(command)
        return f"executed:{command}"
