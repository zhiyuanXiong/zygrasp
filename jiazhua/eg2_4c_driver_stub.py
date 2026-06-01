"""Dry-run first EG2-4C gripper control skeleton.

Fill in the official register map from the exact EG2-4C manual before
using this against hardware. By default this script only prints commands.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass
class GripperLimits:
    width_min_m: float = 0.0
    width_max_m: float = 0.08
    position_closed: int = 0
    position_open: int = 1000


class EG2CGripper:
    def __init__(self, port: str, baudrate: int = 115200, slave_id: int = 1, dry_run: bool = True):
        self.port = port
        self.baudrate = baudrate
        self.slave_id = slave_id
        self.dry_run = dry_run

    def connect(self) -> None:
        if self.dry_run:
            print(f"[dry-run] connect port={self.port} baudrate={self.baudrate} slave_id={self.slave_id}")
            return
        raise NotImplementedError("Add the official EG2-4C serial/Modbus implementation here.")

    def set_position(self, position: int, force: int | None = None, speed: int | None = None) -> None:
        if self.dry_run:
            print(f"[dry-run] set_position position={position} force={force} speed={speed}")
            return
        raise NotImplementedError("Write official target-position/force/speed registers here.")

    def open(self) -> None:
        self.set_position(1000)

    def close(self) -> None:
        self.set_position(0)


def width_to_position(width_m: float, limits: GripperLimits) -> int:
    width_m = max(limits.width_min_m, min(limits.width_max_m, width_m))
    span_m = limits.width_max_m - limits.width_min_m
    if span_m <= 0:
        raise ValueError("Invalid gripper width limits.")
    alpha = (width_m - limits.width_min_m) / span_m
    position = limits.position_closed + alpha * (limits.position_open - limits.position_closed)
    lo = min(limits.position_closed, limits.position_open)
    hi = max(limits.position_closed, limits.position_open)
    return max(lo, min(hi, round(position)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--slave-id", type=int, default=1)
    parser.add_argument("--width-m", type=float, default=0.04)
    parser.add_argument("--execute", action="store_true", help="Disable dry-run. Requires implemented registers.")
    args = parser.parse_args()

    gripper = EG2CGripper(
        port=args.port,
        baudrate=args.baudrate,
        slave_id=args.slave_id,
        dry_run=not args.execute,
    )
    gripper.connect()
    position = width_to_position(args.width_m, GripperLimits())
    gripper.set_position(position)


if __name__ == "__main__":
    main()
