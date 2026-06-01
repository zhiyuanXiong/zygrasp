"""因时夹爪串口驱动，安全重写版。

中文导览：
    这个文件负责 EG2-4C/因时夹爪控制，是闭环抓取里的“夹爪驱动层”。

    上层调用位置：
        run_closed_loop_grasp.py 的 execute_attempt() 会在 full 阶段调用：
            gripper.open(...)
            gripper.move_to(...)
            gripper.close(...)
        success_detection.py 的 gripper_state verifier 会调用 read_state()
        判断是否夹住物体。

    最常调的参数：
        --gripper-port:
            串口设备，Ubuntu 通常是 /dev/ttyUSB0，Windows 可能是 COM3。
        --gripper-baudrate:
            波特率，默认 115200。
        --gripper-id:
            夹爪 ID，默认 1。
        --gripper-speed:
            开合速度 1-1000，默认从 config/gripper.yaml 读取。
        --gripper-power:
            闭合力 50-1000，第一次真实测试建议低力。
        --gripper-close-mode:
            target 按 AnyGrasp width 映射到 0-1000。
            min    调 movemin，旧项目风格。
            hold   调 moveminhold，持续保持夹持力。

    来源说明：
        这个文件参考了 E:\\Grasp\\InspireGripper\\InspireGripper.py 的协议写法：
        - 包头: EB 90
        - 第 3 字节: gripper_id
        - 第 4 字节: 数据长度
        - 第 5 字节: 操作码
        - 最后 1 字节: 从 gripper_id 到最后一个数据字节的低 8 位求和校验

    安全策略：
        默认 dry-run，只打印十六进制命令，不打开串口、不发送硬件命令。
        真正要动夹爪时必须加 --execute。

    常用操作码：
        0x54 movetgt      移动到目标位置，参数 0-1000
        0x11 movemax      张开，参数 speed 1-1000
        0x10 movemin      闭合抓取，参数 speed 1-1000, power 50-1000
        0x18 moveminhold  持续闭合抓取，参数 speed 1-1000, power 50-1000
        0x41 getstate     读取状态
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field


GRIPPER_STATE_NAMES = {
    1: "max_open_in_place",
    2: "min_closed_in_place",
    3: "stopped_in_place",
    4: "closing",
    5: "opening",
    6: "force_control_stop",
}

GRIPPER_FAULT_BITS = {
    0x01: "running_stop_fault",
    0x02: "overheat_fault",
    0x04: "over_current_fault",
    0x08: "running_fault",
    0x10: "communication_fault",
}


@dataclass(frozen=True)
class InspireGripperState:
    """getstate 返回值解析结果。

    opening_raw 可粗略理解为当前开口位置；power_raw 是力/电流相关反馈。
    gripper_state verifier 默认用 motion_status=6 且 opening_raw 足够大判断夹住。
    """

    raw: bytes
    gripper_id: int
    data_length: int
    opcode: int
    motion_status: int
    motion_status_name: str
    fault_code: int
    fault_names: tuple[str, ...] = field(default_factory=tuple)
    temperature_c: int = 0
    opening_raw: int = 0
    power_raw: int = 0
    checksum: int = 0
    expected_checksum: int = 0
    checksum_ok: bool = False

    @property
    def has_fault(self) -> bool:
        return self.fault_code != 0

    @property
    def is_motion_finished(self) -> bool:
        return self.motion_status in {1, 2, 3, 6}

    def to_dict(self) -> dict:
        return {
            "raw_hex": self.raw.hex(" "),
            "gripper_id": self.gripper_id,
            "data_length": self.data_length,
            "opcode": self.opcode,
            "motion_status": self.motion_status,
            "motion_status_name": self.motion_status_name,
            "is_motion_finished": self.is_motion_finished,
            "fault_code": self.fault_code,
            "fault_names": list(self.fault_names),
            "has_fault": self.has_fault,
            "temperature_c": self.temperature_c,
            "opening_raw": self.opening_raw,
            "power_raw": self.power_raw,
            "checksum": self.checksum,
            "expected_checksum": self.expected_checksum,
            "checksum_ok": self.checksum_ok,
        }


def parse_state_response(raw: bytes | bytearray | list[int], expected_gripper_id: int | None = None) -> InspireGripperState:
    """Parse the 13-byte EG2-4C getstate response frame.

    真实硬件调试时，如果这里报长度、包头或校验错误，优先检查串口号、波特率、
    夹爪 ID 和接线。
    """
    data = bytes(raw)
    if len(data) != 13:
        raise ValueError(f"expected 13 bytes for getstate response, got {len(data)}")
    if data[0] != 0xEB or data[1] != 0x90:
        raise ValueError(f"invalid getstate response header: {data[:2].hex(' ')}")

    gripper_id = data[2]
    if expected_gripper_id is not None and gripper_id != expected_gripper_id:
        raise ValueError(f"unexpected gripper id {gripper_id}; expected {expected_gripper_id}")

    data_length = data[3]
    if data_length + 5 != len(data):
        raise ValueError(f"length byte {data_length} does not match frame length {len(data)}")

    opcode = data[4]
    if opcode != 0x41:
        raise ValueError(f"unexpected opcode 0x{opcode:02x}; expected 0x41")

    motion_status = data[5]
    fault_code = data[6]
    expected_checksum = sum(data[2:-1]) & 0xFF
    checksum = data[-1]
    return InspireGripperState(
        raw=data,
        gripper_id=gripper_id,
        data_length=data_length,
        opcode=opcode,
        motion_status=motion_status,
        motion_status_name=GRIPPER_STATE_NAMES.get(motion_status, f"unknown_{motion_status}"),
        fault_code=fault_code,
        fault_names=tuple(name for bit, name in GRIPPER_FAULT_BITS.items() if fault_code & bit),
        temperature_c=data[7],
        opening_raw=data[8] | (data[9] << 8),
        power_raw=data[10] | (data[11] << 8),
        checksum=checksum,
        expected_checksum=expected_checksum,
        checksum_ok=checksum == expected_checksum,
    )


def _u16_le(value: int) -> list[int]:
    """把 16 位整数拆成低字节、高字节。夹爪协议用小端。"""
    if value == -1:
        return [0xFF, 0xFF]
    return [value & 0xFF, (value >> 8) & 0xFF]


def _clamp(name: str, value: int, lo: int, hi: int) -> int:
    if value < lo or value > hi:
        raise ValueError(f"{name}={value} is out of range [{lo}, {hi}]")
    return value


@dataclass
class InspireCommand:
    """只负责按协议组包，不负责打开串口。"""

    gripper_id: int = 1

    def packet(self, opcode: int, payload: list[int]) -> bytes:
        """组包。

        数据长度 datanum = 1 个操作码 + payload 长度。
        校验和参考旧项目实现：sum(packet[2 : datanum + 4]) & 0xff。
        """
        datanum = 1 + len(payload)
        data = [0xEB, 0x90, self.gripper_id, datanum, opcode, *payload]
        checksum = sum(data[2:]) & 0xFF
        data.append(checksum)
        return bytes(data)

    def movetgt(self, target: int) -> bytes:
        """移动到目标开口位置。0 通常是闭合，1000 通常是最大张开。"""
        target = _clamp("target", target, 0, 1000)
        return self.packet(0x54, _u16_le(target))

    def movemax(self, speed: int = 1000) -> bytes:
        """张开夹爪。speed 范围 1-1000。"""
        speed = _clamp("speed", speed, 1, 1000)
        return self.packet(0x11, _u16_le(speed))

    def movemin(self, speed: int = 500, power: int = 600) -> bytes:
        """闭合抓取。power 越大夹持力越大，先低力测试。"""
        speed = _clamp("speed", speed, 1, 1000)
        power = _clamp("power", power, 50, 1000)
        return self.packet(0x10, [*_u16_le(speed), *_u16_le(power)])

    def moveminhold(self, speed: int = 500, power: int = 600) -> bytes:
        """持续闭合抓取。用于需要保持夹持的场景。"""
        speed = _clamp("speed", speed, 1, 1000)
        power = _clamp("power", power, 50, 1000)
        return self.packet(0x18, [*_u16_le(speed), *_u16_le(power)])

    def getstate(self) -> bytes:
        """读取状态。返回解析要根据官方手册状态位定义继续补。"""
        return self.packet(0x41, [])


class InspireSerialGripper:
    """串口发送层。

    真实执行依赖 pyserial：
        conda run -p D:/anygrasp/.conda/envs/anygrasp python -m pip install pyserial

    dry_run=True 时只打印 TX 十六进制，不打开串口。
    """

    def __init__(self, port: str, baudrate: int = 115200, gripper_id: int = 1, dry_run: bool = True):
        self.port = port
        self.baudrate = baudrate
        self.dry_run = dry_run
        self.gripper_id = gripper_id
        self.command = InspireCommand(gripper_id=gripper_id)

    def send(self, packet: bytes, read_size: int = 0) -> bytes:
        print(f"TX: {packet.hex(' ')}")
        if self.dry_run:
            print("[dry-run] serial port is not opened; no hardware command was sent. Add --execute to send.")
            return b""

        import serial

        with serial.Serial(self.port, self.baudrate, timeout=0.1) as ser:
            ser.write(packet)
            if read_size > 0:
                rx = ser.read(read_size)
                print(f"RX: {rx.hex(' ')}")
                return rx
        return b""

    def open(self, speed: int = 1000) -> None:
        """张开夹爪。"""
        self.send(self.command.movemax(speed))

    def close(self, speed: int = 500, power: int = 600, hold: bool = False) -> None:
        """闭合夹爪。

        hold=False 使用 movemin；hold=True 使用 moveminhold。
        """
        packet = self.command.moveminhold(speed, power) if hold else self.command.movemin(speed, power)
        self.send(packet)

    def move_to(self, target: int) -> None:
        """移动到 0-1000 的目标开口。

        run_closed_loop_grasp.py 会把 AnyGrasp 的 width(m) 映射成这个 target。
        """
        self.send(self.command.movetgt(target))

    def get_state(self) -> bytes:
        return self.send(self.command.getstate(), read_size=13)

    def read_state(self) -> InspireGripperState:
        """读取并解析夹爪状态。成功检测会用这个函数。"""
        raw = self.get_state()
        if not raw:
            raise RuntimeError("no getstate response bytes were received")
        state = parse_state_response(raw, expected_gripper_id=self.gripper_id)
        if not state.checksum_ok:
            raise ValueError(
                f"invalid getstate checksum 0x{state.checksum:02x}; expected 0x{state.expected_checksum:02x}"
            )
        return state


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe Inspire gripper control script. Default mode is dry-run.")
    # 这个 main 主要用于单独调夹爪；闭环抓取一般由 run_closed_loop_grasp.py 调用。
    parser.add_argument("--port", default="/dev/ttyUSB0", help="Linux example: /dev/ttyUSB0; Windows example: COM3")
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--id", type=int, default=1, help="Gripper ID. Old project default is 1.")
    parser.add_argument("--command", choices=["open", "close", "hold", "move", "state"], default="state")
    parser.add_argument("--target", type=int, default=500, help="Target position for move command, 0-1000.")
    parser.add_argument("--speed", type=int, default=500)
    parser.add_argument("--power", type=int, default=600)
    parser.add_argument("--execute", action="store_true", help="Actually send serial command. Without it, only print.")
    args = parser.parse_args()

    gripper = InspireSerialGripper(
        port=args.port,
        baudrate=args.baudrate,
        gripper_id=args.id,
        dry_run=not args.execute,
    )

    if args.command == "open":
        gripper.open(speed=args.speed)
    elif args.command == "close":
        gripper.close(speed=args.speed, power=args.power, hold=False)
    elif args.command == "hold":
        gripper.close(speed=args.speed, power=args.power, hold=True)
    elif args.command == "move":
        gripper.move_to(args.target)
    elif args.command == "state":
        if args.execute:
            state = gripper.read_state()
            print(json.dumps(state.to_dict(), indent=2, ensure_ascii=False))
        else:
            gripper.get_state()


if __name__ == "__main__":
    main()
