from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from inspire_gripper_driver import InspireCommand, InspireSerialGripper, parse_state_response


def make_state_frame(
    *,
    gripper_id: int = 1,
    motion_status: int = 6,
    fault_code: int = 0x12,
    temperature_c: int = 33,
    opening_raw: int = 345,
    power_raw: int = 678,
) -> bytes:
    data = [
        0xEB,
        0x90,
        gripper_id,
        8,
        0x41,
        motion_status,
        fault_code,
        temperature_c,
        opening_raw & 0xFF,
        (opening_raw >> 8) & 0xFF,
        power_raw & 0xFF,
        (power_raw >> 8) & 0xFF,
    ]
    data.append(sum(data[2:]) & 0xFF)
    return bytes(data)


def test_command_packets_match_legacy_e_grasp_inspire_driver():
    command = InspireCommand(gripper_id=1)

    assert command.movemax(1000).hex(" ") == "eb 90 01 03 11 e8 03 00"
    assert command.movemin(500, 400).hex(" ") == "eb 90 01 05 10 f4 01 90 01 9c"
    assert command.moveminhold(500, 400).hex(" ") == "eb 90 01 05 18 f4 01 90 01 a4"
    assert command.movetgt(1000).hex(" ") == "eb 90 01 03 54 e8 03 43"
    assert command.getstate().hex(" ") == "eb 90 01 01 41 43"


def test_parse_state_response_valid_frame():
    state = parse_state_response(make_state_frame(), expected_gripper_id=1)

    assert state.gripper_id == 1
    assert state.data_length == 8
    assert state.opcode == 0x41
    assert state.motion_status == 6
    assert state.motion_status_name == "force_control_stop"
    assert state.is_motion_finished is True
    assert state.fault_code == 0x12
    assert state.fault_names == ("overheat_fault", "communication_fault")
    assert state.has_fault is True
    assert state.temperature_c == 33
    assert state.opening_raw == 345
    assert state.power_raw == 678
    assert state.checksum_ok is True
    assert state.to_dict()["raw_hex"].startswith("eb 90 01 08 41")


def test_parse_state_response_unknown_motion_status_without_faults():
    state = parse_state_response(make_state_frame(motion_status=99, fault_code=0), expected_gripper_id=1)

    assert state.motion_status_name == "unknown_99"
    assert state.is_motion_finished is False
    assert state.fault_names == ()
    assert state.has_fault is False


@pytest.mark.parametrize(
    ("frame", "pattern"),
    [
        (b"\xEB\x90\x01", "expected 13 bytes"),
        (bytes([0x00, 0x90, 1, 8, 0x41, 6, 0, 25, 0, 0, 0, 0, 0]), "invalid getstate response header"),
        (bytes([0xEB, 0x90, 1, 7, 0x41, 6, 0, 25, 0, 0, 0, 0, 0]), "length byte"),
        (bytes([0xEB, 0x90, 1, 8, 0x42, 6, 0, 25, 0, 0, 0, 0, 0]), "unexpected opcode"),
    ],
)
def test_parse_state_response_rejects_invalid_frame_shape(frame, pattern):
    with pytest.raises(ValueError, match=pattern):
        parse_state_response(frame, expected_gripper_id=1)


def test_parse_state_response_rejects_unexpected_gripper_id():
    with pytest.raises(ValueError, match="unexpected gripper id"):
        parse_state_response(make_state_frame(gripper_id=2), expected_gripper_id=1)


def test_parse_state_response_reports_bad_checksum():
    frame = bytearray(make_state_frame())
    frame[-1] ^= 0xFF

    state = parse_state_response(frame, expected_gripper_id=1)

    assert state.checksum_ok is False
    assert state.checksum != state.expected_checksum


def test_get_state_reads_13_bytes():
    class CaptureGripper(InspireSerialGripper):
        def __init__(self):
            super().__init__(port="COM_TEST", dry_run=True)
            self.last_read_size = None

        def send(self, packet: bytes, read_size: int = 0) -> bytes:
            self.last_read_size = read_size
            return b""

    gripper = CaptureGripper()

    assert gripper.get_state() == b""
    assert gripper.last_read_size == 13


def test_read_state_returns_parsed_state():
    class FakeGripper(InspireSerialGripper):
        def send(self, packet: bytes, read_size: int = 0) -> bytes:
            assert read_size == 13
            return make_state_frame(gripper_id=2, motion_status=1, fault_code=0)

    state = FakeGripper(port="COM_TEST", gripper_id=2, dry_run=False).read_state()

    assert state.gripper_id == 2
    assert state.motion_status_name == "max_open_in_place"
    assert state.checksum_ok is True


def test_read_state_rejects_empty_response():
    class EmptyGripper(InspireSerialGripper):
        def send(self, packet: bytes, read_size: int = 0) -> bytes:
            return b""

    with pytest.raises(RuntimeError, match="no getstate response"):
        EmptyGripper(port="COM_TEST", dry_run=False).read_state()


def test_read_state_rejects_bad_checksum():
    class BadChecksumGripper(InspireSerialGripper):
        def send(self, packet: bytes, read_size: int = 0) -> bytes:
            frame = bytearray(make_state_frame())
            frame[-1] ^= 0x01
            return bytes(frame)

    with pytest.raises(ValueError, match="invalid getstate checksum"):
        BadChecksumGripper(port="COM_TEST", dry_run=False).read_state()
