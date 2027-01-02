"""Small synchronous client for the MatrixFlow native VMM local control ABI."""
from __future__ import annotations
import socket
import struct

MAGIC = 0x4D46564D
VERSION = 1
CMD_QUERY = 9
HEADER = struct.Struct("=IHHIIII")
REQUEST = struct.Struct("=IHHIIIIQQQ")
RESULT = struct.Struct("=IHHIIIIIIQQ")
MAX_MEMORY_SLOTS = 32

class NativeVmmError(RuntimeError):
    pass

class NativeVmmClient:
    """Connect to a same-UID Unix-domain VMM control socket.

    The server implements capability QUERY and empty-VM create/destroy. Guest memory and vCPU operations are not yet implemented.
    """
    def __init__(self, socket_path: str, timeout: float = 2.0):
        if not isinstance(socket_path, str) or not socket_path:
            raise ValueError("socket_path must be a non-empty string")
        if not isinstance(timeout, (int, float)) or timeout <= 0 or timeout > 30:
            raise ValueError("timeout must be in the range (0, 30]")
        self.socket_path = socket_path
        self.timeout = float(timeout)

    @staticmethod
    def _recv_exact(sock: socket.socket, size: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < size:
            part = sock.recv(size - len(chunks))
            if not part:
                raise NativeVmmError("VMM control socket closed mid-message")
            chunks.extend(part)
        return bytes(chunks)

    def _request(self, command: int, object_id: int = 0, arg0: int = 0, arg1: int = 0):
        expected_command = command
        header = (MAGIC, VERSION, HEADER.size, REQUEST.size, command, 0, 0)
        message = REQUEST.pack(*header, object_id, arg0, arg1)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout)
            sock.connect(self.socket_path)
            sock.sendall(message)
            raw = self._recv_exact(sock, RESULT.size)
        fields = RESULT.unpack(raw)
        magic, version, header_size, struct_size, command, flags, reserved, status, result_reserved, value0, value1 = fields
        if (magic != MAGIC or version != VERSION or header_size != HEADER.size
                or struct_size != RESULT.size or command != expected_command
                or flags != 0 or reserved != 0 or result_reserved != 0):
            raise NativeVmmError("invalid VMM ABI response header")
        if status >= (1 << 31):
            status -= (1 << 32)  # ABI status is signed int32_t.
        return status, value0, value1

    def query(self) -> dict:
        status, capabilities, max_slots = self._request(CMD_QUERY)
        if status != 0:
            raise NativeVmmError(f"VMM query failed with status {status}")
        return {"capabilities": capabilities, "max_memory_slots": max_slots}

    def create_vm(self) -> int:
        status, vm_id, _ = self._request(2)
        if status != 0:
            raise NativeVmmError(f"VM creation failed with status {status}")
        if vm_id == 0:
            raise NativeVmmError("VMM returned an invalid zero VM handle")
        return vm_id

    def destroy_vm(self, vm_id: int) -> None:
        if not isinstance(vm_id, int) or vm_id <= 0 or vm_id >= (1 << 64):
            raise ValueError("vm_id must be a non-zero uint64")
        status, _, _ = self._request(3, vm_id)
        if status != 0:
            raise NativeVmmError(f"VM destruction failed with status {status}")
