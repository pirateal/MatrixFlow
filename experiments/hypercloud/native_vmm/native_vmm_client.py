"""Synchronous client for the MatrixFlow native VMM local control ABI."""
from __future__ import annotations
import socket
import struct

MAGIC = 0x4D46564D
VERSION = 2
CMD_QUERY = 9
CMD_RAM_ALLOC = 10
CMD_RAM_FREE = 11
CMD_VM_RUN_DEMO = 12
CMD_RAM_WRITE = 13
MAX_RAM_WRITE = 4096
CMD_VCPU_CREATE = 6
CMD_VCPU_RUN = 7
CMD_VCPU_STOP = 8
CMD_MEMORY_SLOT_SET = 4
CMD_MEMORY_SLOT_REMOVE = 5
HEADER = struct.Struct("=IHHIIII")
REQUEST = struct.Struct("=IHHIIIIQQQ")
MEMORY_SLOT = struct.Struct("=IHHIIIIQIIQQQ")
RAM_WRITE_HEADER = struct.Struct("=IHHIIIIQQQII")
RESULT = struct.Struct("=IHHIIIIIIQQ")
MAX_MEMORY_SLOTS = 32
MAX_VCPUS = 16
MAX_GUEST_RAM_PER_VM = 256 * 1024 * 1024


class NativeVmmError(RuntimeError):
    pass


class NativeVmmClient:
    """Client for same-UID local VMM control.

    RAM is allocated by the VMM process. Only opaque allocation tokens cross
    the socket; host virtual addresses are never accepted from the client.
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

    def _exchange(self, command: int, message: bytes):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout)
            sock.connect(self.socket_path)
            sock.sendall(message)
            raw = self._recv_exact(sock, RESULT.size)
        fields = RESULT.unpack(raw)
        magic, version, header_size, struct_size, response_command, flags, reserved, status, result_reserved, value0, value1 = fields
        if (magic != MAGIC or version != VERSION or header_size != HEADER.size
                or struct_size != RESULT.size or response_command != command
                or flags != 0 or reserved != 0 or result_reserved != 0):
            raise NativeVmmError("invalid VMM ABI response header")
        if status >= (1 << 31):
            status -= (1 << 32)
        return status, value0, value1

    def _request(self, command: int, object_id: int = 0, arg0: int = 0, arg1: int = 0):
        header = (MAGIC, VERSION, HEADER.size, REQUEST.size, command, 0, 0)
        return self._exchange(command, REQUEST.pack(*header, object_id, arg0, arg1))

    def _slot_request(self, command: int, vm_id: int, slot: int,
                      guest_phys_addr: int = 0, memory_size: int = 0,
                      backing_token: int = 0):
        header = (MAGIC, VERSION, HEADER.size, MEMORY_SLOT.size, command, 0, 0)
        message = MEMORY_SLOT.pack(*header, vm_id, slot, 0,
                                   guest_phys_addr, memory_size, backing_token)
        return self._exchange(command, message)

    @staticmethod
    def _uint(value: int, name: str, allow_zero: bool = False):
        minimum = 0 if allow_zero else 1
        if not isinstance(value, int) or value < minimum or value >= (1 << 64):
            raise ValueError(f"{name} must be a {'non-zero ' if not allow_zero else ''}uint64")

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
        self._uint(vm_id, "vm_id")
        status, _, _ = self._request(3, vm_id)
        if status != 0:
            raise NativeVmmError(f"VM destruction failed with status {status}")

    def create_vcpu(self, vm_id: int, vcpu_id: int) -> int:
        self._uint(vm_id, "vm_id")
        if not isinstance(vcpu_id, int) or not 0 <= vcpu_id < MAX_VCPUS:
            raise ValueError("vcpu_id is outside the supported range")
        status, created_id, _ = self._request(CMD_VCPU_CREATE, vm_id, vcpu_id)
        if status != 0:
            raise NativeVmmError(f"vCPU creation failed with status {status}")
        if created_id != vcpu_id:
            raise NativeVmmError("VMM returned an unexpected vCPU identity")
        return created_id

    def run_vcpu(self, vm_id: int, vcpu_id: int) -> dict:
        self._uint(vm_id, "vm_id")
        if not isinstance(vcpu_id, int) or not 0 <= vcpu_id < MAX_VCPUS:
            raise ValueError("vcpu_id is outside the supported range")
        status, value, exits = self._request(CMD_VCPU_RUN, vm_id, vcpu_id)
        if status != 0:
            raise NativeVmmError(f"vCPU execution failed with status {status}")
        if value != 42 or exits not in (1, 2):
            raise NativeVmmError("vCPU returned an invalid fixed-demo exit result")
        return {"value": value, "exits": exits}

    def stop_vcpu(self, vm_id: int, vcpu_id: int) -> None:
        self._uint(vm_id, "vm_id")
        if not isinstance(vcpu_id, int) or not 0 <= vcpu_id < MAX_VCPUS:
            raise ValueError("vcpu_id is outside the supported range")
        status, _, _ = self._request(CMD_VCPU_STOP, vm_id, vcpu_id)
        if status != 0:
            raise NativeVmmError(f"vCPU stop failed with status {status}")

    def run_demo_guest(self, vm_id: int) -> dict:
        self._uint(vm_id, "vm_id")
        status, value, exits = self._request(CMD_VM_RUN_DEMO, vm_id)
        if status != 0:
            raise NativeVmmError(f"native demo guest failed with status {status}")
        if value != 42 or exits not in (1, 2):
            raise NativeVmmError("native demo guest returned an invalid exit result")
        return {"value": value, "exits": exits}

    def allocate_ram(self, vm_id: int, size: int) -> int:
        self._uint(vm_id, "vm_id")
        if not isinstance(size, int) or size <= 0 or size > MAX_GUEST_RAM_PER_VM:
            raise ValueError("size must be between 1 and 256 MiB")
        status, token, allocated = self._request(CMD_RAM_ALLOC, vm_id, size)
        if status != 0:
            raise NativeVmmError(f"guest RAM allocation failed with status {status}")
        if token == 0 or allocated != size:
            raise NativeVmmError("VMM returned an invalid RAM allocation")
        return token

    def write_ram(self, vm_id: int, backing_token: int, offset: int, data: bytes) -> int:
        self._uint(vm_id, "vm_id")
        self._uint(backing_token, "backing_token")
        if not isinstance(offset, int) or offset < 0 or offset >= (1 << 64):
            raise ValueError("offset must be a uint64")
        if not isinstance(data, (bytes, bytearray, memoryview)) or not data or len(data) > MAX_RAM_WRITE:
            raise ValueError("data must contain between 1 and 4096 bytes")
        payload = bytes(data)
        header = (MAGIC, VERSION, HEADER.size, RAM_WRITE_HEADER.size + MAX_RAM_WRITE,
                  CMD_RAM_WRITE, 0, 0, vm_id, backing_token, offset, len(payload), 0)
        message = RAM_WRITE_HEADER.pack(*header) + payload + bytes(MAX_RAM_WRITE - len(payload))
        status, written, _ = self._exchange(CMD_RAM_WRITE, message)
        if status != 0:
            raise NativeVmmError(f"guest RAM write failed with status {status}")
        if written != len(payload):
            raise NativeVmmError("VMM acknowledged an incorrect guest RAM write size")
        return written

    def load_ram(self, vm_id: int, backing_token: int, offset: int, data: bytes) -> int:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ValueError("data must be bytes-like")
        payload = memoryview(data)
        total = 0
        while total < len(payload):
            chunk = payload[total:total + MAX_RAM_WRITE]
            total += self.write_ram(vm_id, backing_token, offset + total, chunk)
        return total

    def free_ram(self, vm_id: int, backing_token: int) -> None:
        self._uint(vm_id, "vm_id")
        self._uint(backing_token, "backing_token")
        status, _, _ = self._request(CMD_RAM_FREE, vm_id, backing_token)
        if status != 0:
            raise NativeVmmError(f"guest RAM release failed with status {status}")

    def set_memory_slot(self, vm_id: int, slot: int, guest_phys_addr: int,
                        memory_size: int, backing_token: int) -> None:
        self._uint(vm_id, "vm_id")
        self._uint(backing_token, "backing_token")
        if not isinstance(slot, int) or not 0 <= slot < MAX_MEMORY_SLOTS:
            raise ValueError("slot is outside the supported range")
        for value, name in ((guest_phys_addr, "guest_phys_addr"),
                            (memory_size, "memory_size")):
            if not isinstance(value, int) or value < 0 or value >= (1 << 64):
                raise ValueError(f"{name} must be a uint64")
        status, _, _ = self._slot_request(CMD_MEMORY_SLOT_SET, vm_id, slot,
                                          guest_phys_addr, memory_size, backing_token)
        if status != 0:
            raise NativeVmmError(f"memory-slot registration failed with status {status}")

    def remove_memory_slot(self, vm_id: int, slot: int) -> None:
        self._uint(vm_id, "vm_id")
        if not isinstance(slot, int) or not 0 <= slot < MAX_MEMORY_SLOTS:
            raise ValueError("slot is outside the supported range")
        status, _, _ = self._slot_request(CMD_MEMORY_SLOT_REMOVE, vm_id, slot)
        if status != 0:
            raise NativeVmmError(f"memory-slot removal failed with status {status}")
