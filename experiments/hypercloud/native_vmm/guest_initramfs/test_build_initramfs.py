import stat
import tempfile
import unittest
from pathlib import Path

from build_initramfs import build_archive


def parse_newc(blob: bytes):
    entries = {}
    offset = 0
    while offset < len(blob):
        header = blob[offset:offset + 110]
        if len(header) != 110 or header[:6] != b"070701":
            raise AssertionError("invalid newc header")
        fields = [int(header[6 + i * 8:14 + i * 8], 16) for i in range(13)]
        filesize, namesize = fields[6], fields[11]
        offset += 110
        name = blob[offset:offset + namesize - 1].decode()
        offset = (offset + namesize + 3) & ~3
        data = blob[offset:offset + filesize]
        offset = (offset + filesize + 3) & ~3
        entries[name] = (fields[1], data)
        if name == "TRAILER!!!":
            break
    return entries


class InitramfsTests(unittest.TestCase):
    def test_builds_valid_newc_with_expected_guest_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            busybox = root / "busybox"
            busybox.write_bytes(b"test-static-busybox")
            busybox.chmod(0o755)
            init = root / "init"
            init.write_text("#!/bin/sh\necho boot\n")
            archive = build_archive(busybox, init)
            entries = parse_newc(archive)
            self.assertIn("TRAILER!!!", entries)
            self.assertEqual(entries["bin/busybox"][1], b"test-static-busybox")
            self.assertEqual(entries["init"][1], init.read_bytes())
            self.assertEqual(stat.S_IFMT(entries["bin/sh"][0]), stat.S_IFLNK)
            self.assertEqual(entries["bin/sh"][1], b"busybox")
            for applet in ("cat", "ip", "mount", "sed", "tail", "tr"):
                self.assertEqual(stat.S_IFMT(entries[f"bin/{applet}"][0]), stat.S_IFLNK)
            self.assertEqual(stat.S_IFMT(entries["proc"][0]), stat.S_IFDIR)

    def test_rejects_non_executable_busybox(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            busybox = root / "busybox"
            busybox.write_text("not executable")
            init = root / "init"
            init.write_text("#!/bin/sh\n")
            with self.assertRaisesRegex(ValueError, "executable"):
                build_archive(busybox, init)


if __name__ == "__main__":
    unittest.main()
