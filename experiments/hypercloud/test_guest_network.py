import unittest
from guest_network import GuestNetworkError, qemu_network_args, validate_network_profile

class GuestNetworkProfileTests(unittest.TestCase):
    def test_network_none_remains_default(self):
        self.assertEqual(validate_network_profile("none"), "none")
        self.assertEqual(qemu_network_args("none", "x86_64"), [])

    def test_user_profile_is_loopback_only_and_arch_specific(self):
        profile = {"mode":"user","services":[{"name":"echo","guest_port":19391,"host_port":29191}]}
        normalized = validate_network_profile(profile)
        self.assertEqual(normalized["services"][0]["host_address"], "127.0.0.1")
        args = qemu_network_args(profile, "x86_64")
        self.assertIn("user,id=net0,restrict=on,hostfwd=tcp:127.0.0.1:29191-:19391", args)
        self.assertIn("virtio-net-pci,netdev=net0", args)
        arm = qemu_network_args(profile, "aarch64")
        self.assertIn("virtio-net-device,netdev=net0", arm)

    def test_rejects_public_host_bind_and_arbitrary_ports(self):
        base = {"mode":"user","services":[{"name":"echo","guest_port":19391,"host_port":29191}]}
        with self.assertRaises(GuestNetworkError):
            validate_network_profile({**base, "bind":"0.0.0.0"})
        with self.assertRaises(GuestNetworkError):
            validate_network_profile({"mode":"user","services":[{"name":"ssh","guest_port":22,"host_port":2222}]})
        with self.assertRaises(GuestNetworkError):
            validate_network_profile({"mode":"tap","services":[]})

    def test_rejects_duplicate_or_invalid_ports(self):
        with self.assertRaises(GuestNetworkError):
            validate_network_profile({"mode":"user","services":[
                {"name":"echo","guest_port":19391,"host_port":29191},
                {"name":"echo","guest_port":19391,"host_port":29192}]})
        with self.assertRaises(GuestNetworkError):
            validate_network_profile({"mode":"user","services":[
                {"name":"echo","guest_port":19391,"host_port":80}]})

if __name__ == "__main__":
    unittest.main()
