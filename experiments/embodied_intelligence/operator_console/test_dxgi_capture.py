import unittest

from dxgi_capture import parse_dxcam_inventory


class DxcamInventoryTests(unittest.TestCase):
    def test_parses_two_gpus_and_three_outputs(self):
        devices = (
            "Device[0]:<Device Name:NVIDIA GeForce RTX 3060 Dedicated VRAM:12288Mb VendorId:4318>\n"
            "Device[1]:<Device Name:AMD Radeon RX 570 Dedicated VRAM:8192Mb VendorId:4098>\n"
        )
        outputs = (
            "Device[0] Output[0]: Res:(1920, 1080) Rot:0 Primary:True\n"
            "Device[0] Output[1]: Res:(1920, 1080) Rot:0 Primary:False\n"
            "Device[1] Output[0]: Res:(2560, 1440) Rot:0 Primary:False\n"
        )
        inventory = parse_dxcam_inventory(devices, outputs)
        self.assertEqual(len(inventory.devices), 2)
        self.assertEqual(inventory.devices[0].name, "NVIDIA GeForce RTX 3060")
        self.assertEqual(inventory.devices[1].name, "AMD Radeon RX 570")
        self.assertEqual(len(inventory.outputs), 3)
        self.assertEqual(inventory.outputs[2].device_index, 1)
        self.assertEqual(inventory.outputs[2].output_index, 0)
        self.assertEqual(inventory.outputs[0].width, 1920)

    def test_rejects_empty_or_unparseable_inventory(self):
        with self.assertRaises(ValueError):
            parse_dxcam_inventory("", "")
        with self.assertRaises(ValueError):
            parse_dxcam_inventory(
                "Device[0]:<Device Name:Adapter Dedicated VRAM:1Mb VendorId:1>",
                "no output data",
            )

    def test_rejects_output_for_unknown_device(self):
        with self.assertRaises(ValueError):
            parse_dxcam_inventory(
                "Device[0]:<Device Name:Adapter Dedicated VRAM:1Mb VendorId:1>",
                "Device[1] Output[0]: Res:(1920, 1080) Rot:0 Primary:False",
            )

    def test_output_label_is_explicit(self):
        inventory = parse_dxcam_inventory(
            "Device[0]:<Device Name:Adapter Dedicated VRAM:1Mb VendorId:1>",
            "Device[0] Output[0]: Res:(1920, 1080) Rot:0 Primary:True",
        )
        self.assertIn("GPU 0 / Output 0", inventory.outputs[0].label)


if __name__ == "__main__":
    unittest.main()
