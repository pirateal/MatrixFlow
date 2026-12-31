import math
import unittest

from matrixflow_daisy_ros2.detection_mapper import scene_to_detection_array


class DetectionMapperTests(unittest.TestCase):
    def test_maps_screen_space_track_to_detection2d(self):
        result = scene_to_detection_array({
            "frame_id": 4,
            "screen_size": [1280, 720],
            "source_metadata": {
                "camera_frame_id": "front_camera_optical",
                "stamp_sec": 123,
                "stamp_nanosec": 456,
            },
            "objects": [{
                "track_id": "obj_00001",
                "class": "infected",
                "confidence": 0.87,
                "bbox": [100, 120, 300, 420],
            }],
        })
        self.assertEqual(result.header.frame_id, "front_camera_optical")
        self.assertEqual(result.header.stamp.sec, 123)
        self.assertEqual(result.header.stamp.nanosec, 456)
        self.assertEqual(len(result.detections), 1)
        detection = result.detections[0]
        self.assertEqual(detection.id, "obj_00001")
        self.assertEqual(detection.results[0].hypothesis.class_id, "infected")
        self.assertAlmostEqual(detection.results[0].hypothesis.score, 0.87)
        self.assertAlmostEqual(detection.bbox.center.position.x, 200.0)
        self.assertAlmostEqual(detection.bbox.center.position.y, 270.0)
        self.assertAlmostEqual(detection.bbox.size_x, 200.0)
        self.assertAlmostEqual(detection.bbox.size_y, 300.0)
        self.assertAlmostEqual(detection.results[0].pose.pose.orientation.w, 1.0)

    def test_clamps_out_of_bounds_boxes_and_confidence(self):
        result = scene_to_detection_array({
            "screen_size": [100, 80],
            "objects": [{
                "class": "player", "confidence": 1.7,
                "bbox": [-10, -20, 110, 100],
            }],
        })
        box = result.detections[0].bbox
        self.assertEqual(box.center.position.x, 50.0)
        self.assertEqual(box.center.position.y, 40.0)
        self.assertEqual(box.size_x, 100.0)
        self.assertEqual(box.size_y, 80.0)
        self.assertEqual(result.detections[0].results[0].hypothesis.score, 1.0)

    def test_invalid_boxes_are_skipped(self):
        result = scene_to_detection_array({
            "screen_size": [640, 480],
            "objects": [
                {"bbox": [0, 0, 0, 5]},
                {"bbox": [0, 0, math.nan, 5]},
                {"bbox": "invalid"},
                "invalid",
            ],
        })
        self.assertEqual(result.detections, [])

    def test_requires_screen_dimensions(self):
        with self.assertRaises(ValueError):
            scene_to_detection_array({"objects": []})


if __name__ == "__main__":
    unittest.main()
