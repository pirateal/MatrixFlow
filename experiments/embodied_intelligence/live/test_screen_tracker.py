import unittest

from screen_tracker import ScreenSpaceTracker


class ScreenSpaceTrackerTests(unittest.TestCase):
    def test_keeps_identity_and_estimates_motion(self):
        tracker = ScreenSpaceTracker()
        first = tracker.update(1, [
            {"label": "person", "confidence": 0.9, "xyxy": [100, 100, 160, 220]}
        ], 640, 480)
        second = tracker.update(2, [
            {"label": "person", "confidence": 0.88, "xyxy": [112, 100, 172, 220]}
        ], 640, 480)
        self.assertEqual(first[0]["track_id"], second[0]["track_id"])
        self.assertEqual(second[0]["track_age_frames"], 2)
        self.assertEqual(second[0]["motion"], "right")
        self.assertGreater(second[0]["screen_velocity_per_frame"][0], 0)

    def test_distinct_objects_get_distinct_tracks(self):
        tracker = ScreenSpaceTracker()
        result = tracker.update(1, [
            {"label": "person", "confidence": 0.9, "xyxy": [40, 50, 90, 180]},
            {"label": "person", "confidence": 0.8, "xyxy": [500, 50, 550, 180]},
        ], 640, 480)
        self.assertEqual(len({item["track_id"] for item in result}), 2)

    def test_track_expires_after_missed_frames(self):
        tracker = ScreenSpaceTracker(max_missed_frames=2)
        first = tracker.update(1, [
            {"label": "car", "confidence": 0.9, "xyxy": [100, 100, 200, 180]}
        ], 640, 480)[0]["track_id"]
        tracker.update(2, [], 640, 480)
        tracker.update(3, [], 640, 480)
        tracker.update(4, [], 640, 480)
        next_id = tracker.update(5, [
            {"label": "car", "confidence": 0.9, "xyxy": [100, 100, 200, 180]}
        ], 640, 480)[0]["track_id"]
        self.assertNotEqual(first, next_id)

    def test_resets_when_client_frame_sequence_restarts(self):
        tracker = ScreenSpaceTracker()
        first = tracker.update(25, [
            {"label": "person", "confidence": 0.9, "xyxy": [100, 100, 160, 220]}
        ], 640, 480)[0]["track_id"]
        restarted = tracker.update(1, [
            {"label": "person", "confidence": 0.9, "xyxy": [100, 100, 160, 220]}
        ], 640, 480)[0]["track_id"]
        self.assertNotEqual(first, restarted)


if __name__ == "__main__":
    unittest.main()
