"""Lightweight temporal association for screen-space detections.

This deliberately tracks visual detections only. It does not claim world coordinates
or identify DayZ-specific entity types.
"""


class ScreenSpaceTracker:
    def __init__(self, max_missed_frames=10, max_center_distance=0.16, min_iou=0.04):
        self.max_missed_frames = int(max_missed_frames)
        self.max_center_distance = float(max_center_distance)
        self.min_iou = float(min_iou)
        self.tracks = {}
        self.next_id = 1
        self.last_frame = None

    @staticmethod
    def _box(box, width, height):
        x1, y1, x2, y2 = [float(v) for v in box]
        return (
            max(0.0, min(1.0, x1 / width)),
            max(0.0, min(1.0, y1 / height)),
            max(0.0, min(1.0, x2 / width)),
            max(0.0, min(1.0, y2 / height)),
        )

    @staticmethod
    def _iou(a, b):
        left = max(a[0], b[0])
        top = max(a[1], b[1])
        right = min(a[2], b[2])
        bottom = min(a[3], b[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _region(cx, cy):
        horizontal = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
        vertical = "upper" if cy < 1 / 3 else "lower" if cy > 2 / 3 else "middle"
        return horizontal + "_" + vertical

    @staticmethod
    def _motion(dx, dy):
        if abs(dx) < 0.008 and abs(dy) < 0.008:
            return "stationary"
        horizontal = "left" if dx < -0.008 else "right" if dx > 0.008 else ""
        vertical = "up" if dy < -0.008 else "down" if dy > 0.008 else ""
        return "_".join(part for part in (vertical, horizontal) if part) or "stationary"

    def update(self, frame_id, detections, width, height):
        width, height = max(1, int(width)), max(1, int(height))
        frame_number = int(frame_id)
        if self.last_frame is not None and frame_number <= self.last_frame:
            self.tracks.clear()
            self.next_id = 1
        self.last_frame = frame_number
        normalized = []
        for detection in detections:
            box = self._box(detection["xyxy"], width, height)
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            normalized.append((detection, box, cx, cy))

        candidates = []
        for index, (detection, box, cx, cy) in enumerate(normalized):
            label = str(detection.get("label", "unknown"))
            for track_id, track in self.tracks.items():
                age_gap = frame_number - track["last_frame"]
                if track["label"] != label or age_gap < 1 or age_gap > self.max_missed_frames + 1:
                    continue
                dx, dy = cx - track["cx"], cy - track["cy"]
                distance = (dx * dx + dy * dy) ** 0.5
                overlap = self._iou(box, track["box"])
                if distance <= self.max_center_distance or overlap >= self.min_iou:
                    score = distance + (1.0 - overlap) * 0.04
                    candidates.append((score, index, track_id, dx, dy, age_gap))
        candidates.sort(key=lambda item: item[0])

        assigned_detections = set()
        assigned_tracks = set()
        assignments = {}
        for score, index, track_id, dx, dy, age_gap in candidates:
            if index in assigned_detections or track_id in assigned_tracks:
                continue
            assigned_detections.add(index)
            assigned_tracks.add(track_id)
            assignments[index] = (track_id, dx, dy, age_gap)

        output = []
        for index, (detection, box, cx, cy) in enumerate(normalized):
            if index in assignments:
                track_id, dx, dy, age_gap = assignments[index]
                track = self.tracks[track_id]
                track["hits"] += 1
                track["last_frame"] = frame_number
                track["cx"], track["cy"], track["box"] = cx, cy, box
            else:
                track_id = f"obj_{self.next_id:06d}"
                self.next_id += 1
                dx = dy = 0.0
                age_gap = 1
                track = {
                    "label": str(detection.get("label", "unknown")),
                    "first_frame": frame_number, "last_frame": frame_number,
                    "hits": 1, "cx": cx, "cy": cy, "box": box,
                }
                self.tracks[track_id] = track

            px1, py1, px2, py2 = detection["xyxy"]
            output.append({
                "object_id": track_id,
                "track_id": track_id,
                "track_age_frames": frame_number - track["first_frame"] + 1,
                "class": str(detection.get("label", "unknown")),
                "confidence": float(detection.get("confidence", 0.0)),
                "screen_center": [round(cx * width, 1), round(cy * height, 1)],
                "normalized_center": [round(cx, 4), round(cy, 4)],
                "relative_region": self._region(cx, cy),
                "bbox": [round(float(v), 1) for v in (px1, py1, px2, py2)],
                "motion": self._motion(dx, dy),
                "screen_velocity_per_frame": [round(dx / max(1, age_gap), 4), round(dy / max(1, age_gap), 4)],
            })

        expired = [
            track_id for track_id, track in self.tracks.items()
            if frame_number - track["last_frame"] > self.max_missed_frames
        ]
        for track_id in expired:
            del self.tracks[track_id]
        return output
