"""SPANDA processing core. Camera transport is provided by phone_server.py."""
import time
import cv2
from .models import PersonAssessment, Measurement
from .vision.face import FaceDetector
from .physiology.signals import SignalEngine
from .telemetry.writer import JsonlWriter


class SpandaProcessor:
    def __init__(self, mode="rgb", jsonl="runs/spanda_assessments.jsonl", enable_pose=True):
        self.mode = mode
        self.face_detector = FaceDetector()
        self.signal_engine = SignalEngine()
        self.pose_engine = None
        if enable_pose:
            try:
                from .vision.pose import PoseEngine
                self.pose_engine = PoseEngine()
            except Exception as exc:
                print(f"[SPANDA] Pose disabled: {exc}", flush=True)
        self.writer = JsonlWriter(jsonl) if jsonl else None
        self.last_emit = 0.0
        self.last_assessment = None
        self.last_hr_update = 0.0
        self.cached_hr = Measurement(unit="bpm", status="COLLECTING",
            quality="INSUFFICIENT_DATA", method=f"{mode}_rppg")

    @staticmethod
    def _chest_roi(frame, pose_result):
        if not pose_result or not pose_result.get("landmarks"):
            return None, None
        h, w = frame.shape[:2]
        lm = pose_result["landmarks"]
        pts = [lm[i] for i in (11, 12, 23, 24)]
        if min(getattr(p, "visibility", 1.0) for p in pts) < 0.45:
            return None, None
        sx = (pts[0].x + pts[1].x) / 2
        sy = (pts[0].y + pts[1].y) / 2
        hx = (pts[2].x + pts[3].x) / 2
        hy = (pts[2].y + pts[3].y) / 2
        x1 = max(0, int((min(sx, hx) - 0.12) * w))
        x2 = min(w, int((max(sx, hx) + 0.12) * w))
        y1 = max(0, int((sy + 0.04) * h))
        y2 = min(h, int((sy + 0.55 * (hy - sy)) * h))
        if x2 <= x1 or y2 <= y1:
            return None, None
        return frame[y1:y2, x1:x2], (x1, y1, x2, y2)

    def process(self, frame, timestamp):
        display = frame.copy()
        assessment = PersonAssessment(timestamp=timestamp)
        pose_result = self.pose_engine.process(frame, timestamp) if self.pose_engine else None
        if pose_result:
            assessment.detected = True
            assessment.posture = pose_result["posture"]
            assessment.fall_event = pose_result["fall_event"]
            assessment.movement = pose_result["movement"]
            chest, box = self._chest_roi(frame, pose_result)
            if chest is not None:
                self.signal_engine.add_chest(timestamp, chest)
                x1, y1, x2, y2 = box
                cv2.rectangle(display, (x1, y1), (x2, y2), (255, 180, 0), 2)

        face_box = self.face_detector.detect(frame)
        if face_box:
            assessment.detected = True
            x, y, w, h = face_box
            roi, rect = self.face_detector.forehead_roi(frame, face_box)
            if roi is not None:
                self.signal_engine.add_face(timestamp, roi)
                rx1, ry1, rx2, ry2 = rect
                cv2.rectangle(display, (rx1, ry1), (rx2, ry2), (0, 220, 255), 2)
            cv2.rectangle(display, (x, y), (x + w, y + h), (50, 220, 80), 2)
            now = time.monotonic()
            if now - self.last_hr_update >= 0.5:
                self.cached_hr = self.signal_engine.heart_rate(self.mode)
                self.last_hr_update = now
            assessment.heart_rate = self.cached_hr
        else:
            assessment.heart_rate = Measurement(unit="bpm", status="SIGNAL_UNAVAILABLE",
                quality="NO_FACE", method=f"{self.mode}_rppg",
                details=self.signal_engine.diagnostics())
            self.cached_hr = assessment.heart_rate

        if self.pose_engine and assessment.detected:
            assessment.respiratory_rate = self.signal_engine.respiratory_rate()
        elif not self.pose_engine:
            assessment.respiratory_rate.status = "POSE_MODULE_DISABLED"

        hr = assessment.heart_rate.value
        bpm_text = f"{hr:.0f} bpm" if hr is not None else "-- bpm"
        cv2.putText(display, "RUDRA SPANDA | LIVE ASSESSMENT", (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(display, f"Pulse: {bpm_text} [{assessment.heart_rate.status}]",
                    (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(display, f"Posture: {assessment.posture} | Fall: {assessment.fall_event}",
                    (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(display, "Experimental only - not medical/triage use",
                    (12, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255), 1)
        now = time.monotonic()
        if self.writer and now - self.last_emit >= 1.0:
            self.writer.write(assessment.to_dict())
            self.last_emit = now
        self.last_assessment = assessment.to_dict()
        return display

    def close(self):
        if self.pose_engine:
            self.pose_engine.close()
        if self.writer:
            self.writer.close()
