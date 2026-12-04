"""MediaPipe Tasks Pose Landmarker adapter (new Tasks API; no mp.solutions dependency)."""
from pathlib import Path
import cv2

class PoseEngine:
    # MediaPipe Pose landmark indices: shoulders 11/12, hips 23/24, nose 0.
    def __init__(self, model_path="models/pose_landmarker_lite.task"):
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            import mediapipe as mp
        except Exception as exc:
            raise RuntimeError(f"MediaPipe Tasks unavailable: {exc}") from exc
        p = Path(model_path)
        if not p.exists():
            raise RuntimeError(f"Pose model not found: {p}. Run: python tools/download_pose_model.py")
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(p.resolve())),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self.mp = mp
        self.previous_posture = "UNKNOWN"
        self.previous_center_y = None
        self.previous_time = None
        self.last_fall_time = -1e9
        self.last_timestamp_ms = -1

    def process(self, frame, timestamp):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(self.last_timestamp_ms + 1, int(timestamp * 1000))
        self.last_timestamp_ms = ts_ms
        result = self.landmarker.detect_for_video(image, ts_ms)
        if not result.pose_landmarks:
            self.previous_posture = "UNKNOWN"
            self.previous_center_y = None
            self.previous_time = timestamp
            return None
        lm = result.pose_landmarks[0]
        def point(i):
            p = lm[i]
            visibility = getattr(p, "visibility", 1.0)
            return (float(p.x), float(p.y), float(visibility))
        ls, rs, lh, rh, nose = point(11), point(12), point(23), point(24), point(0)
        if min(ls[2], rs[2], lh[2], rh[2]) < .35:
            return {"posture":"UNKNOWN","fall_event":False,"movement":"UNKNOWN","landmarks":lm}
        shoulder=((ls[0]+rs[0])/2,(ls[1]+rs[1])/2)
        hip=((lh[0]+rh[0])/2,(lh[1]+rh[1])/2)
        import math
        angle=abs(math.degrees(math.atan2(shoulder[0]-hip[0], shoulder[1]-hip[1])))
        horizontal=angle>55
        center_y=(shoulder[1]+hip[1])/2
        posture="LYING_OR_HORIZONTAL" if horizontal else (
            "UPRIGHT_OR_SEATED" if nose[2]>.3 and nose[1]<shoulder[1]-.04 else "UNKNOWN")
        dt=timestamp-self.previous_time if self.previous_time is not None else None
        drop=(self.previous_center_y is not None and dt is not None and 0<dt<1.0 and center_y-self.previous_center_y>.12)
        fall=(posture=="LYING_OR_HORIZONTAL" and
              (self.previous_posture=="UPRIGHT_OR_SEATED" or drop) and
              timestamp-self.last_fall_time>3.0)
        if fall: self.last_fall_time=timestamp
        movement="POSTURE_CHANGE" if posture!=self.previous_posture else "TRACKED"
        self.previous_posture,self.previous_center_y,self.previous_time=posture,center_y,timestamp
        return {"posture":posture,"fall_event":bool(fall),"movement":movement,"landmarks":lm}

    def close(self):
        self.landmarker.close()
