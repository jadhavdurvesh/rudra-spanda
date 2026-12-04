import cv2

class FaceDetector:
    """Lightweight baseline face detector. Replace with a stronger detector after baseline tests."""
    def __init__(self, min_size: int = 90):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError("OpenCV frontal-face cascade could not be loaded")
        self.min_size = min_size

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                               minSize=(self.min_size, self.min_size))
        if len(faces) == 0:
            return None
        return tuple(map(int, max(faces, key=lambda b: b[2] * b[3])))

    @staticmethod
    def forehead_roi(frame, face_box):
        x, y, w, h = face_box
        x1, x2 = x + int(.25*w), x + int(.75*w)
        y1, y2 = y + int(.12*h), y + int(.32*h)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2], (x1, y1, x2, y2)
