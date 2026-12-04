from collections import deque
import numpy as np
from scipy.signal import butter, detrend, find_peaks, welch, sosfiltfilt
from ..models import Measurement

class SignalEngine:
    """Experimental signal extraction. Outputs are estimates, never medical decisions."""
    def __init__(self, window_seconds=30):
        self.window_seconds = window_seconds
        self.face = deque(maxlen=2400)   # (monotonic timestamp, RGB means, grayscale mean)
        self.chest = deque(maxlen=2400)  # (monotonic timestamp, grayscale mean)

    @staticmethod
    def _roi_mean(roi):
        if roi is None or roi.size == 0:
            return None
        return np.mean(roi.reshape(-1, roi.shape[-1]), axis=0).astype(float)

    def add_face(self, timestamp, roi):
        v = self._roi_mean(roi)
        if v is not None:
            # OpenCV BGR order
            self.face.append((timestamp, float(v[2]), float(v[1]), float(v[0]), float(np.mean(v))))

    def add_chest(self, timestamp, roi):
        v = self._roi_mean(roi)
        if v is not None:
            self.chest.append((timestamp, float(np.mean(v))))

    @staticmethod
    def _uniform(values, min_fs=10):
        a = np.asarray(values, dtype=float)
        if len(a) < 2:
            return None, None
        t = a[:, 0]
        dt = np.diff(t)
        if np.any(dt <= 0):
            return None, None
        fs = 1.0 / float(np.median(dt))
        if fs < min_fs or np.max(dt) > .5:
            return None, None
        grid = np.arange(t[0], t[-1], 1.0/fs)
        if len(grid) < 2:
            return None, None
        out = np.column_stack([np.interp(grid, t, a[:, c]) for c in range(1, a.shape[1])])
        return grid, out

    def heart_rate(self, mode="rgb"):
        if len(self.face) < 120:
            return Measurement(unit="bpm", status="COLLECTING", quality="INSUFFICIENT_DATA", method=f"{mode}_rppg")
        data = list(self.face)
        grid, x = self._uniform([[r[0], *r[1:]] for r in data])
        if grid is None:
            return Measurement(unit="bpm", status="LOW_FRAME_RATE", quality="UNAVAILABLE", method=f"{mode}_rppg")
        fs = 1.0 / np.median(np.diff(grid))
        if grid[-1] - grid[0] < 12:
            return Measurement(unit="bpm", status="COLLECTING", quality="INSUFFICIENT_WINDOW", method=f"{mode}_rppg")
        if mode == "rgb":
            x = x[:, :3]
            x = x / (np.mean(x, axis=0, keepdims=True) + 1e-8) - 1
            s1, s2 = x[:,1]-x[:,2], -2*x[:,0]+x[:,1]+x[:,2]
            pulse = s1 + (np.std(s1)/(np.std(s2)+1e-8))*s2
        else:
            intensity = x[:, 3]
            # Detrending removes slow illumination drift; this remains an experimental NIR method.
            pulse = detrend(intensity)
        try:
            sos = butter(3, [.7, 3.0], btype="bandpass", fs=fs, output="sos")
            filtered = sosfiltfilt(sos, detrend(pulse))
        except ValueError:
            return Measurement(unit="bpm", status="FILTER_ERROR", quality="UNAVAILABLE", method=f"{mode}_rppg")
        freqs, power = welch(filtered, fs=fs, nperseg=min(len(filtered), int(fs*10)))
        mask = (freqs >= .7) & (freqs <= 3.0)
        if not np.any(mask):
            return Measurement(unit="bpm", status="SIGNAL_UNAVAILABLE", quality="UNAVAILABLE", method=f"{mode}_rppg")
        p = power[mask]
        peak = int(np.argmax(p))
        ratio = float(p[peak] / (np.median(p) + 1e-12))
        quality = "RESEARCH_STRONG" if ratio >= 8 else "RESEARCH_WEAK" if ratio >= 3 else "POOR"
        bpm = float(freqs[mask][peak] * 60)
        return Measurement(value=round(bpm, 1), unit="bpm", status="ESTIMATE_ONLY", quality=quality, method=f"{mode}_rppg_peak_psd")

    def respiratory_rate(self):
        if len(self.chest) < 180:
            return Measurement(unit="breaths/min", status="COLLECTING", quality="INSUFFICIENT_DATA", method="chest_roi_motion_proxy")
        data = list(self.chest)
        grid, x = self._uniform(data, min_fs=2)
        if grid is None or grid[-1]-grid[0] < 20:
            return Measurement(unit="breaths/min", status="COLLECTING", quality="INSUFFICIENT_WINDOW", method="chest_roi_motion_proxy")
        fs = 1.0 / np.median(np.diff(grid))
        sig = detrend(x[:,0])
        try:
            sos = butter(3, [.1, .5], btype="bandpass", fs=fs, output="sos")
            filtered = sosfiltfilt(sos, sig)
        except ValueError:
            return Measurement(unit="breaths/min", status="FILTER_ERROR", quality="UNAVAILABLE", method="chest_roi_motion_proxy")
        freqs, power = welch(filtered, fs=fs, nperseg=min(len(filtered), int(fs*20)))
        mask = (freqs >= .1) & (freqs <= .5)
        if not np.any(mask):
            return Measurement(unit="breaths/min", status="SIGNAL_UNAVAILABLE", quality="UNAVAILABLE", method="chest_roi_motion_proxy")
        p = power[mask]
        idx = int(np.argmax(p))
        ratio = float(p[idx] / (np.median(p)+1e-12))
        return Measurement(value=round(float(freqs[mask][idx]*60), 1), unit="breaths/min",
                           status="ESTIMATE_ONLY", quality="RESEARCH_WEAK" if ratio < 3 else "RESEARCH_SIGNAL",
                           method="chest_roi_intensity_proxy")
