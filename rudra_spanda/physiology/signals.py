"""Experimental rPPG and chest-motion signal processing; not medical measurements."""
from collections import deque
import numpy as np
from scipy.signal import butter, detrend, welch, sosfiltfilt
from ..models import Measurement


class SignalEngine:
    def __init__(self, window_seconds=18):
        self.window_seconds = float(window_seconds)
        self.face = deque(maxlen=2400)   # monotonic time, R, G, B, intensity
        self.chest = deque(maxlen=2400)

    @staticmethod
    def _roi_mean(roi):
        if roi is None or roi.size == 0:
            return None
        return np.mean(roi.reshape(-1, roi.shape[-1]), axis=0).astype(float)

    def add_face(self, timestamp, roi):
        v = self._roi_mean(roi)
        if v is not None:
            self.face.append((float(timestamp), float(v[2]), float(v[1]),
                              float(v[0]), float(np.mean(v))))

    def add_chest(self, timestamp, roi):
        v = self._roi_mean(roi)
        if v is not None:
            self.chest.append((float(timestamp), float(np.mean(v))))

    @staticmethod
    def _uniform(values, min_fs=8.0, max_gap=0.35):
        a = np.asarray(values, dtype=float)
        if len(a) < 2:
            return None, None, {"sample_rate_hz": 0.0, "max_gap_s": None}
        t = a[:, 0]
        dt = np.diff(t)
        if np.any(dt <= 0):
            return None, None, {"sample_rate_hz": 0.0, "max_gap_s": None}
        median_dt = float(np.median(dt))
        fs = 1.0 / median_dt
        max_dt = float(np.max(dt))
        stats = {"sample_rate_hz": round(fs, 2), "max_gap_s": round(max_dt, 3)}
        if fs < min_fs or max_dt > max_gap:
            return None, None, stats
        grid = np.arange(t[0], t[-1], median_dt)
        if len(grid) < 2:
            return None, None, stats
        out = np.column_stack([np.interp(grid, t, a[:, c])
                               for c in range(1, a.shape[1])])
        return grid, out, stats

    def diagnostics(self):
        if len(self.face) < 2:
            return {"face_samples": len(self.face), "face_sample_rate_hz": 0.0,
                    "face_window_s": 0.0}
        data = np.asarray(self.face, dtype=float)
        span = max(0.0, float(data[-1, 0] - data[0, 0]))
        fs = 1.0 / float(np.median(np.diff(data[:, 0]))) if span > 0 else 0.0
        return {"face_samples": len(self.face), "face_sample_rate_hz": round(fs, 2),
                "face_window_s": round(span, 1)}

    def heart_rate(self, mode="rgb"):
        method = f"{mode}_rppg_pos"
        if len(self.face) < 80:
            return Measurement(unit="bpm", status="COLLECTING",
                quality="INSUFFICIENT_DATA", method=method,
                details={**self.diagnostics(), "required_samples": 80})
        data = list(self.face)[-max(80, int(self.window_seconds * 35)):]
        grid, x, stats = self._uniform([[r[0], *r[1:]] for r in data])
        diag = {**self.diagnostics(), **stats}
        if grid is None:
            return Measurement(unit="bpm", status="LOW_FRAME_RATE",
                quality="UNAVAILABLE", method=method, details=diag)
        span = float(grid[-1] - grid[0])
        if span < 10.0:
            return Measurement(unit="bpm", status="COLLECTING",
                quality="INSUFFICIENT_WINDOW", method=method,
                details={**diag, "window_required_s": 10.0})
        fs = 1.0 / float(np.median(np.diff(grid)))
        try:
            if mode == "rgb":
                rgb = x[:, :3]
                rgb = rgb / (np.mean(rgb, axis=0, keepdims=True) + 1e-8) - 1.0
                win = max(8, int(round(1.6 * fs)))
                pulse = np.zeros(len(rgb), dtype=float)
                weights = np.zeros(len(rgb), dtype=float)
                step = max(1, win // 2)
                for start in range(0, len(rgb) - win + 1, step):
                    block = rgb[start:start + win]
                    s1 = block[:, 1] - block[:, 2]
                    s2 = block[:, 1] + block[:, 2] - 2.0 * block[:, 0]
                    alpha = np.std(s1) / (np.std(s2) + 1e-8)
                    segment = s1 + alpha * s2
                    segment -= np.mean(segment)
                    pulse[start:start + win] += segment
                    weights[start:start + win] += 1.0
                valid = weights > 0
                pulse[valid] /= weights[valid]
                pulse = detrend(pulse)
            else:
                pulse = detrend(x[:, 3])
            filtered = sosfiltfilt(butter(3, [0.7, 3.0], btype="bandpass",
                fs=fs, output="sos"), pulse)
            nperseg = min(len(filtered), max(64, int(round(fs * min(span, 15.0)))))
            freqs, power = welch(filtered, fs=fs, nperseg=nperseg,
                                 noverlap=nperseg // 2)
        except (ValueError, FloatingPointError):
            return Measurement(unit="bpm", status="FILTER_ERROR",
                quality="UNAVAILABLE", method=method, details=diag)
        mask = (freqs >= 0.7) & (freqs <= 3.0)
        if not np.any(mask):
            return Measurement(unit="bpm", status="SIGNAL_UNAVAILABLE",
                quality="UNAVAILABLE", method=method, details=diag)
        band_power = power[mask]
        peak_idx = int(np.argmax(band_power))
        peak_power = float(band_power[peak_idx])
        ratio = peak_power / (float(np.median(band_power)) + 1e-12)
        concentration = peak_power / (float(np.sum(band_power)) + 1e-12)
        bpm = float(freqs[mask][peak_idx] * 60.0)
        diag.update({"peak_to_median": round(ratio, 2),
                     "peak_concentration": round(concentration, 3),
                     "analysis_window_s": round(span, 1)})
        if ratio < 3.0 or concentration < 0.08:
            return Measurement(unit="bpm", status="LOW_SIGNAL_QUALITY",
                quality="POOR", method=method, details=diag)
        quality = "RESEARCH_STRONG" if ratio >= 8.0 and concentration >= 0.18 else "RESEARCH_WEAK"
        return Measurement(value=round(bpm, 1), unit="bpm",
            status="ESTIMATE_ONLY", quality=quality, method=method, details=diag)

    def respiratory_rate(self):
        if len(self.chest) < 120:
            return Measurement(unit="breaths/min", status="COLLECTING",
                quality="INSUFFICIENT_DATA", method="chest_roi_motion_proxy")
        grid, x, stats = self._uniform(list(self.chest), min_fs=2.0, max_gap=1.0)
        if grid is None or grid[-1] - grid[0] < 20:
            return Measurement(unit="breaths/min", status="COLLECTING",
                quality="INSUFFICIENT_WINDOW", method="chest_roi_motion_proxy",
                details=stats)
        fs = 1.0 / float(np.median(np.diff(grid)))
        try:
            filtered = sosfiltfilt(butter(3, [0.1, 0.5], btype="bandpass",
                fs=fs, output="sos"), detrend(x[:, 0]))
            freqs, power = welch(filtered, fs=fs,
                nperseg=min(len(filtered), max(32, int(fs * 20))))
        except ValueError:
            return Measurement(unit="breaths/min", status="FILTER_ERROR",
                quality="UNAVAILABLE", method="chest_roi_motion_proxy")
        mask = (freqs >= 0.1) & (freqs <= 0.5)
        if not np.any(mask):
            return Measurement(unit="breaths/min", status="SIGNAL_UNAVAILABLE",
                quality="UNAVAILABLE", method="chest_roi_motion_proxy")
        p = power[mask]
        idx = int(np.argmax(p))
        ratio = float(p[idx] / (np.median(p) + 1e-12))
        if ratio < 2.5:
            return Measurement(unit="breaths/min", status="LOW_SIGNAL_QUALITY",
                quality="POOR", method="chest_roi_motion_proxy")
        return Measurement(value=round(float(freqs[mask][idx] * 60), 1),
            unit="breaths/min", status="ESTIMATE_ONLY",
            quality="RESEARCH_WEAK" if ratio < 5 else "RESEARCH_SIGNAL",
            method="chest_roi_motion_proxy", details=stats)
