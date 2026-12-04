# RUDRA SPANDA — Live Phone Camera Prototype

SPANDA is a standalone research subsystem. It uses its own phone-browser camera transport and does not import or run Robot Vision mapping, navigation, or 3D visualization.

## Current milestone
- Phone camera streams JPEG frames to the laptop over HTTPS + WebSocket.
- Face ROI samples use receive-side monotonic timestamps.
- Live rPPG uses a POS-style chrominance projection and a rolling analysis window.
- The pipeline reports measured sample rate, sample count, window duration, peak prominence and spectral concentration.
- The dashboard shows live BPM only when the pulse spectrum passes conservative quality gates.
- Camera receive/process FPS and dropped frames are visible.
- Posture/fall and chest-motion respiratory proxy remain experimental.

## Install and run
```powershell
python -m pip install -r requirements.txt
python tools/download_pose_model.py
python phone_server.py
```
If MediaPipe Tasks cannot initialise, test face/pulse processing without pose using `python phone_server.py --no-pose`.

Open the printed `https://<laptop-LAN-IP>:8443/` on the phone, accept the local certificate warning, and tap **START CAMERA**. Open `http://<laptop-LAN-IP>:8080/` on the laptop for the live dashboard. `/status` returns JSON and `/frame.jpg` returns the processed frame.

## Pulse signal requirements
The estimator needs a stable face ROI, roughly 8 Hz or better sampling, no long frame gaps, and at least 10 seconds of usable samples. A longer 15–18 second window improves frequency resolution. Browser capture and network throughput are measured rather than assumed. The displayed receive/process FPS helps locate bottlenecks.

`LOW_FRAME_RATE`, `COLLECTING`, and `LOW_SIGNAL_QUALITY` intentionally show no BPM. Do not interpret a missing estimate as no pulse.

## Safety
This is experimental rPPG, not a medical device and not validated for rescue triage. Camera estimates are sensitive to motion, lighting, compression, ROI quality, auto exposure and timing. Validate against a reference pulse oximeter/ECG in controlled tests. Posture/fall labels and breathing estimates are also research-only. Never infer death or absence of vital signs from an unavailable signal.
