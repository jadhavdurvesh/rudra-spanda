# RUDRA SPANDA — Phone Camera Edition

This is a **SPANDA-only** project. It reuses the phone browser/WebSocket camera transport pattern from Robot Vision, but does not copy or run Robot Vision's mapping, navigation, `VisionSession`, map windows, or 3D visualizer.

## What is included
- SPANDA Phase 3 physiology and telemetry baseline.
- Phone browser page using `getUserMedia()` and WebSocket JPEG frames.
- HTTPS local certificate and LAN IP announcement.
- SPANDA-only `phone_server.py` receiver.
- RGB rPPG estimate, experimental chest movement respiratory proxy, posture/fall-event heuristic using MediaPipe Tasks.
- Monitoring page at port 8080 and JSON status endpoint.
- Latest-frame queue of size one: stale frames are discarded rather than accumulating latency.

## Install (Windows / PowerShell)
Use the Python interpreter you have already tested (Python 3.14.6):
```powershell
python -m pip install -r requirements.txt
python tools/download_pose_model.py
```
If MediaPipe Tasks cannot initialise on the installed Python build, run without pose while testing the camera and face pipeline:
```powershell
python phone_server.py --no-pose
```

## Run
```powershell
python phone_server.py
```
The terminal prints:
- `Phone URL: https://<laptop-LAN-IP>:8443/`
- `SPANDA monitor: http://<laptop-LAN-IP>:8080/`

Open the HTTPS phone URL on the Android phone connected to the same Wi-Fi. Accept the self-signed certificate warning, tap **START CAMERA**, and grant browser camera permission. The laptop monitor shows the processed frame and latest assessment.

The HTTPS certificate is self-signed and intended only for a trusted private LAN test. Do not expose these ports to the public internet.

## Options
```powershell
python phone_server.py --mode rgb
python phone_server.py --mode nir
python phone_server.py --no-pose
python phone_server.py --port 8443 --monitor-port 8080
```
NIR mode is only meaningful when the camera is actually receiving NIR illumination; the current phone camera page does not control an IR illuminator.

## Data
`runs/spanda_assessments.jsonl` stores one record per second. `/status` returns the latest assessment and frame counters.

## Important limitations
- This is a research prototype, not a medical device or validated rescue triage system.
- rPPG is sensitive to movement, lighting, auto exposure, compression and frame timing.
- The current face detector uses a Haar cascade and selects the largest face.
- Posture and fall-event detection are heuristics, not validated fall detection.
- Respiratory rate is a chest-ROI intensity/motion proxy and requires validation.
- `UNAVAILABLE` means no reliable measurement; it never means no pulse, no breathing or death.
- This package does not modify the original Robot Vision project.
