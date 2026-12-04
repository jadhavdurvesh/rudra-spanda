# Phase 3 milestone definition

## Objective
Build a laptop-hosted, single-camera prototype that evaluates physiological signal extraction and visual posture/movement observations from the same decoded frames.

## Exit criteria
- App launches on the HP Victus with its webcam.
- Face ROI and optional pose landmarks are visible and frame processing does not block the camera loop.
- RGB pulse pipeline collects timestamped samples and reports `COLLECTING`, `LOW_FRAME_RATE`, `ESTIMATE_ONLY`, or `SIGNAL_UNAVAILABLE` explicitly.
- Optional chest ROI breathing proxy only reports a research estimate when enough timestamped data exists.
- Posture labels and posture-transition events are logged, with false-positive/false-negative limitations documented.
- JSONL telemetry is generated and can be parsed by a downstream RUDRA Core adapter.
- Unit tests pass.

## Not an exit criterion
Medical accuracy, validated fall detection, validated SpO2, blood pressure, shock detection, unconsciousness detection, smoke penetration, or operational rescue triage. Those are not established by this prototype.

## Next phase after this milestone
- Replace Haar face detection with a stronger detector and implement track IDs.
- Associate each face track with a body/pose track.
- Add optical-flow motion rejection for rPPG and breathing ROIs.
- Add signal-quality metrics validated against reference data.
- Add asynchronous capture/processing queues and a stream adapter for the actual RUDRA camera.
- Identify the actual camera sensor and IR illuminator before RGB/NIR comparative tests.
