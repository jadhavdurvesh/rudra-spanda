from pathlib import Path
from urllib.request import urlretrieve
url="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
dest=Path("models/pose_landmarker_lite.task")
dest.parent.mkdir(parents=True,exist_ok=True)
if dest.exists():
    print(f"Already exists: {dest}")
else:
    print(f"Downloading pose model from {url}")
    urlretrieve(url,dest)
    print(f"Saved: {dest} ({dest.stat().st_size:,} bytes)")
