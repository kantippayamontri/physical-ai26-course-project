"""Capture the supplied Rerun viewer on an isolated 1400 × 900 X display."""
import os
from pathlib import Path
import subprocess
import sys
import time

from PIL import ImageGrab


if __name__ == "__main__":
    recording, output = map(Path, sys.argv[1:])
    if not recording.is_file():
        raise FileNotFoundError(recording)
    viewer = subprocess.Popen(["rerun", str(recording), "--bind", "127.0.0.1",
                               "--window-size", "1400x900", "--hide-welcome-screen"])
    try:
        # The recorded episode lasts ten seconds. Let playback finish and startup notices clear.
        time.sleep(15)
        if viewer.poll() is not None:
            raise RuntimeError(f"Rerun exited early with status {viewer.returncode}")
        picture = ImageGrab.grab(xdisplay=os.environ["DISPLAY"])
        low, high = picture.convert("L").getextrema()
        assert picture.size == (1400, 900) and low < high
        picture.save(output)
    finally:
        viewer.terminate()
        viewer.wait(timeout=10)
