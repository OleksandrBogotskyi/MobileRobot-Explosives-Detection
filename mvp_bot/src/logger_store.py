import os, csv, time, zipfile
from collections import deque

class EventLog:
    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        self.lines = deque(maxlen=8)
        os.makedirs(run_dir, exist_ok=True)
        self.csv_path = os.path.join(run_dir, "events.csv")
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f); wr.writerow(["ts","state","msg"])

    def push(self, state: str, msg: str):
        ts = time.strftime("%H:%M:%S")
        self.lines.appendleft(f"{ts} [{state}] {msg}")
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ts, state, msg])

    def snap_alert(self, frame):
        path = os.path.join(self.run_dir, f"alert_{int(time.time())}.png")
        import cv2
        cv2.imwrite(path, frame)

def make_run_dir(out_root: str, profile_id: str) -> str:
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_root, f"{profile_id}_{ts}")
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "profile.txt"), "w", encoding="utf-8") as f:
        f.write(f"profile_id={profile_id}\n")
    return path

def export_zip(run_dir: str) -> str:
    zip_path = os.path.join(run_dir, "export.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in os.listdir(run_dir):
            if fn.endswith((".png",".csv",".txt")) and fn != "export.zip":
                z.write(os.path.join(run_dir, fn), arcname=fn)
    return zip_path
