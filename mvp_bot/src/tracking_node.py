import math, time
from typing import List, Tuple, Dict
from .types import Detection, Track

class SimpleTracker:
    """
    Дуже легкий nearest-center трекер із TTL та накопиченням roi_time.
    """
    def __init__(self, ttl: float = 0.9):
        self.ttl = ttl
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}

    def update(self, dets: List[Detection], in_roi_flags: List[bool], dt: float) -> List[int]:
        now = time.time()
        # прибираємо старі
        for tid in list(self.tracks.keys()):
            if now - self.tracks[tid].last_ts > self.ttl:
                del self.tracks[tid]

        ids: List[int] = [-1]*len(dets)

        # спробуємо прив'язати по найближчому центру
        for i, d in enumerate(dets):
            cx, cy = d.center
            best_tid, best_d = None, 1e9
            for tid, tr in self.tracks.items():
                dist = math.hypot(cx - tr.cx, cy - tr.cy)
                if dist < best_d:
                    best_d, best_tid = dist, tid
            if best_d < 60:   # поріг асоціації
                tr = self.tracks[best_tid]
                tr.cx, tr.cy = cx, cy
                tr.last_ts = now
                tr.roi_time = (tr.roi_time + dt) if in_roi_flags[i] else max(0.0, tr.roi_time - dt*0.5)
                ids[i] = best_tid

        # нові треки
        for i, d in enumerate(dets):
            if ids[i] != -1: continue
            cx, cy = d.center
            tid = self.next_id; self.next_id += 1
            self.tracks[tid] = Track(tid, cx, cy, now, (0.0 if not in_roi_flags[i] else dt))
            ids[i] = tid

        return ids
