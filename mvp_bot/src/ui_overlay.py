import cv2, numpy as np, time
from typing import List, Deque
from collections import deque
from .types import Detection, SafetyState

def load_roi_mask(path, target_wh):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"ROI mask not found: {path}")
    h,w = mask.shape[:2]
    tw,th = target_wh
    if (w,h)!=(tw,th):
        mask = cv2.resize(mask, (tw,th), interpolation=cv2.INTER_NEAREST)
    return mask

def in_roi(mask, x, y) -> bool:
    y = np.clip(y, 0, mask.shape[0]-1)
    x = np.clip(x, 0, mask.shape[1]-1)
    return mask[y, x] > 127

def overlay_mask(img, mask, color=(0,255,0), alpha=0.22):
    overlay = img.copy()
    color_mask = np.zeros_like(img)
    color_mask[mask>127] = color
    overlay = cv2.addWeighted(color_mask, alpha, overlay, 1.0, 0)
    return overlay

def put_box(vis, det, tid, in_roi_flag, progress, show_label=True):
    x1,y1,x2,y2 = det.x1, det.y1, det.x2, det.y2
    cv2.rectangle(vis, (x1,y1), (x2,y2), (255,170,30), 2)
    cx,cy = det.center
    cv2.circle(vis, (cx,cy), 4, (0,0,255) if in_roi_flag else (0,255,0), -1)

    if show_label:
        label = f"ID#{tid} {det.cls} {det.conf:.2f}"
        _put(vis, label, (x1, max(20, y1-6)))

    # смужка персистентності
    p = int(max(0,min(1,progress)) * (x2-x1))
    cv2.rectangle(vis, (x1, y2+6), (x1+p, y2+12), (0,0,255) if progress>=1 else (0,165,255), -1)


def _put(img, text, org, scale=0.5, fg=(255,255,255), bg=(30,30,30)):
    (w,h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x,y = org
    cv2.rectangle(img, (x-4, y-h-6), (x+w+4, y+4), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)

def top_bar(width, state: SafetyState, profile_id: str, model_id: str, fps: float, lat_p95: float):
    bar = np.zeros((36, width, 3), dtype=np.uint8)
    color = {SafetyState.NORMAL:(70,160,70), SafetyState.WARNING:(30,170,255), SafetyState.ALERT:(0,0,255)}[state]
    cv2.rectangle(bar, (0,0), (width,36), color, -1)
    _put(bar, f"profile: {profile_id}", (10,24), bg=(0,0,0))
    _put(bar, f"model: {model_id}", (210,24), bg=(0,0,0))
    _put(bar, f"FPS~{fps:.1f}  lat p95~{lat_p95:.0f} ms", (460,24), bg=(0,0,0))
    return bar

def draw_event_log(vis, lines: Deque[str]):
    x0 = vis.shape[1]-360; y0 = 50
    cv2.rectangle(vis, (x0-12, y0-18), (vis.shape[1]-8, y0+200), (0,0,0), -1)
    _put(vis, "EVENT LOG", (x0, y0), bg=(0,0,0))
    y = y0+24
    for line in lines:
        _put(vis, line, (x0, y), scale=0.5); y += 18

def draw_hints(vis):
    _put(vis, "[A] ACK  [P] Profile  [E] Export  [ [ ] conf  [ - = ] alert_s  [Q] Quit",
         (10, vis.shape[0]-10), scale=0.5, bg=(0,0,0))
