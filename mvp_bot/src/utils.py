import cv2, numpy as np

def iou(a,b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0, x2-x1); ih = max(0, y2-y1)
    inter = iw*ih
    if inter<=0: return 0.0
    areaA = (a[2]-a[0])*(a[3]-a[1])
    areaB = (b[2]-b[0])*(b[3]-b[1])
    return inter / (areaA + areaB - inter + 1e-6)

def load_roi_mask(path, shape):
    if not path: return None
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None: return None
    h,w = shape[:2]
    return cv2.resize(m, (w,h), interpolation=cv2.INTER_NEAREST)

def inside_roi(mask, bbox):
    if mask is None: return False
    x1,y1,x2,y2 = bbox
    cx = int((x1+x2)/2); cy = int((y1+y2)/2)
    h,w = mask.shape[:2]
    cx = max(0, min(w-1, cx)); cy = max(0, min(h-1, cy))
    return mask[cy, cx] > 127
