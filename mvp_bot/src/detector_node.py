import time
from typing import List
from .types import Detection

class DetectorNode:
    """
    Обгортувач над Ultralytics YOLO з фолбеком на фейкові детекції,
    щоб демо виглядало «живим» навіть без моделі.
    """
    def __init__(self, model_path: str, model_id: str, class_whitelist):
        self.model_id = model_id
        self.class_whitelist = set([c.lower() for c in class_whitelist])
        self.use_ultra = True
        try:
            from ultralytics import YOLO  # type: ignore
            self._YOLO = YOLO
            self.model = YOLO(model_path)
        except Exception as e:
            print("[detector] Ultralytics недоступний → фейкові детекції:", e)
            self.use_ultra = False
            self.model = None
        self._t_last_fake = 0.0

    def infer(self, frame, conf_thr: float) -> List[Detection]:
        h, w = frame.shape[:2]
        out: List[Detection] = []
        if self.use_ultra and self.model is not None:
            res = self.model.predict(frame, imgsz=max(w,h), conf=conf_thr, verbose=False)
            for r in res:
                names = getattr(r, "names", {})
                for b in r.boxes:
                    cls_idx = int(b.cls[0].item()) if hasattr(b, "cls") else -1
                    cls_name = (names.get(cls_idx, "") or "").lower()
                    if cls_name in self.class_whitelist:
                        x1,y1,x2,y2 = [int(v) for v in b.xyxy[0].tolist()]
                        conf = float(b.conf[0].item()) if hasattr(b, "conf") else 0.0
                        out.append(Detection(x1,y1,x2,y2, cls_name, conf))
            return out

        # ---- Фейк: прямокутник бовтається, щоб показати WARNING/ALERT/HUD ----
        t = time.time()
        if t - self._t_last_fake > 0.8:
            self._t_last_fake = t
            import math
            cx = int(w*0.5 + 120*math.sin(t*0.7))
            cy = int(h*0.5 + 60*math.cos(t*0.9))
            x1, y1, x2, y2 = cx-60, cy-35, cx+60, cy+35
            out.append(Detection(x1,y1,x2,y2, "backpack", 0.82))
        return out
