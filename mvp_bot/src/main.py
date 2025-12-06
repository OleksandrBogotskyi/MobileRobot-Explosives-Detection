import os, cv2, time, yaml, numpy as np # type: ignore
from collections import deque
from typing import Tuple

from .types import SafetyState
from .detector_node import DetectorNode
from .tracking_node import SimpleTracker
from .safety_supervisor import SafetyFSM
from .ui_overlay import load_roi_mask, overlay_mask, in_roi, put_box, top_bar, draw_event_log, draw_hints
from .logger_store import EventLog, make_run_dir, export_zip

def parse_source(spec: str):
    if spec.startswith("cam:"):
        return cv2.VideoCapture(int(spec.split(":",1)[1]))
    elif spec.startswith("video:"):
        return cv2.VideoCapture(spec.split(":",1)[1])
    else:
        # за замовчуванням — камера 0
        return cv2.VideoCapture(0)

def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_config(os.path.join(os.path.dirname(__file__), "config.yaml"))

    model_path = cfg["model"]["path"]
    model_id   = cfg["model"]["id"]
    out_dir    = cfg["out_dir"]
    class_whitelist = cfg.get("class_whitelist", [])
    profiles   = cfg["profiles"]
    active_key = profiles["active"]
    prof_cfg   = profiles[active_key]

    cap = parse_source(cfg["input"]["source"])
    if not cap.isOpened():
        print("Не вдалося відкрити джерело відео"); return

    # зчитуємо перший кадр, щоб підмасштабувати маску
    ok, frame0 = cap.read()
    if not ok:
        print("Нема кадру на старті"); return
    H0, W0 = frame0.shape[:2]

    roi_mask = load_roi_mask(os.path.join(os.path.dirname(__file__), "..", prof_cfg["roi_mask"]), (W0,H0))

    conf_thr  = float(prof_cfg["conf_threshold"])
    warn_s    = float(prof_cfg["warn_persist_s"])
    alert_s   = float(prof_cfg["alert_persist_s"])
    profile_id= prof_cfg["profile_id"]

    run_dir = make_run_dir(os.path.join(os.path.dirname(__file__), "..", out_dir), profile_id)
    with open(os.path.join(run_dir, "profile.txt"), "a", encoding="utf-8") as f:
        f.write(f"model_id={model_id}\n")

    logger = EventLog(run_dir)
    fsm = SafetyFSM()
    tracker = SimpleTracker(ttl=0.9)
    detector = DetectorNode(model_path, model_id, class_whitelist)

    fps_hist = deque(maxlen=60)
    lat_hist = deque(maxlen=120)
    last_ts = time.time()

    print("[keys] A=ACK  P=profile  E=export  [ / ] conf  - / = alert_s  Q=quit")

    # підготуємо альтернативний профіль для перемикання
    alt_key = "lobby" if active_key=="corridor" else "corridor"

    while True:
        t0 = time.time()
        ok, frame = cap.read()
        if not ok: break

        # рескейл маски під поточний кадр, якщо раптом змінився розмір
        if frame.shape[0] != roi_mask.shape[0] or frame.shape[1] != roi_mask.shape[1]:
            from .ui_overlay import load_roi_mask as _load
            roi_mask = _load(os.path.join(os.path.dirname(__file__), "..", prof_cfg["roi_mask"]),
                             (frame.shape[1], frame.shape[0]))

        # --- детекції ---
        dets = detector.infer(frame, conf_thr)

        # --- флаги ROI для центрів ---
        in_flags = [in_roi(roi_mask, *d.center) for d in dets]

        # --- трекінг + персистентність ---
        now = time.time(); dt = max(1e-3, now - last_ts); last_ts = now
        ids = tracker.update(dets, in_flags, dt)

        # --- агрегуємо WARNING/ALERT ---
        any_warn = any(tracker.tracks[tid].roi_time > (warn_s*0.5) for tid in tracker.tracks)
        any_alert = any(tracker.tracks[tid].roi_time >= alert_s for tid in tracker.tracks)

        changed = fsm.step(any_warn, any_alert)
        if changed:
            logger.push(fsm.state.value, f"state→{fsm.state.value}")
            if fsm.state is SafetyState.ALERT:
                logger.snap_alert(frame)

        # --- візуалізація ---
        vis = overlay_mask(frame.copy(), roi_mask, color=(0,255,0), alpha=0.20)
        for i, d in enumerate(dets):
            tid = ids[i]
            progress = min(1.0, tracker.tracks[tid].roi_time / max(1e-6, alert_s)) if tid in tracker.tracks else 0.0
            from .ui_overlay import put_box as _pb
            _pb(vis, d, tid, in_flags[i], progress)

        # верхня панель
        latency_ms = (time.time()-t0)*1000.0
        lat_hist.append(latency_ms)
        fps_hist.append(1.0 / max(1e-3, latency_ms/1000.0))
        bar = top_bar(vis.shape[1], fsm.state, prof_cfg["profile_id"], model_id,
                      float(np.mean(fps_hist)), float(np.percentile(lat_hist,95)))
        vis = np.vstack([bar, vis])

        # журнал та підказки
        draw_event_log(vis, logger.lines)
        draw_hints(vis)

        cv2.imshow("mvp_bot — safety demo", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27): break
        elif key in (ord('a'), ord('A')):
            fsm.ack(); logger.push("NORMAL", "ack by operator")
        elif key in (ord('e'), ord('E')):
            zp = export_zip(run_dir); logger.push("INFO", f"export→{os.path.basename(zp)}")
        elif key == ord('['):
            conf_thr = max(0.10, round(conf_thr-0.02, 2)); logger.push("INFO", f"conf→{conf_thr:.2f}")
        elif key == ord(']'):
            conf_thr = min(0.80, round(conf_thr+0.02, 2)); logger.push("INFO", f"conf→{conf_thr:.2f}")
        elif key == ord('-'):
            alert_s = max(0.6, round(alert_s-0.1, 2)); logger.push("INFO", f"alert_s→{alert_s:.2f}s")
        elif key in (ord('='), ord('+')):
            alert_s = min(3.0, round(alert_s+0.1, 2)); logger.push("INFO", f"alert_s→{alert_s:.2f}s")
        elif key in (ord('p'), ord('P')):
            # перемикаємо профіль
            new_key = alt_key
            alt_key, active_key = active_key, new_key
            prof_cfg = cfg["profiles"][active_key]
            prof_path = os.path.join(os.path.dirname(__file__), "..", prof_cfg["roi_mask"])
            roi_mask = load_roi_mask(prof_path, (frame.shape[1], frame.shape[0]))
            conf_thr  = float(prof_cfg["conf_threshold"])
            warn_s    = float(prof_cfg["warn_persist_s"])
            alert_s   = float(prof_cfg["alert_persist_s"])
            profile_id= prof_cfg["profile_id"]
            logger.push("INFO", f"profile→{profile_id}")

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
