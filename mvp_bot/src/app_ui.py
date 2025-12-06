# mvp_bot/src/app_ui.py

# --- FIX імпортів для запуску через `streamlit run mvp_bot/src/app_ui.py` ---
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# --- пакетні імпорти з твого коду ---
from mvp_bot.src.types import SafetyState
from mvp_bot.src.detector_node import DetectorNode
from mvp_bot.src.tracking_node import SimpleTracker
from mvp_bot.src.safety_supervisor import SafetyFSM
from mvp_bot.src.ui_overlay import (
    load_roi_mask, overlay_mask, in_roi, put_box, top_bar
)
from mvp_bot.src.logger_store import EventLog, make_run_dir, export_zip

# --- сторонні ---
import time, cv2, yaml, numpy as np, streamlit as st
from collections import deque
import psutil, pandas as pd
from PIL import Image
from streamlit_drawable_canvas import st_canvas

# ====== стилі ======
def css():
    st.markdown("""
    <style>
      [data-testid="stHeader"] { background: transparent; }
      .state-chip { padding:6px 12px; border-radius:18px; font-weight:700; display:inline-block; letter-spacing:.2px; }
      .state-NORMAL { background: linear-gradient(135deg,#16a34a,#22c55e); color:white; }
      .state-WARNING { background: linear-gradient(135deg,#f59e0b,#fbbf24); color:#111; }
      .state-ALERT { background: linear-gradient(135deg,#ef4444,#dc2626); color:white; }
      .glass { background: rgba(17, 24, 39, 0.55); border: 1px solid rgba(148,163,184,.2); box-shadow: 0 8px 24px rgba(0,0,0,.35); border-radius: 14px; padding: 10px 12px; }
      .metric { font-size:14px; opacity:0.9; }
      .log-box { background: rgba(16,16,20,.7); border:1px solid #333; border-radius:12px; padding:10px 12px; max-height:260px; overflow:auto; }
      .log-line { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size:12px; margin:0; }
      .hint { font-size:12px; opacity:0.7; }
      .stButton>button, .stDownloadButton>button { background: #1f2937; color:#fff; border:1px solid #374151; border-radius:10px; }
      .stSlider > div[data-baseweb="slider"] { padding-top: 8px; }
      .thumb { border:1px solid #374151; border-radius:8px; }
    </style>
    """, unsafe_allow_html=True)

st.set_page_config(page_title="MVP Bot — Safety Demo", layout="wide")
css()

# ====== допоміжні ======
def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def parse_source(spec: str):
    if spec.startswith("cam:"):
        return cv2.VideoCapture(int(spec.split(":",1)[1]))
    elif spec.startswith("video:"):
        return cv2.VideoCapture(spec.split(":",1)[1])
    return cv2.VideoCapture(0)

def list_runs(out_root: str):
    d = os.path.abspath(out_root)
    if not os.path.isdir(d): return []
    runs = [os.path.join(d, x) for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))]
    runs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return runs

def read_events_csv(run_dir: str):
    csv_path = os.path.join(run_dir, "events.csv")
    if os.path.exists(csv_path):
        try:
            return pd.read_csv(csv_path)
        except Exception:
            return pd.DataFrame(columns=["ts","state","msg"])
    return pd.DataFrame(columns=["ts","state","msg"])

def list_alert_images(run_dir: str):
    imgs = [fn for fn in os.listdir(run_dir) if fn.lower().endswith(".png") and fn.startswith("alert_")]
    imgs.sort()
    return [os.path.join(run_dir, fn) for fn in imgs]

# ====== session_state ======
if "running" not in st.session_state: st.session_state.running = False
if "last_export_path" not in st.session_state: st.session_state.last_export_path = ""
if "last_export_name" not in st.session_state: st.session_state.last_export_name = ""
if "_ack" not in st.session_state: st.session_state._ack = False
if "_export" not in st.session_state: st.session_state._export = False
if "metrics" not in st.session_state:
    st.session_state.metrics = {"t": [], "fps": [], "lat": []}

# ====== конфіг ======
cfg_path = os.path.join(os.path.dirname(__file__), "config.yaml")
cfg = load_config(cfg_path)

# ====== сайдбар ======
st.sidebar.subheader("📹 Джерело")
src_choice = st.sidebar.selectbox("Відео/камера", ["cam:0","video:samples/demo.mp4"], index=0)
cfg["input"]["source"] = src_choice

st.sidebar.subheader("📁 Профілі")
profile_keys = [k for k in cfg["profiles"].keys() if k!="active"]
active_key = st.sidebar.selectbox("Активний профіль", profile_keys, index=0)
cfg["profiles"]["active"] = active_key
prof_cfg = cfg["profiles"][active_key]

st.sidebar.subheader("🎚️ Пороги")
conf_thr = st.sidebar.slider("Поріг довіри (conf)", 0.10, 0.80, float(prof_cfg["conf_threshold"]), 0.01)
warn_s   = st.sidebar.slider("Час WARNING, c", 0.3, 2.5, float(prof_cfg["warn_persist_s"]), 0.1)
alert_s  = st.sidebar.slider("Час ALERT, c", 0.6, 3.0, float(prof_cfg["alert_persist_s"]), 0.1)

st.sidebar.subheader("Модель")
model_id   = cfg["model"]["id"]
model_path = cfg["model"]["path"]
class_whitelist = cfg.get("class_whitelist", [])


st.sidebar.subheader("🎛️ Вигляд HUD")
show_top_bar = st.sidebar.checkbox("Показувати верхню панель", value=False)
show_labels  = st.sidebar.checkbox("Підписи на боксах (ID/клас/довіра)", value=True)
blink_warning = st.sidebar.checkbox("Миготливий бордер у WARNING", value=True)
beep_alert = st.sidebar.checkbox("Звук при ALERT (може блокуватись браузером)", value=False)
show_meta = st.sidebar.checkbox("Показувати метадані праворуч", value=False)
show_zoom = st.sidebar.checkbox("Показувати Zoom цілі (праворуч)", value=True)
zoom_scale = st.sidebar.slider("Масштаб Zoom", 1.5, 3.5, 2.0, 0.1)


def save_config(cfg, path):
    import yaml
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

if st.sidebar.button("💾 Зберегти профіль і пороги до config.yaml"):
    cfg["profiles"]["active"] = active_key
    cfg["profiles"][active_key]["conf_threshold"] = float(conf_thr)
    cfg["profiles"][active_key]["warn_persist_s"] = float(warn_s)
    cfg["profiles"][active_key]["alert_persist_s"] = float(alert_s)
    save_config(cfg, cfg_path)
    st.sidebar.success("Параметри збережено у config.yaml")

# ====== шапка ======
colL, colR = st.columns([3, 2])
with colL:
    st.title("MVP Bot — Safety Demo (Web UI)")
    start_stop = st.toggle("Запустити відео", value=st.session_state.running, key="run_toggle")
with colR:
    st.write(""); st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("ACK (зняти ALERT)"): st.session_state._ack = True
    with c2:
        if st.button("Export ZIP"): st.session_state._export = True
    with c3:
        if st.session_state.last_export_path and os.path.isfile(st.session_state.last_export_path):
            with open(st.session_state.last_export_path, "rb") as f:
                st.download_button(
                    "Завантажити останній ZIP",
                    data=f.read(),
                    file_name=st.session_state.last_export_name or "export.zip",
                    mime="application/zip",
                    key="dl_zip_top"
        )
        else:
            st.button("Завантажити останній ZIP", disabled=True, key="dl_zip_top_disabled")


# кнопка RUN/STOP
if start_stop and not st.session_state.running:
    st.session_state.running = True
if (not start_stop) and st.session_state.running:
    st.session_state.running = False
    st.session_state._ack = False
    st.session_state._export = False

# ====== вкладки ======
tab_live, tab_evidence, tab_analytics, tab_health, tab_roi = st.tabs(
    ["🎥 Live", "🗂️ Evidence", "📈 Analytics", "🛠️ Health", "✏️ ROI Editor"]
)

# ---------- LIVE ----------
with tab_live:
    vcol, rcol = st.columns([3,2])
    video_box = vcol.empty()
    vcol.markdown('<div class="hint glass">Підказки: ACK — зняти лач ALERT; профілі/пороги — у сайдбарі. Знімки при ALERT зберігаються автоматично.</div>', unsafe_allow_html=True)

    state_box = rcol.container()
    log_container = rcol.container()

    if st.session_state.running:
        cap = parse_source(cfg["input"]["source"])
        if not cap.isOpened():
            st.error("Не вдалося відкрити джерело відео"); st.stop()

        ok, frame0 = cap.read()
        if not ok:
            st.error("Не вдалося отримати перший кадр"); st.stop()

        H0, W0 = frame0.shape[:2]
        roi_mask = load_roi_mask(os.path.join(os.path.dirname(__file__), "..", prof_cfg["roi_mask"]), (W0,H0))

        run_dir = make_run_dir(os.path.join(os.path.dirname(__file__), "..", cfg["out_dir"]), prof_cfg["profile_id"])
        with open(os.path.join(run_dir, "profile.txt"), "a", encoding="utf-8") as f:
            f.write(f"model_id={model_id}\n")

        logger = EventLog(run_dir)
        fsm = SafetyFSM()
        trk = SimpleTracker(ttl=0.9)
        det = DetectorNode(model_path, model_id, class_whitelist)

        fps_hist = deque(maxlen=60)
        lat_hist = deque(maxlen=120)
        last_ts = time.time()

        while st.session_state.running:
            t0 = time.time()
            ok, frame = cap.read()
            if not ok: break

            # маска під розмір
            if (roi_mask.shape[0] != frame.shape[0]) or (roi_mask.shape[1] != frame.shape[1]):
                roi_mask = load_roi_mask(os.path.join(os.path.dirname(__file__), "..", prof_cfg["roi_mask"]),
                                         (frame.shape[1],frame.shape[0]))

            # інференс
            dets = det.infer(frame, conf_thr)
            in_flags = [in_roi(roi_mask, *d.center) for d in dets]

            # трекінг/персистентність
            now = time.time(); dt = max(1e-3, now - last_ts); last_ts = now
            ids = trk.update(dets, in_flags, dt)

            any_warn  = any(trk.tracks[tid].roi_time > (warn_s*0.5) for tid in trk.tracks)
            any_alert = any(trk.tracks[tid].roi_time >= alert_s for tid in trk.tracks)

            changed = fsm.step(any_warn, any_alert)
            if changed:
                logger.push(fsm.state.value, f"state→{fsm.state.value}")
                if fsm.state is SafetyState.ALERT:
                    logger.snap_alert(frame)
                    # легкі сповіщення
                if fsm.state.value == "WARNING":
                    st.toast("⚠️ WARNING: об'єкт у критичній зоні", icon="⚠️")
                elif fsm.state.value == "ALERT":
                    st.toast("🛑 ALERT: підтверджена загроза в ROI", icon="🛑")

                if beep_alert and fsm.state is SafetyState.ALERT:
                    st.markdown(
                        """<audio autoplay>
                            <source src="data:audio/wav;base64,UklGRkQAAABXQVZFZm10IBAAAAABAAEAESsAACJWAAACABAAZGF0YQAAAAA=" type="audio/wav">
                        </audio>""",
                        unsafe_allow_html=True
                    )

            # overlay
            vis = overlay_mask(frame.copy(), roi_mask, color=(0,255,0), alpha=0.22)
            for i, d in enumerate(dets):
                tid = ids[i]
                progress = min(1.0, trk.tracks[tid].roi_time / max(1e-6, alert_s)) if tid in trk.tracks else 0.0
                put_box(vis, d, tid, in_flags[i], progress, show_label=show_labels)


            # метрики
            latency_ms = (time.time()-t0)*1000.0
            lat_hist.append(latency_ms)
            fps_hist.append(1.0 / max(1e-3, latency_ms/1000.0))
            st.session_state.metrics["t"].append(time.time())
            st.session_state.metrics["fps"].append(float(np.mean(fps_hist)))
            st.session_state.metrics["lat"].append(float(np.percentile(lat_hist,95)))
            # ротація історії
            if len(st.session_state.metrics["t"]) > 600:
                for k in ("t","fps","lat"):
                    st.session_state.metrics[k] = st.session_state.metrics[k][-600:]

            if show_top_bar:
                bar = top_bar(vis.shape[1], fsm.state, prof_cfg["profile_id"], model_id,
                            float(np.mean(fps_hist)), float(np.percentile(lat_hist,95)))
                vis = np.vstack([bar, vis])

            # кольоровий бордер по краях при WARNING/ALERT
            if fsm.state.value in ("WARNING","ALERT"):
                color = (30,170,255) if fsm.state.value=="WARNING" else (0,0,255)
                thickness = 12
                draw_now = True
                if fsm.state.value=="WARNING" and blink_warning:
                    # миготіння ~2 Гц
                    draw_now = (int(time.time()*2) % 2) == 0
                if draw_now:
                    h, w = vis.shape[:2]
                    top_offset = 36 if show_top_bar else 0  # якщо панель зверху є — відступ
                    cv2.rectangle(vis, (6, 6 + top_offset), (w-6, h-6), color, thickness)

            # відео
            video_box.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")

            # правий стовпець
            with state_box:
                if show_meta:
                    st.markdown(f'<div class="glass metric">Модель: <b>{model_id}</b> · Профіль: <b>{prof_cfg["profile_id"]}</b></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="metric">FPS ~ {np.mean(fps_hist):.1f} · Lat p95 ~ {np.percentile(lat_hist,95):.0f} ms</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="state-chip state-{fsm.state.value}">{fsm.state.value}</div>', unsafe_allow_html=True)


            # лог
            with log_container:
                html = '<div class="log-box">' + "".join([f'<p class="log-line">{line}</p>' for line in logger.lines]) + '</div>'
                st.markdown(html, unsafe_allow_html=True)

            # дії
            if st.session_state._ack:
                fsm.ack(); logger.push("NORMAL","ack by operator")
                st.session_state._ack = False
            if st.session_state._export:
                zp = export_zip(run_dir)
                logger.push("INFO", f"export→{os.path.basename(zp)}")
                st.session_state.last_export_path = zp
                st.session_state.last_export_name = os.path.basename(zp)
                st.session_state._export = False

            time.sleep(0.001)

        cap.release()

    else:
        st.info("Увімкни перемикач «Запустити відео» у верхньому рядку, обери профіль і пороги в сайдбарі.")

# ---------- EVIDENCE ----------
with tab_evidence:
    st.subheader("Докази та журнали")
    out_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", cfg["out_dir"]))
    runs = list_runs(out_root)
    if not runs:
        st.warning("Немає жодного прогона. Увімкни Live та згенеруй події.")
    else:
        nice = [os.path.basename(p) for p in runs]
        sel = st.selectbox("Оберіть сесію", nice, index=0)
        run_dir = runs[nice.index(sel)]

        # профіль/модель
        profile_txt = os.path.join(run_dir, "profile.txt")
        if os.path.exists(profile_txt):
            st.code(open(profile_txt, "r", encoding="utf-8").read(), language="ini")

        # таблиця подій
        st.markdown("**Журнал подій (events.csv)**")
        df = read_events_csv(run_dir)
        st.dataframe(df, hide_index=True, width="stretch")

        # скріни ALERT
        st.markdown("**Скріншоти ALERT**")
        imgs = list_alert_images(run_dir)
        if imgs:
            cols = st.columns(3)
            for i, path in enumerate(imgs):
                with cols[i % 3]:
                    st.image(path, caption=os.path.basename(path), width="stretch")
        else:
            st.info("Скрінів поки немає.")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Створити export.zip для цієї сесії"):
                zp = export_zip(run_dir)
                st.session_state.last_export_path = zp
                st.session_state.last_export_name = os.path.basename(zp)
                st.success(f"Готово: {os.path.basename(zp)}")
        with c2:
            if st.session_state.last_export_path and os.path.isfile(st.session_state.last_export_path):
                with open(st.session_state.last_export_path, "rb") as f:
                     st.download_button(
                        "Завантажити останній ZIP",
                        data=f.read(),
                        file_name=st.session_state.last_export_name,
                        mime="application/zip",
                        key="dl_zip_evidence"
        )
            else:
                st.button("Завантажити останній ZIP", disabled=True, key="dl_zip_ev_disabled")

    st.markdown("---")
    st.subheader("Profile Manager")

    new_name = st.text_input("Створити копію активного профілю як…", "")
    if st.button("Клонувати профіль"):
        if new_name.strip():
            if new_name in cfg["profiles"]:
                st.error("Профіль із таким іменем уже існує.")
            else:
                cfg["profiles"][new_name] = dict(cfg["profiles"][active_key])
                save_config(cfg, cfg_path)
                st.success(f"Профіль '{new_name}' додано. Обери його в сайдбарі (список оновиться після перезавантаження).")
        else:
            st.warning("Вкажи коректне ім’я профілю.")



# ---------- ANALYTICS ----------
with tab_analytics:
    st.subheader("Онлайнова телеметрія (під час Live)")
    m = st.session_state.metrics
    if len(m["t"]) < 5:
        st.info("Увімкни Live, щоб накопичити дані.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.line_chart({"FPS": m["fps"]})
        with c2:
            st.line_chart({"lat p95 ms": m["lat"]})

# ---------- HEALTH ----------
with tab_health:
    st.subheader("Стан системи")
    c1, c2, c3 = st.columns(3)
    with c1:
        cpu = psutil.cpu_percent(interval=0.2)
        st.metric("CPU", f"{cpu:.0f}%")
        st.progress(min(100,int(cpu)))
    with c2:
        mem = psutil.virtual_memory().percent
        st.metric("RAM", f"{mem:.0f}%")
        st.progress(min(100,int(mem)))
    with c3:
        # фейковий акумулятор робота — просто для візуалу
        batt = 73
        st.metric("Battery (UGV)", f"{batt}%")
        st.progress(batt)

# ---------- ROI EDITOR ----------
# ---------- ROI EDITOR ----------
# ---------- ROI EDITOR ----------
with tab_roi:
    st.subheader("Редактор ROI-маски")
    st.write("Білим пензлем малюй критичну зону (ROI). Чорний — фон. Збережеться у `assets/roi_mask.png`.")

    mask_path = os.path.join(os.path.dirname(__file__), "..", "assets", "roi_mask.png")

    # Розмір канвасу за наявною маскою, інакше 640x480
    base_w, base_h = 640, 480
    try:
        if os.path.exists(mask_path):
            _mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if _mask_img is not None:
                base_h, base_w = _mask_img.shape[:2]
    except Exception:
        pass

    if "roi_canvas_key" not in st.session_state:
        st.session_state.roi_canvas_key = 0

    left, right = st.columns([3,2])
    with left:
        brush = st.slider("Товщина пензля", 6, 48, 18, 2)
        from streamlit_drawable_canvas import st_canvas
        canvas = st_canvas(
            fill_color="rgba(255,255,255,0.7)",
            stroke_width=int(brush),
            stroke_color="#ffffff",
            background_color="#000000",
            update_streamlit=True,
            height=int(base_h),
            width=int(base_w),
            drawing_mode="freedraw",
            key=f"roi_canvas_{st.session_state.roi_canvas_key}"
        )

        invert = st.checkbox("Інвертувати (біле=фон, чорне=ROI)", value=False, key="roi_invert")

        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("💾 Зберегти маску ROI", key="roi_save_btn"):
                if canvas.image_data is not None:
                    import numpy as np
                    rgb = np.array(canvas.image_data)[...,:3].astype(np.uint8)  # HxWx3 (RGB)
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    # усе, що світліше за 200 — мазок пензля
                    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
                    if invert:
                        mask = 255 - mask
                    cv2.imwrite(mask_path, mask)
                    st.success(f"Збережено: {os.path.abspath(mask_path)}")
                else:
                    st.warning("Немає даних на канвасі.")
        with c2:
            if st.button("🗑️ Очистити", key="roi_reset_btn"):
                st.session_state.roi_canvas_key += 1
                st.rerun()
        with c3:
            st.caption("Пензель = білий (ROI). Фон = чорний.")

    with right:
        st.markdown("**Поточна маска (прев’ю)**")
        if os.path.exists(mask_path):
            st.image(mask_path, caption="assets/roi_mask.png", width="stretch")
        else:
            st.info("Намалюй зліва і натисни «Зберегти маску ROI».")
