"""
app.py — Garbage AI System
Streamlit dashboard: live video feed with YOLO overlays,
status table, and one-click route optimization.

Launch:
    streamlit run src/app.py
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ── Add project root to path ───────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

DATA_DIR       = ROOT / "data" / "videos"
LOG_FILE       = ROOT / "status_log.csv"
LOCATIONS_FILE = ROOT / "data" / "locations.json"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Garbage AI System",
    page_icon="🗑️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');

  /* Hide Streamlit native toolbar (Deploy button / white top bar) */
  header[data-testid="stHeader"] { display: none !important; }
  #MainMenu { display: none !important; }
  footer { display: none !important; }
  .stDeployButton { display: none !important; }

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Dark background */
  .stApp { background: #0d1117; color: #e6edf3; }

  /* Header */
  .hero {
    background: linear-gradient(135deg, #1a3a2a 0%, #0d2818 50%, #0a1628 100%);
    border: 1px solid #238636;
    border-radius: 16px;
    padding: 28px 32px 20px;
    margin-bottom: 24px;
  }
  .hero h1 { margin: 0; font-size: 2.2rem; font-weight: 900;
              background: linear-gradient(90deg, #3fb950, #58d68d);
              -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  .hero p  { color: #8b949e; margin: 6px 0 0; font-size: 0.95rem; }

  /* Status cards */
  .metric-card {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 12px; padding: 18px 20px; text-align: center;
    transition: transform .2s, border-color .2s;
  }
  .metric-card:hover { transform: translateY(-3px); border-color: #3fb950; }
  .metric-val  { font-size: 2rem; font-weight: 700; }
  .metric-label{ font-size: 0.78rem; color: #8b949e; text-transform: uppercase; letter-spacing: .05em; }

  /* Table */
  .status-table { width: 100%; border-collapse: collapse; }
  .status-table th { background: #161b22; color: #8b949e; font-size:.75rem;
                     text-transform: uppercase; padding: 10px 14px; text-align:left; }
  .status-table td { padding: 10px 14px; border-top: 1px solid #21262d; font-size:.88rem; }
  .status-table tr:hover td { background: #161b22; }

  /* Badges */
  .badge { border-radius: 6px; padding: 3px 10px; font-size:.78rem; font-weight:600; }
  .badge-full    { background:#3d1c1c; color:#f85149; }
  .badge-partial { background:#3d2f0f; color:#f0883e; }
  .badge-empty   { background:#0f2d17; color:#3fb950; }

  /* Route box */
  .route-box {
    background: #161b22; border: 1px solid #238636;
    border-radius: 12px; padding: 20px 24px;
  }
  .route-stop { display:flex; align-items:center; gap:12px;
                padding: 8px 0; border-bottom: 1px solid #21262d; }
  .route-stop:last-child { border-bottom: none; }
  .route-num { background:#238636; color:#fff; border-radius:50%;
               width:28px; height:28px; display:flex; align-items:center;
               justify-content:center; font-weight:700; font-size:.8rem; flex-shrink:0; }

  /* Sidebar */
  section[data-testid="stSidebar"] { background: #0d1117; border-right: 1px solid #21262d; }
  .sidebar-title { font-size:1.1rem; font-weight:700; color:#3fb950; margin-bottom:12px; }

  /* Buttons */
  .stButton > button {
    background: linear-gradient(135deg, #238636, #196127) !important;
    color: #fff !important; border: none !important;
    border-radius: 8px !important; font-weight:600 !important;
    padding: 10px 24px !important; font-size:.9rem !important;
    transition: opacity .2s !important;
  }
  .stButton > button:hover { opacity:.85 !important; }

  div[data-testid="stProgress"] > div > div { background: #3fb950 !important; }
  .stSlider > div > div > div { background: #3fb950 !important; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
STATUS_EMOJI  = {"FULL": "🔴", "PARTIAL": "🟡", "EMPTY": "🟢"}
STATUS_CLASS  = {"FULL": "badge-full", "PARTIAL": "badge-partial", "EMPTY": "badge-empty"}
PRIORITY_MAP  = {
    "Immediate":          ("🚨", "#f85149"),
    "Scheduled_Tomorrow": ("📅", "#f0883e"),
    "Not_Required":       ("✅", "#3fb950"),
}


@st.cache_data(ttl=5)
def load_log() -> pd.DataFrame:
    if not LOG_FILE.exists():
        return pd.DataFrame(columns=["timestamp", "location", "fill_score",
                                     "bin_status", "collection_priority"])
    df = pd.read_csv(LOG_FILE)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    # Keep latest record per location
    return df.sort_values("timestamp").groupby("location").last().reset_index()


def video_files() -> list[Path]:
    return sorted(DATA_DIR.glob("*.mp4")) + sorted(DATA_DIR.glob("*.avi"))


def process_frame_yolo(frame: np.ndarray, model, conf_thresh: float) -> np.ndarray:
    results = model(frame, verbose=False, conf=conf_thresh)[0]
    return results.plot()


def fill_bar_html(score: float) -> str:
    if score >= 80:
        color = "#f85149"
    elif score >= 40:
        color = "#f0883e"
    else:
        color = "#3fb950"
    return (
        f'<div style="background:#21262d;border-radius:4px;height:8px;width:120px;overflow:hidden;">'
        f'<div style="background:{color};width:{score:.0f}%;height:100%;border-radius:4px;'
        f'transition:width .4s;"></div></div>'
        f'<span style="font-size:.75rem;color:#8b949e;margin-left:6px;">{score:.0f}%</span>'
    )


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-title">⚙️ Controls</div>', unsafe_allow_html=True)

    videos = video_files()
    if videos:
        selected_video = st.selectbox(
            "📹 Video Feed",
            videos,
            format_func=lambda p: p.name,
        )
    else:
        selected_video = None
        st.warning("No videos found in `data/videos/`.\nRun: `python src/detection.py --generate-video`")

    conf_thresh = st.slider("🎯 YOLO Confidence", 0.10, 0.90, 0.30, 0.05)
    playback_speed = st.select_slider(
        "▶️ Playback Speed", options=["0.5×", "1×", "2×", "Max"], value="1×"
    )
    speed_map = {"0.5×": 0.08, "1×": 0.04, "2×": 0.02, "Max": 0.001}
    frame_delay = speed_map[playback_speed]

    st.markdown("---")
    st.markdown("**📂 Quick Actions**")

    gen_video = st.button("🎬 Generate Test Video")
    run_detection = st.button("🔍 Run Detection")
    clear_log = st.button("🗑️ Clear Log")

    st.markdown("---")
    st.markdown(
        '<span style="color:#8b949e;font-size:.75rem;">Garbage AI System v1.0<br>'
        'Powered by YOLOv8 + Streamlit</span>',
        unsafe_allow_html=True,
    )


# ── Handle sidebar actions ─────────────────────────────────────────────────────
if gen_video:
    with st.spinner("Generating synthetic test video …"):
        # Import detection module lazily
        import importlib.util, subprocess
        det_path = str(ROOT / "backend" / "detection.py")
        result = __import__("subprocess").run(
            [sys.executable, det_path, "--generate-video"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            st.sidebar.success("✓ Synthetic video created!")
            st.rerun()
        else:
            st.sidebar.error(result.stderr[:300])

if run_detection and selected_video:
    with st.spinner("Running YOLOv8 detection …"):
        import subprocess
        det_path = str(ROOT / "backend" / "detection.py")
        result = subprocess.run(
            [sys.executable, det_path, "--video", str(selected_video)],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            st.sidebar.success("✓ Detection complete! Log updated.")
            st.cache_data.clear()
        else:
            st.sidebar.error(result.stderr[:400])

if clear_log and LOG_FILE.exists():
    LOG_FILE.unlink()
    st.cache_data.clear()
    st.sidebar.success("Log cleared.")
    st.rerun()


# ── Hero Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🗑️ Garbage AI System</h1>
  <p>Real-time bin monitoring · AI-powered detection · Smart route optimization</p>
</div>
""", unsafe_allow_html=True)


# ── Metric Cards ───────────────────────────────────────────────────────────────
df = load_log()
total     = len(df)
full_cnt  = int((df["bin_status"] == "FULL").sum())   if not df.empty else 0
part_cnt  = int((df["bin_status"] == "PARTIAL").sum()) if not df.empty else 0
empty_cnt = int((df["bin_status"] == "EMPTY").sum())  if not df.empty else 0

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{total}</div>'
                '<div class="metric-label">Monitored Locations</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#f85149;">{full_cnt}</div>'
                '<div class="metric-label">Full Bins 🔴</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#f0883e;">{part_cnt}</div>'
                '<div class="metric-label">Partial Bins 🟡</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#3fb950;">{empty_cnt}</div>'
                '<div class="metric-label">Empty Bins 🟢</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ── Main columns: Video | Status Table ────────────────────────────────────────
col_video, col_table = st.columns([3, 2], gap="large")

# ── VIDEO FEED ────────────────────────────────────────────────────────────────
with col_video:
    st.markdown("### 📹 Live CCTV Feed")

    if selected_video and selected_video.exists():
        try:
            from ultralytics import YOLO
            @st.cache_resource
            def load_model():
                return YOLO(str(ROOT / "weights" / "yolov8n.pt"))
            model = load_model()
            yolo_ready = True
        except Exception:
            yolo_ready = False
            model = None

        cap = cv2.VideoCapture(str(selected_video))
        frame_placeholder = st.empty()
        status_placeholder = st.empty()

        total_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        progress_bar     = st.progress(0)

        play_col, stop_col = st.columns(2)
        playing   = play_col.button("▶ Play", width="stretch")
        rewinding = stop_col.button("⏹ Stop", width="stretch")

        if "playing" not in st.session_state:
            st.session_state.playing = False
        if playing:
            st.session_state.playing = True
        if rewinding:
            st.session_state.playing = False

        if st.session_state.playing:
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if yolo_ready and model:
                    annotated = process_frame_yolo(frame, model, conf_thresh)
                else:
                    annotated = frame
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(rgb, width="stretch")
                progress_bar.progress(min(frame_idx / max(total_vid_frames - 1, 1), 1.0))
                time.sleep(frame_delay)
                frame_idx += 1
            cap.release()
            st.session_state.playing = False
            st.success("Playback complete ✓")
        else:
            # Show first frame as thumbnail
            ret, frame = cap.read()
            cap.release()
            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(rgb, width="stretch",
                                        caption="Press ▶ Play to start")
    else:
        st.info("ℹ️ No video loaded. Use the sidebar to generate a test video or select a file.")
        st.image(
            np.zeros((300, 500, 3), dtype=np.uint8),
            caption="No feed — add MP4 to data/videos/",
            width="stretch",
        )


# ── STATUS TABLE ──────────────────────────────────────────────────────────────
with col_table:
    st.markdown("### 📊 Bin Status Overview")

    if df.empty:
        st.info("No detection data yet.\nRun detection from the sidebar or run:\n```\npython backend/detection.py --generate-video\n```")
    else:
        filter_status = st.multiselect(
            "Filter by status",
            ["FULL", "PARTIAL", "EMPTY"],
            default=["FULL", "PARTIAL", "EMPTY"],
        )
        display_df = df[df["bin_status"].isin(filter_status)] if filter_status else df

        rows_html = ""
        for _, row in display_df.iterrows():
            emoji  = STATUS_EMOJI.get(row["bin_status"], "⚪")
            badge  = STATUS_CLASS.get(row["bin_status"], "")
            p_icon, p_color = PRIORITY_MAP.get(row["collection_priority"], ("", "#8b949e"))
            bar    = fill_bar_html(row["fill_score"])
            rows_html += f"""
              <tr>
                <td><b>{row['location']}</b></td>
                <td><span class="badge {badge}">{emoji} {row['bin_status']}</span></td>
                <td>{bar}</td>
                <td style="color:{p_color}">{p_icon} {row['collection_priority'].replace('_',' ')}</td>
              </tr>"""

        st.markdown(f"""
        <table class="status-table">
          <thead>
            <tr>
              <th>Location</th><th>Status</th><th>Fill Level</th><th>Priority</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>
        """, unsafe_allow_html=True)


# ── ROUTE OPTIMIZER ───────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🗺️ Route Optimizer")

route_col, info_col = st.columns([2, 1], gap="large")

with route_col:
    if st.button("🚛 Generate Optimized Route", width="stretch"):
        from optimizer import generate_route
        with st.spinner("Computing optimal route …"):
            result = generate_route()

        if "error" in result:
            st.error(result["error"])
        elif "message" in result:
            st.success(result["message"])
        else:
            route  = result["route"]
            dist   = result["total_distance"]
            stops  = [s for s in route if s["name"] != "Depot (Home Base)"]

            st.markdown(f"""
            <div class="route-box">
              <div style="margin-bottom:14px;">
                <span style="font-weight:700;font-size:1rem;">Optimized Collection Route</span>
                <span style="float:right;color:#8b949e;font-size:.85rem;">~{dist} km total</span>
              </div>
              <div class="route-stop">
                <div class="route-num" style="background:#0d2818;">🏠</div>
                <span><b>Depot (Home Base)</b> — Start</span>
              </div>
            """, unsafe_allow_html=True)

            for i, stop in enumerate(stops, 1):
                fill = stop.get("fill_score", 0)
                st.markdown(f"""
                <div class="route-stop">
                  <div class="route-num">{i}</div>
                  <div>
                    <b>{stop['name']}</b>
                    <span style="margin-left:10px;font-size:.78rem;color:#f85149;">
                      Fill: {fill:.0f}%
                    </span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
              <div class="route-stop">
                <div class="route-num" style="background:#0d2818;">🏠</div>
                <span><b>Depot (Home Base)</b> — Return</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

            route_file = ROOT / "data" / "route_of_the_day.txt"
            if route_file.exists():
                with open(route_file, encoding="utf-8") as f:
                    st.download_button(
                        "📥 Download Route File",
                        f.read(),
                        file_name="route_of_the_day.txt",
                        mime="text/plain",
                    )

with info_col:
    st.markdown("""
    <div style="background:#161b22;border:1px solid #30363d;border-radius:12px;padding:20px;">
      <div style="font-weight:700;margin-bottom:10px;">How It Works</div>
      <div style="color:#8b949e;font-size:.85rem;line-height:1.7;">
        <b style="color:#e6edf3;">1. Detect</b> — YOLOv8 analyzes each video frame and scores each bin's fill level.<br><br>
        <b style="color:#e6edf3;">2. Decide</b> — The decision engine labels each bin as<br>
        &nbsp;&nbsp;🔴 <b style="color:#f85149;">FULL</b> (≥80%)<br>
        &nbsp;&nbsp;🟡 <b style="color:#f0883e;">PARTIAL</b> (40–79%)<br>
        &nbsp;&nbsp;🟢 <b style="color:#3fb950;">EMPTY</b> (&lt;40%)<br><br>
        <b style="color:#e6edf3;">3. Route</b> — Nearest Neighbor TSP finds the shortest path through all FULL bins, starting from the depot.
      </div>
    </div>
    """, unsafe_allow_html=True)


# ── ADMIN PANEL ───────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("🔧 Admin Panel — Manage Locations", expanded=False):

    def load_locations_json() -> dict:
        if LOCATIONS_FILE.exists():
            return json.loads(LOCATIONS_FILE.read_text(encoding="utf-8"))
        return {"locations": {}}

    def save_locations_json(data: dict):
        LOCATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        LOCATIONS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    loc_data = load_locations_json()
    locations = loc_data.get("locations", {})

    add_col, list_col = st.columns([1, 2], gap="large")

    # ── ADD NEW LOCATION ──
    with add_col:
        st.markdown("##### ➕ Add New Location")
        with st.form("add_location_form", clear_on_submit=True):
            new_name = st.text_input("Location Name", placeholder="e.g. North Bridge")
            coord_c1, coord_c2 = st.columns(2)
            with coord_c1:
                new_x = st.number_input("X (km from depot)", min_value=0.0, max_value=50.0,
                                        value=1.0, step=0.1, format="%.1f")
            with coord_c2:
                new_y = st.number_input("Y (km from depot)", min_value=0.0, max_value=50.0,
                                        value=1.0, step=0.1, format="%.1f")
            submitted = st.form_submit_button("✅ Add Location")

            if submitted:
                name = new_name.strip()
                if not name:
                    st.error("Location name cannot be empty.")
                elif name in locations:
                    st.warning(f"'{name}' already exists. Choose a different name.")
                else:
                    loc_data["locations"][name] = {"x": round(new_x, 2), "y": round(new_y, 2)}
                    save_locations_json(loc_data)
                    st.success(f"✓ '{name}' added successfully!")
                    st.rerun()

    # ── CURRENT LOCATIONS ──
    with list_col:
        st.markdown(f"##### 📍 Current Locations ({len(locations)})")
        if not locations:
            st.info("No locations configured yet. Add one using the form.")
        else:
            # Build HTML table with delete buttons alongside
            for loc_name, coords in list(locations.items()):
                lc1, lc2, lc3 = st.columns([3, 1, 1])
                with lc1:
                    st.markdown(
                        f'<div style="padding:6px 0;font-size:.9rem;">'
                        f'<b>{loc_name}</b> '
                        f'<span style="color:#8b949e;font-size:.78rem;">'
                        f'({coords["x"]} km, {coords["y"]} km)</span></div>',
                        unsafe_allow_html=True,
                    )
                with lc2:
                    st.markdown("<div style='padding-top:4px'></div>", unsafe_allow_html=True)
                with lc3:
                    if st.button("🗑️", key=f"del_{loc_name}",
                                 help=f"Delete {loc_name}"):
                        del loc_data["locations"][loc_name]
                        save_locations_json(loc_data)
                        st.success(f"✓ '{loc_name}' removed.")
                        st.rerun()

            st.markdown(
                '<div style="margin-top:10px;padding:10px;background:#0f2d17;'
                'border:1px solid #238636;border-radius:8px;font-size:.8rem;color:#3fb950;">'
                '💡 <b>Changes take effect immediately</b> — run detection again '
                'to log statuses for new locations.</div>',
                unsafe_allow_html=True,
            )


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    '<div style="text-align:center;color:#30363d;font-size:.75rem;">'
    'Garbage AI System · Built with YOLOv8, OpenCV, Pandas & Streamlit · 100% Local</div>',
    unsafe_allow_html=True,
)

