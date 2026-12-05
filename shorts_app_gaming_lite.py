"""
================================================================================
YOUTUBE GAMING EVENTS OUTLIER SCOUT — LITE & TOKEN-SAVER EDITION
================================================================================
Luồng 3 bước tinh gọn cho ngách Gaming History / Events:
1. Quét kênh bằng yt-dlp -> Chỉ lấy Views -> Tính Outlier bằng Rolling Median.
2. Lấy ngày đăng cho Top Outlier -> Chia vùng ưu tiên khung 1.5 năm (540 ngày):
   - Priority #1: 60 - 180 ngày (Ưu tiên cao nhất)
   - Priority #2: 180 - 540 ngày (Dự phòng)
3. Bóc ~300 ký tự lời thoại đầu -> Gửi Gemini API (có cache cục bộ) để xuất
   đúng 1 bảng: Video ID | Tên Game | Chủ đề / Sự kiện gốc.
================================================================================
"""

import hashlib
import json
import os
import re
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False


# ==============================================================================
# 1. CẤU HÌNH TRANG & CACHE CỤC BỘ (TIẾT KIỆM TOKEN)
# ==============================================================================
st.set_page_config(
    page_title="Gaming Events Outlier Scout (Lite)",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

CACHE_FILE = "ai_event_cache.json"

DEFAULT_STATE = {
    "df_outliers": pd.DataFrame(),
    "df_events": pd.DataFrame(),
    "ai_raw_output": "",
    "scan_logs": [],
    "ip_blocked": False,
}
for k, v in DEFAULT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v


def load_cache() -> Dict[str, str]:
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(cache_data: Dict[str, str]) -> None:
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


# ==============================================================================
# 2. CÁC HÀM XỬ LÝ DỮ LIỆU (CHỈ TẬP TRUNG VIEWS + NGÀY ĐĂNG + THOẠI RÚT GỌN)
# ==============================================================================
def format_views(num: float) -> str:
    num = float(num or 0)
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B"
    if num >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    if num >= 1_000:
        return f"{num / 1_000:.1f}K"
    return f"{int(num):,}"


def normalize_channel_url(raw_url: str) -> str:
    url = raw_url.strip()
    if not url:
        return ""
    if url.startswith("@"):
        url = f"https://www.youtube.com/{url}"
    elif not url.startswith(("http://", "https://")):
        url = f"https://{url}" if "youtube.com" in url else f"https://www.youtube.com/@{url.lstrip('/')}"
    url = url.split("?")[0].rstrip("/")
    for suffix in ["/shorts", "/videos", "/featured", "/streams", "/playlists", "/about"]:
        if url.lower().endswith(suffix):
            url = url[: -len(suffix)]
            break
    return url


def fetch_channel_views_flat(
    base_url: str,
    tab: str,
    max_videos: int,
) -> Tuple[str, List[Dict], Optional[str]]:
    """Quét nhanh danh sách phẳng: chỉ lấy Video ID và Views (0 token)."""
    target_url = f"{base_url}/{tab}"
    ydl_opts = {
        "extract_flat": True,
        "quiet": True,
        "ignoreerrors": True,
        "no_warnings": True,
        "skip_download": True,
        "playlistend": int(max_videos),
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(target_url, download=False)
    except Exception as exc:
        return base_url.split("/")[-1], [], f"Lỗi yt-dlp: {exc}"

    if not info or not info.get("entries"):
        return base_url.split("/")[-1], [], f"Không có video trong /{tab}"

    channel_name = (
        info.get("channel")
        or info.get("uploader")
        or info.get("title", "").replace(" - Shorts", "").replace(" - Videos", "")
        or base_url.split("/")[-1]
    )

    records = []
    for idx, entry in enumerate(info["entries"], start=1):
        if not isinstance(entry, dict):
            continue
        vid_id = entry.get("id")
        raw_views = entry.get("view_count")
        if not vid_id or raw_views is None:
            continue
        try:
            views = int(float(raw_views))
        except (ValueError, TypeError):
            continue
        if views <= 0:
            continue

        link = (
            f"https://www.youtube.com/shorts/{vid_id}"
            if tab == "shorts"
            else f"https://www.youtube.com/watch?v={vid_id}"
        )
        records.append({
            "Video ID": vid_id,
            "Kênh": channel_name,
            "Thứ tự": idx,
            "Views": views,
            "Fallback_Title": (entry.get("title") or "").strip(),  # Chỉ dùng dự phòng nếu không bóc được thoại
            "Link": link,
        })

    return channel_name, records, None


def fetch_upload_date_fast(video_id: str) -> Optional[datetime]:
    """Chỉ gọi lấy ngày đăng cho những video đã vượt ngưỡng Outlier."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": False,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
            raw_date = info.get("upload_date")
            if raw_date and len(str(raw_date)) == 8:
                return datetime.strptime(str(raw_date), "%Y%m%d")
    except Exception:
        pass
    return None


def fetch_short_transcript(
    video_id: str,
    languages: List[str],
    max_chars: int = 300,
) -> Tuple[str, str]:
    """Chỉ bóc ~300 ký tự lời thoại đầu để AI nhận diện sự kiện (siêu tiết kiệm token)."""
    try:
        ytt = YouTubeTranscriptApi()
        if hasattr(ytt, "fetch"):
            raw_segments = ytt.fetch(video_id, languages=languages).to_raw_data()
        else:
            raw_segments = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)

        if not raw_segments:
            return "", "no_transcript"

        parts = []
        total_len = 0
        for seg in raw_segments:
            txt = re.sub(r"\[.*?\]", "", str(seg.get("text", ""))).replace("\n", " ").strip()
            if not txt:
                continue
            parts.append(txt)
            total_len += len(txt) + 1
            if total_len >= max_chars:
                break

        snippet = re.sub(r"\s+", " ", " ".join(parts)).strip()[:max_chars]
        return snippet, "ok"
    except Exception as exc:
        err = str(exc).lower()
        if any(k in err for k in ["ipblocked", "requestblocked", "429", "too many requests", "cloud provider"]):
            return "", "ip_blocked"
        return "", "no_transcript"


def classify_time_zone(age_days: int) -> Tuple[str, float]:
    """Phân vùng ưu tiên theo khung 1.5 năm (540 ngày), Priority #1 là 60-180 ngày."""
    if 60 <= age_days <= 180:
        return "🥇 Priority #1 (60-180 ngày)", 1.5
    if 180 < age_days <= 540:
        return "🥈 Priority #2 (180-540 ngày)", 1.0
    if 0 <= age_days < 60:
        return "🔥 Quá mới (<60 ngày)", 0.3
    return "🏛️ Quá cũ (>540 ngày)", 0.2


def build_event_extraction_prompt(df_target: pd.DataFrame) -> Tuple[str, str]:
    """
    Tạo Prompt nén tối đa: chỉ gửi Video ID + ~280 ký tự lời thoại (hoặc tiêu đề dự phòng nếu thiếu thoại).
    Trả về (prompt_text, cache_key).
    """
    lines = ["ID|Text"]
    for _, r in df_target.iterrows():
        text_src = str(r.get("Lời thoại rút gọn", "")).strip()
        if not text_src:
            text_src = str(r.get("Fallback_Title", "")).strip()
        text_clean = text_src.replace("|", " ").replace("\n", " ")[:280]
        lines.append(f"{r['Video ID']}|{text_clean}")

    data_block = "\n".join(lines)
    cache_key = hashlib.md5(data_block.encode("utf-8")).hexdigest()

    prompt = (
        "Extract the exact gaming topic/event from each video transcript snippet below.\n"
        "Output ONLY pipe-separated lines (no intro, no markdown header, no extra text):\n"
        "ID|Game Name|Core Event/Story (1 short Vietnamese sentence)\n\n"
        f"{data_block}"
    )
    return prompt, cache_key


def parse_ai_event_output(raw_text: str, df_source: pd.DataFrame) -> pd.DataFrame:
    """Chuyển kết quả dạng ID|Game|Event từ Gemini thành bảng sạch gắn kèm Views & Link."""
    rows = []
    for line in raw_text.splitlines():
        line = line.strip().strip("|")
        if not line or line.lower().startswith("id|") or set(line) <= set("-| "):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3:
            vid_id = parts[0]
            game_name = parts[1]
            event_desc = " | ".join(parts[2:])
            rows.append({
                "Video ID": vid_id,
                "Tên Game": game_name,
                "Chủ đề / Sự kiện gốc": event_desc,
            })

    if not rows:
        return pd.DataFrame()

    df_ai = pd.DataFrame(rows).drop_duplicates(subset=["Video ID"])
    meta_cols = ["Video ID", "Vùng ưu tiên", "Outlier (x)", "Views", "Ngày đăng", "Tuổi (ngày)", "Kênh", "Link"]
    avail = [c for c in meta_cols if c in df_source.columns]
    merged = df_ai.merge(df_source[avail], on="Video ID", how="left")
    ordered = ["Vùng ưu tiên", "Tên Game", "Chủ đề / Sự kiện gốc", "Outlier (x)", "Views", "Ngày đăng", "Kênh", "Link"]
    return merged[[c for c in ordered if c in merged.columns]]


# ==============================================================================
# 3. GIAO DIỆN CHÍNH & SIDEBAR
# ==============================================================================
st.title("🎮 Gaming Events Outlier Scout — Lite")
st.caption("Chỉ lọc theo **Views + Thời gian (Priority #1: 60–180 ngày)** → Gọi Gemini trích xuất đúng **Tên Game & Sự kiện gốc** (Siêu tiết kiệm Token).")

with st.sidebar:
    st.header("⚙️ Cấu hình Quét")
    raw_channels = st.text_area(
        "Danh sách kênh (mỗi dòng 1 kênh):",
        value="https://www.youtube.com/@PatchedOut\nhttps://www.youtube.com/@60SecondQuest",
        height=120,
    )
    tab_choice = st.selectbox("Loại video:", ["shorts", "videos"], index=0)
    max_videos = st.slider(
        "Số video quét mỗi kênh (khuyên 300-400 cho 1.5 năm):",
        min_value=100,
        max_value=600,
        value=350,
        step=50,
    )

    st.markdown("---")
    st.subheader("🎯 Ngưỡng Lọc Views")
    c1, c2 = st.columns(2)
    with c1:
        min_outlier = st.number_input("Outlier tối thiểu (x):", min_value=1.5, max_value=30.0, value=2.5, step=0.5)
    with c2:
        min_views = st.number_input("Views tối thiểu:", min_value=0, max_value=50_000_000, value=100_000, step=50_000)

    max_date_checks = st.slider(
        "Số Top Outlier kiểm tra ngày đăng & bóc thoại:",
        min_value=10,
        max_value=80,
        value=35,
        step=5,
        help="Chỉ kiểm tra ngày đăng & lời thoại cho Top N video nổ view mạnh nhất để chạy nhanh và tránh bị chặn IP.",
    )
    langs_input = st.text_input("Ngôn ngữ phụ đề:", value="en, en-US, en-GB")

    st.markdown("---")
    st.subheader("🤖 Gemini API (Gói Free)")
    api_key = st.text_input("Gemini API Key:", type="password", placeholder="Bỏ trống nếu muốn copy prompt")
    model_name = st.selectbox("Model:", ["gemini-2.5-flash", "gemini-2.5-flash-lite"], index=0)

    run_btn = st.button("🚀 BẮT ĐẦU QUÉT", type="primary", use_container_width=True)


# ==============================================================================
# 4. TIẾN TRÌNH QUÉT (BƯỚC 1 & BƯỚC 2: 0 TOKEN)
# ==============================================================================
if run_btn:
    channels = []
    seen = set()
    for line in raw_channels.splitlines():
        norm = normalize_channel_url(line)
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            channels.append(norm)

    if not channels:
        st.error("Vui lòng nhập ít nhất 1 kênh YouTube.")
        st.stop()

    progress = st.progress(0, text="Đang quét Views từ các kênh...")
    outlier_frames = []
    logs = []

    for idx, ch_url in enumerate(channels, start=1):
        progress.progress(int((idx / (len(channels) + 1)) * 45), text=f"Quét kênh {idx}/{len(channels)}: {ch_url}")
        ch_name, recs, err = fetch_channel_views_flat(ch_url, tab_choice, max_videos)
        if err or len(recs) < 5:
            logs.append(f"⚠️ {ch_url}: {err or 'Quá ít video'}")
            continue

        df_ch = pd.DataFrame(recs)
        overall_med = float(df_ch["Views"].median())
        if overall_med <= 0:
            continue

        # Rolling Median (cụm 41 video liền kề) để không bỏ sót Outlier thời điểm kênh còn nhỏ
        rolling_med = (
            df_ch["Views"]
            .rolling(window=41, min_periods=5, center=True)
            .median()
            .fillna(overall_med)
            .replace(0, overall_med)
        )
        df_ch["Median Giai Đoạn"] = rolling_med.astype(int)
        df_ch["Outlier (x)"] = (df_ch["Views"] / rolling_med).round(2)

        df_hit = df_ch[(df_ch["Outlier (x)"] >= min_outlier) & (df_ch["Views"] >= min_views)].copy()
        outlier_frames.append(df_hit)
        logs.append(f"✅ {ch_name}: quét {len(df_ch)} video → tìm thấy {len(df_hit)} Outlier.")

    if not outlier_frames:
        st.warning("Không tìm thấy video Outlier nào khớp ngưỡng Views/Outlier.")
        st.session_state.scan_logs = logs
        progress.empty()
        st.stop()

    df_out = (
        pd.concat(outlier_frames, ignore_index=True)
        .drop_duplicates(subset=["Video ID"])
        .sort_values(by=["Outlier (x)", "Views"], ascending=[False, False])
        .head(max_date_checks)
        .reset_index(drop=True)
    )

    # Bước 2: Lấy ngày đăng + phân vùng ưu tiên + bóc ~300 ký tự thoại
    langs = [x.strip() for x in langs_input.split(",") if x.strip()] or ["en", "en-US"]
    now = datetime.now()
    df_out["Ngày đăng"] = "N/A"
    df_out["Tuổi (ngày)"] = -1
    df_out["Vùng ưu tiên"] = "⏳ Không rõ"
    df_out["Điểm Ưu Tiên"] = df_out["Outlier (x)"]
    df_out["Lời thoại rút gọn"] = ""
    df_out["Trạng thái thoại"] = "Chưa bóc"

    ip_blocked = False
    consec_blocks = 0
    total_check = len(df_out)

    for i in range(total_check):
        pct = 45 + int(((i + 1) / total_check) * 53)
        progress.progress(pct, text=f"Kiểm tra ngày đăng & bóc thoại rút gọn ({i + 1}/{total_check})...")
        vid_id = df_out.loc[i, "Video ID"]
        score = float(df_out.loc[i, "Outlier (x)"])

        # Lấy ngày đăng
        pub_dt = fetch_upload_date_fast(vid_id)
        if pub_dt:
            age = max(0, (now - pub_dt).days)
            zone, weight = classify_time_zone(age)
            df_out.loc[i, "Ngày đăng"] = pub_dt.strftime("%Y-%m-%d")
            df_out.loc[i, "Tuổi (ngày)"] = age
            df_out.loc[i, "Vùng ưu tiên"] = zone
            df_out.loc[i, "Điểm Ưu Tiên"] = round(score * weight, 2)

        # Chỉ bóc lời thoại cho video thuộc Priority #1 hoặc #2 (60-540 ngày) để tiết kiệm thời gian & tránh bị chặn IP
        age_val = int(df_out.loc[i, "Tuổi (ngày)"])
        if 60 <= age_val <= 540 and not ip_blocked:
            snippet, status = fetch_short_transcript(vid_id, langs, max_chars=300)
            df_out.loc[i, "Lời thoại rút gọn"] = snippet
            if status == "ok":
                df_out.loc[i, "Trạng thái thoại"] = "✅ Có thoại"
                consec_blocks = 0
            elif status == "ip_blocked":
                df_out.loc[i, "Trạng thái thoại"] = "⚠️ IP bị chặn"
                consec_blocks += 1
                if consec_blocks >= 3:
                    ip_blocked = True
            else:
                df_out.loc[i, "Trạng thái thoại"] = "➖ Dùng dự phòng"
        elif age_val != -1 and not (60 <= age_val <= 540):
            df_out.loc[i, "Trạng thái thoại"] = "⏭️ Ngoài khung 60-540d"

        time.sleep(0.15)

    # Sắp xếp đẩy Priority #1 (60-180 ngày) lên đầu
    df_out = df_out.sort_values(by=["Điểm Ưu Tiên", "Views"], ascending=[False, False]).reset_index(drop=True)

    st.session_state.df_outliers = df_out
    st.session_state.df_events = pd.DataFrame()
    st.session_state.ai_raw_output = ""
    st.session_state.scan_logs = logs
    st.session_state.ip_blocked = ip_blocked

    progress.progress(100, text="✅ Hoàn tất!")
    time.sleep(0.3)
    progress.empty()


# ==============================================================================
# 5. HIỂN THỊ KẾT QUẢ (2 TAB SIÊU GỌN)
# ==============================================================================
df_out = st.session_state.df_outliers

if not df_out.empty:
    p1_count = int(df_out["Vùng ưu tiên"].str.contains("Priority #1").sum())
    p2_count = int(df_out["Vùng ưu tiên"].str.contains("Priority #2").sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Top Outlier đã kiểm tra", len(df_out))
    m2.metric("🥇 Priority #1 (60-180 ngày)", p1_count)
    m3.metric("🥈 Priority #2 (180-540 ngày)", p2_count)
    m4.metric("Views cao nhất", format_views(df_out["Views"].max()))

    if st.session_state.ip_blocked:
        st.info("💡 IP tạm bị YouTube giới hạn bóc phụ đề ở một số video — tool sẽ tự dùng thông tin dự phòng cho các video đó.")

    tab1, tab2 = st.tabs([
        "📊 1. Bảng Lọc Views & Thời Gian",
        "🤖 2. AI Xuất Chủ Đề Sự Kiện (Tiết Kiệm Token)",
    ])

    # ---------------- TAB 1: BẢNG VIEWS & THỜI GIAN ----------------
    with tab1:
        zone_filter = st.multiselect(
            "Lọc theo Vùng ưu tiên:",
            options=df_out["Vùng ưu tiên"].unique().tolist(),
            default=[z for z in df_out["Vùng ưu tiên"].unique() if "Priority" in z] or df_out["Vùng ưu tiên"].unique().tolist(),
        )
        df_show = df_out[df_out["Vùng ưu tiên"].isin(zone_filter)].reset_index(drop=True)

        show_cols = ["Vùng ưu tiên", "Điểm Ưu Tiên", "Outlier (x)", "Views", "Ngày đăng", "Tuổi (ngày)", "Kênh", "Trạng thái thoại", "Link"]
        st.dataframe(
            df_show[show_cols],
            use_container_width=True,
            height=480,
            column_config={
                "Views": st.column_config.NumberColumn(format="%d"),
                "Link": st.column_config.LinkColumn("Mở YouTube", display_text="Xem ↗"),
            },
        )

        csv_bytes = df_show[show_cols].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 Tải bảng Outlier (.csv)",
            data=csv_bytes,
            file_name=f"gaming_outliers_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
        )

    # ---------------- TAB 2: AI TRÍCH XUẤT SỰ KIỆN ----------------
    with tab2:
        col_a, col_b = st.columns([1.6, 1.4])
        with col_a:
            target_scope = st.radio(
                "Chọn nhóm video gửi sang Gemini:",
                options=[
                    "Chỉ 🥇 Priority #1 (60-180 ngày) — Tiết kiệm nhất",
                    "Cả 🥇 Priority #1 + 🥈 Priority #2 (60-540 ngày)",
                ],
                index=0,
                horizontal=True,
            )
        with col_b:
            if "Chỉ" in target_scope:
                df_pool = df_out[df_out["Vùng ưu tiên"].str.contains("Priority #1")].copy()
            else:
                df_pool = df_out[df_out["Vùng ưu tiên"].str.contains("Priority")].copy()

            max_send = min(30, len(df_pool))
            if max_send > 1:
                top_n_ai = st.slider("Số video gửi 1 lần:", 1, max_send, min(15, max_send))
            else:
                top_n_ai = max_send

        if df_pool.empty:
            st.warning("Chưa có video nào trong vùng ưu tiên đã chọn. Hãy mở rộng vùng hoặc tăng số video quét ở sidebar.")
        else:
            df_send = df_pool.head(top_n_ai).reset_index(drop=True)
            prompt_text, cache_key = build_event_extraction_prompt(df_send)

            b1, b2 = st.columns(2)
            with b1:
                call_ai_btn = st.button(
                    f"✨ Trích Xuất Chủ Đề Sự Kiện ({len(df_send)} video)",
                    type="primary",
                    use_container_width=True,
                )
            with b2:
                show_prompt_btn = st.button("📋 Xem / Copy Prompt (0 API Key)", use_container_width=True)

            if call_ai_btn:
                cache = load_cache()
                if cache_key in cache:
                    st.success("⚡ Đã tải kết quả từ Cache cục bộ (Tốn 0 Token API)!")
                    raw_res = cache[cache_key]
                    st.session_state.ai_raw_output = raw_res
                    st.session_state.df_events = parse_ai_event_output(raw_res, df_send)
                elif not HAS_GENAI:
                    st.error("Chưa cài thư viện `google-genai`.")
                elif not api_key.strip():
                    st.warning("Bạn chưa nhập Gemini API Key ở sidebar (hoặc dùng nút Copy Prompt bên cạnh).")
                else:
                    with st.spinner(f"Đang gửi {len(df_send)} đoạn thoại rút gọn sang {model_name}..."):
                        try:
                            client = genai.Client(api_key=api_key.strip())
                            resp = client.models.generate_content(
                                model=model_name,
                                contents=prompt_text,
                            )
                            raw_res = (resp.text or "").strip()
                            cache[cache_key] = raw_res
                            save_cache(cache)
                            st.session_state.ai_raw_output = raw_res
                            st.session_state.df_events = parse_ai_event_output(raw_res, df_send)
                        except Exception as exc:
                            st.error(f"Lỗi Gemini API: {exc}")

            if not st.session_state.df_events.empty:
                st.subheader("🎯 Danh Sách Chủ Đề & Sự Kiện Gaming Đã Trích Xuất")
                st.dataframe(
                    st.session_state.df_events,
                    use_container_width=True,
                    height=450,
                    column_config={
                        "Views": st.column_config.NumberColumn(format="%d"),
                        "Link": st.column_config.LinkColumn("Mở YouTube", display_text="Xem ↗"),
                    },
                )
                ev_csv = st.session_state.df_events.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "📥 Tải Danh Sách Chủ Đề Sự Kiện (.csv)",
                    data=ev_csv,
                    file_name=f"gaming_events_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                )
            elif st.session_state.ai_raw_output:
                st.markdown(st.session_state.ai_raw_output)

            if show_prompt_btn:
                with st.expander("📋 Prompt siêu nén (Copy dán vào Gemini/ChatGPT miễn phí)", expanded=True):
                    st.code(prompt_text, language="text")
else:
    st.info("👈 Nhập link kênh đối thủ ở thanh bên trái rồi bấm **🚀 BẮT ĐẦU QUÉT**.")
    if st.session_state.scan_logs:
        with st.expander("Nhật ký quét"):
            for l in st.session_state.scan_logs:
                st.write(l)
