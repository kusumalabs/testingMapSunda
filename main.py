"""Monitor posisi kapal Merak-Bakauheni dari sistem pelacakan resmi pemerintah."""

import math
from urllib.parse import urljoin, urlparse

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
from bs4 import BeautifulSoup

BASE = "https://siperak.dephub.go.id"
MAIN_URL = f"{BASE}/xsiatracking/control/main"
DATA_URL = f"{BASE}/xsiatracking/control/getShipPositionTrackAjaxAll"
GEOJSON_URL = f"{BASE}/images/v3.7.0/examples/data/geojson/"
GEOJSON_LAYERS = {
    "Dermaga": ("dermaga.geojson", [220, 40, 40]),
    "Breakwater": ("breakwater.geojson", [90, 90, 90]),
    "Dwelling area": ("dwelling_area.geojson", [60, 110, 230]),
}
TIMEOUT = 20
COLUMNS = [
    "shipid", "vname", "mmsi", "imo", "length", "lat", "lng", "sog", "cog",
    "thead", "navstate", "destination", "msgtime", "msgtimems",
]


class LoginError(Exception):
    """Login ditolak atau form login tidak dikenali."""


class SessionExpired(Exception):
    """Sesi habis, server tidak lagi mengirim JSON."""


# ------------------------------------------------------------- akses sumber data
def find_login_form(html):
    for form in BeautifulSoup(html, "html.parser").find_all("form"):
        if form.find("input", {"type": "password"}):
            return form
    return None


def login(username, password):
    """Login lewat form situs dan kembalikan sesi yang sudah masuk."""
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (monitor-kapal-streamlit)"

    page = session.get(MAIN_URL, timeout=TIMEOUT)
    page.raise_for_status()
    form = find_login_form(page.text)
    if form is None:
        raise LoginError("Form login tidak ditemukan. Tampilan situs mungkin berubah.")

    # Nama field dibaca dari form, jadi tidak ditebak di kode.
    payload, user_field, pass_field = {}, None, None
    for field in form.find_all("input"):
        name, kind = field.get("name"), (field.get("type") or "text").lower()
        if not name:
            continue
        if kind == "password":
            pass_field = pass_field or name
        elif kind in ("text", "email"):
            user_field = user_field or name
        elif kind == "hidden":
            payload[name] = field.get("value", "")
    if not user_field or not pass_field:
        raise LoginError("Kolom username/password tidak dikenali.")
    payload[user_field] = username
    payload[pass_field] = password

    target = urljoin(page.url, form.get("action") or page.url)
    parsed = urlparse(target)
    if parsed.scheme != "https" or parsed.hostname != urlparse(BASE).hostname:
        raise LoginError("Alamat tujuan login tidak sesuai, login dibatalkan.")

    result = session.post(target, data=payload, timeout=TIMEOUT)
    result.raise_for_status()
    if find_login_form(result.text) is not None:
        raise LoginError("Login ditolak. Cek lagi username dan password.")
    return session


def fetch_ships(session):
    response = session.get(DATA_URL, timeout=TIMEOUT)
    if response.status_code in (401, 403):
        raise SessionExpired
    response.raise_for_status()
    try:
        ships = response.json()["ais"]
    except (ValueError, KeyError, TypeError) as exc:
        raise SessionExpired from exc
    return prepare(ships)


def prepare(ships):
    df = pd.DataFrame(ships).reindex(columns=COLUMNS)
    for col in ("length", "lat", "lng", "sog", "cog", "thead", "msgtimems"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["lat", "lng"])
    df["thead"] = df["thead"].mask(df["thead"] == 511)  # 511 = tidak tersedia
    for col in ("vname", "destination", "navstate"):
        df[col] = df[col].fillna("-").astype(str)
    for col in ("mmsi", "imo"):
        df[col] = df[col].map(lambda v: "" if pd.isna(v) else str(v).removesuffix(".0"))
    now_ms = pd.Timestamp.now(tz="UTC").timestamp() * 1000
    df["umur_menit"] = ((now_ms - df["msgtimems"]) / 60000).clip(lower=0).round(1)
    return df.sort_values("vname").reset_index(drop=True)


def to_lonlat(coords):
    """Ubah koordinat Web Mercator (meter) ke derajat kalau perlu."""
    if coords and isinstance(coords[0], (int, float)):
        x, y = coords[0], coords[1]
        if abs(x) > 180 or abs(y) > 90:
            radius = 6378137.0
            x = math.degrees(x / radius)
            y = math.degrees(2 * math.atan(math.exp(y / radius)) - math.pi / 2)
        return [x, y]
    return [to_lonlat(c) for c in coords]


def load_geojson(session, filename):
    """Layer pelengkap: kalau gagal dimuat, peta kapal tetap jalan."""
    cache = st.session_state.setdefault("geojson", {})
    if filename not in cache:
        try:
            response = session.get(GEOJSON_URL + filename, timeout=TIMEOUT)
            response.raise_for_status()
            data = response.json()
            for feature in data.get("features", []):
                geometry = feature.get("geometry") or {}
                if "coordinates" in geometry:
                    geometry["coordinates"] = to_lonlat(geometry["coordinates"])
            data.pop("crs", None)
            cache[filename] = data
        except (requests.RequestException, ValueError, AttributeError, TypeError, IndexError):
            return None
    return cache[filename]


# ------------------------------------------------------------------------- peta
def speed_color(sog):
    if pd.isna(sog):
        return [130, 130, 130]
    if sog < 9:
        return [200, 30, 30]
    if sog < 10:
        return [230, 180, 0]
    if sog < 15:
        return [20, 150, 50]
    return [30, 60, 210]


def project(row, minutes=6):
    """Perkiraan posisi beberapa menit ke depan menurut arah dan kecepatan."""
    if pd.isna(row.sog) or pd.isna(row.cog) or row.sog < 0.5 or row.cog >= 360:
        return [row.lng, row.lat]
    degrees = row.sog * minutes / 60 / 60  # 1 mil laut = 1/60 derajat lintang
    angle = math.radians(row.cog)
    return [
        row.lng + degrees * math.sin(angle) / math.cos(math.radians(row.lat)),
        row.lat + degrees * math.cos(angle),
    ]


def build_map(df, session, shown_layers, show_labels):
    layers = []
    for label in shown_layers:
        filename, color = GEOJSON_LAYERS[label]
        data = load_geojson(session, filename)
        if data:
            layers.append(pdk.Layer(
                "GeoJsonLayer", data, id=filename, stroked=True, filled=True,
                get_fill_color=color + [50], get_line_color=color + [200],
                line_width_min_pixels=2, point_radius_min_pixels=3,
            ))

    points = pd.DataFrame({
        "position": [[r.lng, r.lat] for r in df.itertuples()],
        "ahead": [project(r) for r in df.itertuples()],
        "color": [speed_color(v) for v in df["sog"]],
        "nama": df["vname"].tolist(),
        "sog": ["-" if pd.isna(v) else f"{v:g}" for v in df["sog"]],
        "tujuan": df["destination"].tolist(),
        "status": df["navstate"].tolist(),
        "waktu": df["msgtime"].fillna("-").astype(str).tolist(),
    })
    if not points.empty:
        points["label"] = points["nama"] + " [" + points["sog"] + "]"
        layers.append(pdk.Layer(
            "LineLayer", points, id="arah", get_source_position="position",
            get_target_position="ahead", get_color="color", get_width=2,
        ))
        layers.append(pdk.Layer(
            "ScatterplotLayer", points, id="kapal", get_position="position",
            get_fill_color="color", get_line_color=[255, 255, 255], stroked=True,
            get_radius=80, radius_min_pixels=5, radius_max_pixels=12,
            line_width_min_pixels=1, pickable=True,
        ))
        if show_labels:
            layers.append(pdk.Layer(
                "TextLayer", points, id="nama", get_position="position",
                get_text="label", get_size=12, get_color=[20, 20, 20],
                get_pixel_offset=[0, -14], background=True,
                get_background_color=[255, 255, 255, 190],
            ))

    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=-5.9, longitude=105.88, zoom=10.5),
        map_provider="carto",
        map_style="light",
        tooltip={"text": "{nama}\n{sog} knot, tujuan {tujuan}\n{status}\n{waktu}"},
    )


# ---------------------------------------------------------------------- halaman
def logout(message=None):
    for key in ("session", "geojson"):
        st.session_state.pop(key, None)
    if message:
        st.session_state["notice"] = message


def login_page():
    st.title("Monitor Kapal Merak–Bakauheni")
    st.write("Masuk dengan akun pelacakan kapalmu untuk melihat posisi kapal real-time.")
    if notice := st.session_state.pop("notice", None):
        st.warning(notice)
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Masuk", type="primary")
    st.caption(
        "Login kamu diteruskan ke sistem resmi pelacakan kapal milik pemerintah "
        "untuk memverifikasi akun. Password tidak disimpan oleh aplikasi ini.")
    if not submitted:
        return
    if not username or not password:
        st.error("Isi username dan password dulu.")
        return
    try:
        with st.spinner("Menghubungi server..."):
            st.session_state["session"] = login(username.strip(), password)
    except LoginError as exc:
        st.error(str(exc))
    except requests.RequestException as exc:
        st.error(f"Server tidak bisa dihubungi ({type(exc).__name__}). Coba lagi nanti.")
    else:
        st.rerun()


def dashboard():
    session = st.session_state["session"]
    with st.sidebar:
        st.header("Pengaturan")
        interval = st.select_slider("Refresh tiap (detik)", [30, 60, 120, 300], value=60)
        search = st.text_input("Cari nama kapal")
        moving_only = st.checkbox("Hanya yang bergerak (≥ 0,5 knot)")
        show_labels = st.checkbox("Tampilkan nama kapal", value=True)
        shown_layers = st.multiselect(
            "Layer tambahan", list(GEOJSON_LAYERS), default=["Dermaga"])
        st.button("Keluar", on_click=logout)

    st.title("Monitor Kapal Merak–Bakauheni")

    @st.fragment(run_every=interval)
    def live():
        try:
            df = fetch_ships(session)
        except SessionExpired:
            logout("Sesi habis. Silakan masuk lagi.")
            st.rerun()
        except requests.RequestException as exc:
            st.error(f"Data gagal diambil ({type(exc).__name__}). Dicoba lagi otomatis.")
            return

        if search:
            df = df[df["vname"].str.contains(search, case=False, regex=False)]
        if moving_only:
            df = df[df["sog"] >= 0.5]

        total, moving, merak, bakauheni = st.columns(4)
        total.metric("Kapal", len(df))
        moving.metric("Bergerak", int((df["sog"] >= 0.5).sum()))
        merak.metric("Tujuan Merak", int((df["destination"].str.lower() == "merak").sum()))
        bakauheni.metric(
            "Tujuan Bakauheni", int((df["destination"].str.lower() == "bakauheni").sum()))

        st.pydeck_chart(build_map(df, session, shown_layers, show_labels), key="peta")
        st.caption(
            "Warna: merah < 9 knot, kuning 9–10, hijau 10–15, biru ≥ 15. "
            "Garis menunjukkan perkiraan gerak 6 menit ke depan. "
            "Bukan untuk navigasi.")

        table = df.drop(columns=["shipid", "msgtimems"])
        st.dataframe(table, hide_index=True, column_config={
            "vname": "Nama", "mmsi": "MMSI", "imo": "IMO", "length": "Panjang (m)",
            "sog": "Kecepatan (knot)", "cog": "Arah (°)", "thead": "Haluan (°)",
            "navstate": "Status", "destination": "Tujuan", "msgtime": "Waktu data",
            "umur_menit": "Umur data (menit)",
        })
        st.download_button(
            "Unduh CSV", table.to_csv(index=False).encode("utf-8-sig"),
            "posisi_kapal.csv", "text/csv")

    live()
    st.caption("Data posisi kapal bersumber dari sistem pelacakan resmi pemerintah.")


st.set_page_config(page_title="Monitor Kapal", page_icon="🚢", layout="wide")
if "session" in st.session_state:
    dashboard()
else:
    login_page()
