import os
import math
import joblib
import pandas as pd
import streamlit as st

# Konfigurasi Halaman
st.set_page_config(
    page_title="Sistem Skrining Risiko Diabetes",
    page_icon="🩺",
    layout="centered"
)

# Custom CSS untuk tema terang bersih dan kontras tinggi
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 800px;
    }
    .breadcrumb {
        color: #64748b;
        font-size: 0.92rem;
        margin-bottom: 1.2rem;
        padding-bottom: 0.7rem;
        border-bottom: 1px solid #e2e8f0;
    }
    .breadcrumb span {
        color: #0f172a;
        font-weight: 700;
    }
    .alert-box-high {
        background-color: #fef2f2;
        border: 1px solid #fca5a5;
        border-radius: 10px;
        padding: 14px 18px;
        color: #b91c1c;
        font-weight: 700;
        font-size: 1.05rem;
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 12px;
    }
    .alert-box-med {
        background-color: #fffbeb;
        border: 1px solid #fcd34d;
        border-radius: 10px;
        padding: 14px 18px;
        color: #b45309;
        font-weight: 700;
        font-size: 1.05rem;
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 12px;
    }
    .alert-box-low {
        background-color: #ecfdf5;
        border: 1px solid #6ee7b7;
        border-radius: 10px;
        padding: 14px 18px;
        color: #047857;
        font-weight: 700;
        font-size: 1.05rem;
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 12px;
    }
    .factor-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 9px 0;
        border-bottom: 1px solid #e2e8f0;
        font-size: 0.95rem;
    }
    .factor-left {
        color: #1e293b;
    }
    .factor-right {
        font-weight: 600;
        color: #334155;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 1.3rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Load Artefak Model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_potensi_diabetes_8fitur_v3.joblib")

@st.cache_resource
def load_artefak():
    return joblib.load(MODEL_PATH)

try:
    artefak = load_artefak()
    model = artefak["model"]
    fitur_8 = artefak["features"]
    threshold = artefak.get("threshold", 0.50)
except Exception as e:
    st.error(f"Gagal memuat file model: {e}")
    st.stop()

# Inisialisasi State Halaman
if "halaman" not in st.session_state:
    st.session_state.halaman = "input"
if "hasil_prediksi" not in st.session_state:
    st.session_state.hasil_prediksi = None

# Fungsi SVG Semi-Circle Gauge (Tanpa Baris Kosong/Indentasi agar Tidak Dianggap Code Block)
def render_gauge_svg(persen, threshold_persen=50):
    if persen >= threshold_persen:
        warna = "#dc2626"  # Merah
    elif persen >= 30:
        warna = "#d97706"  # Kuning/Oranye
    else:
        warna = "#059669"  # Hijau

    cx, cy, r = 95, 95, 70
    total_arc = math.pi * r
    filled_arc = (min(max(persen, 0), 100) / 100.0) * total_arc

    theta = math.pi * (1.0 - (min(max(threshold_persen, 0), 100) / 100.0))
    x_in = cx + (r - 8) * math.cos(theta)
    y_in = cy - (r - 8) * math.sin(theta)
    x_out = cx + (r + 14) * math.cos(theta)
    y_out = cy - (r + 14) * math.sin(theta)

    text_x = x_out + 6
    text_y = y_out + 4

    svg = (
        f'<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding-top:2px;">'
        f'<svg width="265" height="125" viewBox="0 0 265 125">'
        f'<path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" fill="none" stroke="#e2e8f0" stroke-width="15" stroke-linecap="butt"/>'
        f'<path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" fill="none" stroke="{warna}" stroke-width="15" stroke-dasharray="{filled_arc:.1f} {total_arc:.1f}" stroke-linecap="butt"/>'
        f'<line x1="{x_in:.1f}" y1="{y_in:.1f}" x2="{x_out:.1f}" y2="{y_out:.1f}" stroke="#475569" stroke-width="2" stroke-linecap="round"/>'
        f'<text x="{text_x:.1f}" y="{text_y:.1f}" text-anchor="start" font-size="11.5" font-weight="600" fill="#334155" font-family="sans-serif">Ambang Batas: {threshold_persen:.0f}%</text>'
        f'<text x="{cx}" y="{cy - 8}" text-anchor="middle" font-size="30" font-weight="800" fill="{warna}" font-family="sans-serif">{persen:.0f}%</text>'
        f'<text x="{cx}" y="{cy + 13}" text-anchor="middle" font-size="11" font-weight="600" fill="#64748b" font-family="sans-serif">Probabilitas Risiko</text>'
        f'</svg>'
        f'</div>'
    )
    return svg

# Fungsi Analisis Faktor Pemicu Utama
def analisis_faktor_pemicu(data_input, model_rf, daftar_fitur):
    importances = dict(zip(daftar_fitur, model_rf.feature_importances_))
    evaluasi_fitur = []

    fbs = data_input["FastingBloodSugar"]
    if fbs >= 126:
        evaluasi_fitur.append(("FastingBloodSugar", f"Glukosa Puasa: {fbs:.0f} mg/dL", "Tinggi", "🔴", 3))
    elif fbs >= 100:
        evaluasi_fitur.append(("FastingBloodSugar", f"Glukosa Puasa: {fbs:.0f} mg/dL", "Pradiabetes", "🟡", 2))
    else:
        evaluasi_fitur.append(("FastingBloodSugar", f"Glukosa Puasa: {fbs:.0f} mg/dL", "Normal", "🟢", 1))

    bmi = data_input["BMI"]
    if bmi >= 30:
        evaluasi_fitur.append(("BMI", f"BMI: {bmi:.1f} kg/m²", "Obesitas", "🔴", 3))
    elif bmi >= 25:
        evaluasi_fitur.append(("BMI", f"BMI: {bmi:.1f} kg/m²", "Berlebih", "🟡", 2))
    else:
        evaluasi_fitur.append(("BMI", f"BMI: {bmi:.1f} kg/m²", "Normal", "🟢", 1))

    dbp = data_input["DiastolicBP"]
    if dbp >= 90:
        evaluasi_fitur.append(("DiastolicBP", f"Tekanan Diastolik: {dbp:.0f} mmHg", "Tinggi", "🔴", 3))
    elif dbp >= 80:
        evaluasi_fitur.append(("DiastolicBP", f"Tekanan Diastolik: {dbp:.0f} mmHg", "Waspada", "🟡", 2))
    else:
        evaluasi_fitur.append(("DiastolicBP", f"Tekanan Diastolik: {dbp:.0f} mmHg", "Normal", "🟢", 1))

    hyp = data_input["Hypertension"]
    if hyp == 1:
        evaluasi_fitur.append(("Hypertension", "Riwayat Hipertensi: Ya", "Faktor Risiko", "🟡", 2))
    else:
        evaluasi_fitur.append(("Hypertension", "Riwayat Hipertensi: Tidak", "Aman", "🟢", 1))

    uri = data_input["FrequentUrination"]
    if uri == 1:
        evaluasi_fitur.append(("FrequentUrination", "Sering Buang Air Kecil: Ya", "Gejala Risiko", "🔴", 3))
    else:
        evaluasi_fitur.append(("FrequentUrination", "Sering Buang Air Kecil: Tidak", "Tidak Ada", "🟢", 1))

    act = data_input["PhysicalActivity"]
    if act < 1.5:
        evaluasi_fitur.append(("PhysicalActivity", f"Aktivitas Fisik: {act:.1f} jam/mgg", "Kurang Aktif", "🟡", 2))
    else:
        evaluasi_fitur.append(("PhysicalActivity", f"Aktivitas Fisik: {act:.1f} jam/mgg", "Cukup Aktif", "🟢", 1))

    slp = data_input["SleepQuality"]
    if slp <= 5.0:
        evaluasi_fitur.append(("SleepQuality", f"Kualitas Tidur: {slp:.1f}/10", "Kurang Baik", "🟡", 2))
    else:
        evaluasi_fitur.append(("SleepQuality", f"Kualitas Tidur: {slp:.1f}/10", "Baik", "🟢", 1))

    alc = data_input["AlcoholConsumption"]
    if alc >= 10.0:
        evaluasi_fitur.append(("AlcoholConsumption", f"Konsumsi Alkohol: {alc:.1f} unit/mgg", "Tinggi", "🟡", 2))
    else:
        evaluasi_fitur.append(("AlcoholConsumption", f"Konsumsi Alkohol: {alc:.1f} unit/mgg", "Rendah", "🟢", 1))

    evaluasi_fitur.sort(key=lambda x: (x[4], importances.get(x[0], 0)), reverse=True)
    return evaluasi_fitur[:4]

# ==============================================================================
# HALAMAN 1: FORMULIR SKRINING (INPUT)
# ==============================================================================
if st.session_state.halaman == "input":
    st.markdown('<div class="breadcrumb">Beranda &nbsp;/&nbsp; <span>Skrining Baru</span></div>', unsafe_allow_html=True)
    st.subheader("Formulir Skrining Risiko Diabetes")
    st.caption("Masukkan 8 parameter kesehatan di bawah ini dengan benar untuk analisis berbasis AI")

    with st.form("form_skrining_diabetes"):
        # Baris 1
        r1_col1, r1_col2 = st.columns(2)
        with r1_col1:
            fasting_blood_sugar = st.number_input(
                "Kadar Glukosa Puasa (mg/dL)",
                min_value=50.0, max_value=400.0, value=95.0, step=1.0,
                help="Normal: 70–99 mg/dL | Pradiabetes: 100–125 mg/dL | Tinggi: ≥ 126 mg/dL"
            )
        with r1_col2:
            bmi = st.number_input(
                "Indeks Massa Tubuh / BMI (kg/m²)",
                min_value=12.0, max_value=60.0, value=23.5, step=0.1,
                help="Normal: 18.5–24.9 kg/m² | Berlebih: ≥ 25 kg/m²"
            )

        # Baris 2
        r2_col1, r2_col2 = st.columns(2)
        with r2_col1:
            diastolic_bp = st.number_input(
                "Tekanan Darah Diastolik (mmHg)",
                min_value=40.0, max_value=140.0, value=80.0, step=1.0,
                help="Angka bawah tekanan darah (Normal < 80 mmHg)"
            )
        with r2_col2:
            physical_activity = st.number_input(
                "Aktivitas Fisik (jam/minggu)",
                min_value=0.0, max_value=10.0, value=3.0, step=0.5,
                help="Total durasi olahraga sedang/berat per minggu"
            )

        # Baris 3
        r3_col1, r3_col2 = st.columns(2)
        with r3_col1:
            hypertension = st.selectbox(
                "Riwayat Hipertensi",
                options=[0, 1],
                format_func=lambda x: "Ada (Riwayat Tekanan Darah Tinggi)" if x == 1 else "Tidak Ada"
            )
        with r3_col2:
            frequent_urination = st.selectbox(
                "Sering Buang Air Kecil (Poliuria)",
                options=[0, 1],
                format_func=lambda x: "Ya (Sering / Terutama Malam Hari)" if x == 1 else "Tidak"
            )

        # Baris 4
        r4_col1, r4_col2 = st.columns(2)
        with r4_col1:
            alcohol_consumption = st.number_input(
                "Konsumsi Alkohol (unit/minggu)",
                min_value=0.0, max_value=30.0, value=0.0, step=0.5
            )
        with r4_col2:
            sleep_quality = st.number_input(
                "Kualitas Tidur (Skala 1 – 10)",
                min_value=1.0, max_value=10.0, value=7.0, step=0.5,
                help="1 = Sangat buruk, 10 = Sangat nyenyak"
            )

        st.write("")
        submitted = st.form_submit_button("✔ Analisis Risiko Diabetes", type="primary", use_container_width=True)

        if submitted:
            input_dict = {
                "FastingBloodSugar": fasting_blood_sugar,
                "Hypertension": hypertension,
                "FrequentUrination": frequent_urination,
                "AlcoholConsumption": alcohol_consumption,
                "BMI": bmi,
                "PhysicalActivity": physical_activity,
                "DiastolicBP": diastolic_bp,
                "SleepQuality": sleep_quality
            }
            df_input = pd.DataFrame([input_dict])[fitur_8]
            prob = float(model.predict_proba(df_input)[0, 1])

            st.session_state.hasil_prediksi = {
                "input": input_dict,
                "probabilitas": prob,
                "persen": round(prob * 100, 1),
                "threshold_persen": round(threshold * 100, 0)
            }
            st.session_state.halaman = "output"
            st.rerun()

# ==============================================================================
# HALAMAN 2: HASIL PREDIKSI (OUTPUT)
# ==============================================================================
elif st.session_state.halaman == "output" and st.session_state.hasil_prediksi is not None:
    res = st.session_state.hasil_prediksi
    persen = res["persen"]
    thresh_p = res["threshold_persen"]

    st.markdown('<div class="breadcrumb">Beranda &nbsp;/&nbsp; <span>Hasil Analisis</span></div>', unsafe_allow_html=True)

    col_status, col_gauge = st.columns([1.4, 1])

    with col_status:
        if persen >= thresh_p:
            st.markdown('<div class="alert-box-high">⚠️ RISIKO TINGGI TERDETEKSI</div>', unsafe_allow_html=True)
            st.write(
                f"Profil kesehatan Anda menunjukkan probabilitas risiko **{persen:.0f}%**, "
                f"di atas ambang batas **{thresh_p:.0f}%**."
            )
        elif persen >= 30:
            st.markdown('<div class="alert-box-med">⚡ RISIKO SEDANG (WASPADA)</div>', unsafe_allow_html=True)
            st.write(
                f"Profil kesehatan Anda menunjukkan probabilitas risiko **{persen:.0f}%**, "
                f"mendekati ambang batas **{thresh_p:.0f}%**."
            )
        else:
            st.markdown('<div class="alert-box-low">✅ RISIKO RENDAH TERDETEKSI</div>', unsafe_allow_html=True)
            st.write(
                f"Profil kesehatan Anda menunjukkan probabilitas risiko **{persen:.0f}%**, "
                f"berada di bawah ambang batas **{thresh_p:.0f}%**."
            )

    with col_gauge:
        st.markdown(render_gauge_svg(persen, thresh_p), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Faktor Pemicu Utama (Kontributor Terbesar)</div>', unsafe_allow_html=True)
    top_faktor = analisis_faktor_pemicu(res["input"], model, fitur_8)

    for _, label_kiri, status_kanan, ikon, _ in top_faktor:
        st.markdown(
            f'<div class="factor-row"><div class="factor-left">• {label_kiri}</div><div class="factor-right">{status_kanan} {ikon}</div></div>',
            unsafe_allow_html=True
        )

    st.markdown('<div class="section-title">Rekomendasi Tindak Lanjut</div>', unsafe_allow_html=True)
    if persen >= thresh_p:
        st.markdown("🩺 Konsultasi Dokter & Tes Laboratorium (HbA1c / Glukosa Darah Vena)")
        st.markdown("🥗 Atur Pola Makan Rendah Gula & Aktivitas Fisik Rutin Minimal 150 Menit/Minggu")
    elif persen >= 30:
        st.markdown("📋 Pantau Kadar Gula Darah & Tekanan Darah Secara Berkala")
        st.markdown("🏃 Tingkatkan Aktivitas Fisik & Perbaiki Kualitas Tidur")
    else:
        st.markdown("🥗 Pertahankan Pola Makan Seimbang & Berat Badan Ideal")
        st.markdown("🏃 Lanjutkan Rutinitas Olahraga & Pemeriksaan Kesehatan Tahunan")

    st.write("")
    st.caption(
        "Catatan: Hasil skrining awal berbasis model Random Forest (8 fitur non-lab) ini bukan diagnosis medis resmi."
    )
    st.write("")

    if st.button("🔄 Skrining Ulang", type="primary", use_container_width=True):
        st.session_state.halaman = "input"
        st.rerun()