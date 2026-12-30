"""Sistem Klasifikasi Objek Habitat Bentik (EfficientNet-B0, Model non CLAHE)."""
import html
import json
import threading
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ai_edge_litert.interpreter import Interpreter

FOLDER_MODEL = Path(__file__).parent / "model"
UKURAN = 224

st.set_page_config(page_title="Sistem Klasifikasi Objek Habitat Bentik", layout="wide")


# ---------------------------------------------------------------- Model
@st.cache_resource(show_spinner="Menyiapkan model...")
def muat_model():
    """Memuat model, ciri foto latih, dan batas pengenalan. Dijalankan sekali saja."""
    model = Interpreter(model_path=str(FOLDER_MODEL / "model_non_clahe.tflite"), num_threads=2)
    model.allocate_tensors()
    ciri_latih = np.load(FOLDER_MODEL / "ciri_latih.npy").astype(np.float32)
    aturan = json.loads((FOLDER_MODEL / "aturan.json").read_text(encoding="utf-8"))
    penjaga = np.load(FOLDER_MODEL / "penjaga.npy")          # pembeda bentik dan bukan bentik (rumput, tanaman darat, hewan, benda)
    return model, ciri_latih, aturan, penjaga, threading.Lock()


def baca_foto(isi):
    """Byte berkas menjadi citra RGB. Hasil None berarti berkas tidak dapat dibaca."""
    if not isi:
        return None
    bgr = cv2.imdecode(np.frombuffer(isi, np.uint8), cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def klasifikasi(rgb):
    """Mengembalikan nama kelas, atau None bila foto bukan objek bentik."""
    model, ciri_latih, aturan, penjaga, kunci = muat_model()
    # Prapemrosesan sama dengan saat pelatihan: resize langsung ke 224x224, piksel tetap 0-255
    x = cv2.resize(rgb, (UKURAN, UKURAN), interpolation=cv2.INTER_AREA).astype(np.float32)[None]
    with kunci:                                             # satu model dipakai bergantian oleh semua pengguna
        model.set_tensor(model.get_input_details()[0]["index"], x)
        model.invoke()
        keluaran = [model.get_tensor(d["index"])[0].copy() for d in model.get_output_details()]
    probabilitas = next(k for k in keluaran if k.size == len(aturan["kelas"]))
    ciri = next(k for k in keluaran if k.size == ciri_latih.shape[1])

    ciri = ciri / (np.linalg.norm(ciri) + 1e-12)
    peluang_bentik = 1 / (1 + np.exp(-(float(ciri @ penjaga[:-1]) + float(penjaga[-1]))))
    kemiripan = float(np.sort(ciri_latih @ ciri)[-aturan["jumlah_tetangga"]:].mean())
    dikenali = (peluang_bentik >= 0.5                                    # 1. lolos penjaga bentik
                and probabilitas.max() >= aturan["batas_keyakinan"]      # 2. model cukup yakin
                and kemiripan >= aturan["batas_kemiripan"])              # 3. cirinya mirip foto latih
    if not dikenali:
        return None
    return aturan["kelas"][int(probabilitas.argmax())]


# ---------------------------------------------------------------- Tampilan
st.markdown("""
<style>
[data-testid="stHeader"], [data-testid="stToolbar"], footer {display: none}
.stApp {background: #ffffff}
[data-testid="stMarkdownContainer"] {margin-bottom: 0}
[data-testid="stMainBlockContainer"] {padding: 0; max-width: 100%}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {gap: 0}
.kepala {background: #0b3f48; color: #fff; padding: 24px 32px}
.kepala .judul {margin: 0; padding: 0; font-size: 34px; line-height: 1.2; font-weight: 700; color: #fff}
.kepala .ket {margin: 4px 0 0; font-size: 18px; color: #d7e8ea}
.st-key-panel {background: #eaf3f4; padding: 32px; min-height: calc(100vh - 118px); gap: 12px}
.st-key-pratinjau {padding: 32px 48px; gap: 20px}
.label {font-size: 16px; font-weight: 600; color: #12303a; margin: 0 0 8px}
.kotak {border-radius: 8px; padding: 16px 20px; margin-bottom: 12px}
.kotak.kosong {background: #fff; border: 1px solid #b9cfd3; color: #4a646c; font-size: 17px}
.kotak.kenal {background: #0b6570; color: #fff; font-size: 32px; line-height: 1.2; font-weight: 700}
.kotak.asing {background: #9a3b06; color: #fff; font-size: 26px; line-height: 1.2; font-weight: 700}
.kelas {border-top: 1px solid #b9cfd3; padding-top: 24px; margin-top: 16px}
.kelas ul {list-style: none; margin: 0; padding: 0; display: grid; gap: 8px}
.kelas li {background: #fff; border: 1px solid #b9cfd3; border-radius: 8px; padding: 9px 14px; margin: 0; font-size: 17px; color: #12303a}
.kelas-ponsel {display: none}
.area {border: 2px dashed #a9c3c8; border-radius: 12px; background: #f7fafa; min-height: 480px; display: flex; flex-direction: column;
  align-items: center; justify-content: center; gap: 10px; text-align: center; padding: 24px; color: #4a646c; font-size: 17px}
.area b {font-size: 20px; color: #12303a}
.notif {background: #fdeee3; border: 1px solid #d98a57; border-radius: 12px; padding: 18px 24px; color: #6b2a05; font-size: 17px; line-height: 1.5}
.notif b {display: block; font-size: 22px; line-height: 1.3; margin-bottom: 4px}
.nama {color: #4a646c; font-size: 16px; overflow-wrap: anywhere}
.st-key-pratinjau [data-testid="stImage"] img {border-radius: 12px; max-height: 68vh; width: auto; max-width: 100%}

/* Tombol unggah bawaan Streamlit dijadikan tombol "Pilih Gambar", sebelum maupun sesudah foto dipilih */
[data-testid="stFileUploaderDropzone"] {padding: 0; background: transparent; border: 0; min-height: 0; display: block}
[data-testid="stFileUploaderDropzoneInstructions"], [data-testid="stFileChip"] {display: none !important}
[data-testid="stFileUploaderDropzone"] > span, [data-testid="stFileUploaderDropzone"] > div,
[data-testid="stFileChips"], [data-testid="stFileChips"] > div {display: block; width: 100%; max-width: none; padding: 0; margin: 0}
[data-testid="stFileUploaderDropzone"] button {width: 100%; max-width: none; height: 52px; margin: 0; border: 1px solid #0b6570; border-radius: 8px; background: #fff; font-size: 0}
[data-testid="stFileUploaderDropzone"] button > * {display: none}
[data-testid="stFileUploaderDropzone"] button::after {content: "Pilih Gambar"; font-size: 17px; font-weight: 600; color: #0b6570}
[data-testid="stFileUploaderDropzone"] button:hover {background: #dcebed}
.st-key-klasifikasi button {min-height: 52px; border: 0; border-radius: 8px; background: #0b6570; color: #fff}
.st-key-klasifikasi button p {font-size: 17px; font-weight: 600}
.st-key-klasifikasi button:hover {background: #084b54; color: #fff}
.st-key-klasifikasi button:disabled {background: #c9d8db; color: #40575e}

@media (max-width: 640px) {
  .kepala {padding: 20px}
  .kepala .judul {font-size: 23px; line-height: 1.25}
  .kepala .ket {font-size: 16px}
  .st-key-panel {min-height: 0; padding: 20px}
  .st-key-pratinjau {padding: 20px}
  .area {min-height: 240px}
  .kelas-desktop {display: none}
  .kelas-ponsel {display: block; border: 0; padding: 0; margin: 0}
  .kelas-ponsel ul {grid-template-columns: 1fr 1fr}
  .kelas-ponsel li {background: #eaf3f4}
}
</style>
<div class="kepala">
<div class="judul" role="heading" aria-level="1">Sistem Klasifikasi Objek Habitat Bentik</div>
<div class="ket">Mengenali objek habitat bentik dari foto bawah air.</div>
</div>
""", unsafe_allow_html=True)


def daftar_kelas(jenis):
    butir = "".join(f"<li>{k}</li>" for k in ("Alga", "Karang", "Lamun", "Substrat Pasir"))
    st.markdown(f'<div class="kelas kelas-{jenis}"><div class="label">Kelas yang dapat dideteksi</div><ul>{butir}</ul></div>',
                unsafe_allow_html=True)


kiri, kanan = st.columns([1, 3], gap=None)

with kiri, st.container(key="panel"):
    tempat_hasil = st.empty()
    berkas = st.file_uploader("Pilih Gambar", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    if berkas is None:
        st.markdown('<div class="nama">Format JPG, JPEG, atau PNG</div>', unsafe_allow_html=True)
    foto = baca_foto(berkas.getvalue()) if berkas else None
    # Hasil lama dihapus begitu foto diganti
    if st.session_state.get("id_foto") != (berkas.file_id if berkas else None):
        st.session_state.id_foto = berkas.file_id if berkas else None
        st.session_state.hasil = "kosong"
    if st.button("Klasifikasi", key="klasifikasi", width="stretch", disabled=foto is None):
        with st.spinner("Memproses foto..."):
            st.session_state.hasil = klasifikasi(foto)
    daftar_kelas("desktop")

hasil = st.session_state.get("hasil", "kosong")
if hasil == "kosong":
    gaya, isi = "kosong", "Belum ada hasil"
elif hasil is None:
    gaya, isi = "asing", "Tidak terdeteksi"
else:
    gaya, isi = "kenal", hasil
tempat_hasil.markdown(f'<div class="label">Output kelas</div><div class="kotak {gaya}" role="status">{isi}</div>', unsafe_allow_html=True)

with kanan, st.container(key="pratinjau"):
    if berkas is None:
        st.markdown('<div class="area"><b>Foto akan tampil di sini</b>Tekan "Pilih Gambar" untuk memulai</div>', unsafe_allow_html=True)
    elif foto is None:
        st.markdown('<div class="notif" role="alert"><b>Foto tidak dapat dibaca</b>Berkas mungkin rusak. Pilih foto lain dengan format JPG atau PNG.</div>',
                    unsafe_allow_html=True)
    else:
        if hasil is None:
            st.markdown('<div class="notif" role="alert"><b>Bukan objek bentik</b>Foto ini tidak dikenali sebagai alga, karang, lamun, atau substrat pasir. '
                        'Coba gunakan foto lain yang objeknya terlihat lebih dekat dan jelas.</div>', unsafe_allow_html=True)
        skala = min(1.0, 1200 / max(foto.shape[:2]))
        st.image(cv2.resize(foto, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA) if skala < 1 else foto)
        st.markdown(f'<div class="nama">{html.escape(berkas.name)}</div>', unsafe_allow_html=True)
    daftar_kelas("ponsel")
