# Sistem Klasifikasi Objek Habitat Bentik

Aplikasi Streamlit untuk mengenali alga, karang, lamun, dan substrat pasir dari foto bawah air.
Model: EfficientNet-B0 berbasis transfer learning (Model non CLAHE).

Foto yang tidak dikenali ditandai "Bukan objek bentik". Pemeriksaannya ada dua: keyakinan model minimal 60%,
dan kemiripan ciri foto dengan foto latih. Batasnya tersimpan di `model/aturan.json`.

## Menjalankan di laptop (Python 3.12)

    pip install -r requirements.txt
    streamlit run app.py
