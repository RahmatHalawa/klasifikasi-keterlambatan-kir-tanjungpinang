# Klasifikasi Potensi Keterlambatan Uji Berkala Kendaraan Bermotor (Decision Tree) - UPT PKB Kota Tanjungpinang

Project akhir mata kuliah Penambangan Data, Teknik Informatika, Universitas Maritim Raja Ali Haji, 2026.

Tim:
- 2401020130 - Rahmat Sucipto Halawa (Ketua)
- 2401020101 - Ferdian Fahrul Hamzahri
- 2401020163 - Saif Alif Abyan
- 2401020085 - Kevin Brian Rizky

## Ringkasan
Model Decision Tree (CART, scikit-learn) untuk mengklasifikasikan potensi keterlambatan uji KIR menjadi RENDAH, SEDANG, dan TINGGI berdasarkan profil pemilik dan operasional kendaraan. Data berasal dari UPT PKB Kota Tanjungpinang dan sudah disamarkan (plat, nama, alamat, nomor rangka, nomor mesin, nomor uji diganti kode konsisten).

Hasil: akurasi data uji 0,462 (pembanding 0,431), akurasi cross-validation 0,361 (pembanding 0,426). Model belum terbukti lebih baik daripada tebakan kelas terbanyak; hasil prediksi dipakai sebagai indikasi awal. Rincian lengkap ada di laporan akhir.

## Urutan menjalankan
```
pip install pandas numpy scikit-learn matplotlib openpyxl
python samarkan.py             # data asli -> data mentah samaran (data asli tidak disertakan di repo)
python cek_samaran.py          # cek konsistensi samaran
python preprocessing_kir.py    # pembersihan, label, one-hot, pembagian data
python model_decision_tree.py  # pelatihan, evaluasi, aturan IF-THEN, prediksi
python buat_dashboard.py       # dashboard_kir.html
```
`samarkan.py` dan `cek_samaran.py` membutuhkan data asli dan berkas pemetaan privat yang tidak dipublikasikan. Untuk langsung mencoba tahap berikutnya, gunakan data mentah samaran (`Mentah_2401020130.7z`) dan jalankan mulai `preprocessing_kir.py`.

## Isi repo
| File | Fungsi |
|---|---|
| samarkan.py, cek_samaran.py | Penyamaran data dan pengecekannya |
| preprocessing_kir.py | Pra-proses dan pembentukan label |
| model_decision_tree.py | Model, evaluasi, prediksi |
| buat_dashboard.py, dashboard_template.html | Pembuat dashboard |
| dashboard_kir.html | Dashboard hasil |
| hasil_evaluasi.txt, metrik.json, aturan_if_then.txt, fitur_dominan.csv, atribut_dominan.csv | Hasil model |
| hasil_prediksi.csv | Prediksi 462 kendaraan |
| pohon_keputusan.png, confusion_matrix.png | Gambar hasil |
