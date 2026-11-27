# script 3: bikin dashboard_kir.html dari hasil script 1 dan 2. jalankan: python buat_dashboard.py
import json
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

ATRIBUT = ["JENIS_PEMILIK", "KECAMATAN", "STATUS", "JENIS_KENDARAAN", "BULAN_JATUH_TEMPO"]
SINGKAT = {"TINGGI": "T", "SEDANG": "S", "RENDAH": "R"}

# baca hasil script 1 dan 2
latih = pd.read_csv("data_latih.csv")
prediksi = pd.read_csv("hasil_prediksi.csv")
atribut = pd.read_csv("atribut_dominan.csv", index_col=0).iloc[:, 0]
metrik = json.load(open("metrik.json"))
kolom_fitur = [c for c in latih.columns if c not in ("PLAT", "LABEL")]

# latih ulang pohon dengan parameter yang sama supaya bisa digambar
model = DecisionTreeClassifier(class_weight="balanced", random_state=42, **metrik["param"])
model.fit(latih[kolom_fitur], latih.LABEL)
pohon = model.tree_

# jumlah data latih per kelas di tiap simpul
jalur = model.decision_path(latih[kolom_fitur])
jumlah = {k: jalur[(latih.LABEL == k).values].sum(axis=0).A1 for k in SINGKAT}


def teks_pertanyaan(nama_kolom):
    # nama kolom jadi pertanyaan, mis. "Kecamatan: Luar Tanjungpinang?"
    atr = next(a for a in ATRIBUT if nama_kolom.startswith(a + "_"))
    return atr.replace("_", " ").capitalize() + ": " + nama_kolom[len(atr) + 1:].title() + "?"


def simpul(i):
    # satu simpul pohon beserta cabangnya
    data = {"n": int(jumlah["TINGGI"][i] + jumlah["SEDANG"][i] + jumlah["RENDAH"][i]),
            "T": int(jumlah["TINGGI"][i]), "S": int(jumlah["SEDANG"][i]), "R": int(jumlah["RENDAH"][i])}
    if pohon.children_left[i] != -1:                      # bukan daun
        data["q"] = teks_pertanyaan(kolom_fitur[pohon.feature[i]])
        data["y"] = simpul(pohon.children_right[i])       # cabang ya
        data["t"] = simpul(pohon.children_left[i])        # cabang tidak
    return data


def sebaran(kolom):
    # jumlah kendaraan per kategori dan kelas prediksi
    tabel = (prediksi.groupby([kolom, "KELAS_PREDIKSI"]).size().unstack(fill_value=0)
             .reindex(columns=list(SINGKAT), fill_value=0))
    return {kat.title(): {SINGKAT[k]: int(baris[k]) for k in SINGKAT} for kat, baris in tabel.iterrows()}


# daftar kendaraan per kelas, urut peluang tertinggi. plat sudah berupa kode samaran
daftar = []
for kelas, kolom_peluang in (("TINGGI", "PELUANG_TINGGI"), ("SEDANG", "PELUANG_SEDANG"), ("RENDAH", "PELUANG_RENDAH")):
    subset = prediksi[prediksi.KELAS_PREDIKSI == kelas].sort_values(kolom_peluang, ascending=False)
    for _, r in subset.iterrows():
        daftar.append([r.PLAT, r.KECAMATAN.title(), r.JENIS_PEMILIK.title(), r.STATUS.title(),
                       r.JENIS_KENDARAAN.title(), str(r.TGL_MATI)[:10], SINGKAT[kelas],
                       round(float(r[kolom_peluang]) * 100),
                       "Murni" if r.JENIS_PREDIKSI.startswith("murni") else "Silang"])

data_dashboard = {
    "tot": {SINGKAT[k]: int((prediksi.KELAS_PREDIKSI == k).sum()) for k in SINGKAT},
    "pem": sebaran("JENIS_PEMILIK"), "kec": sebaran("KECAMATAN"), "jen": sebaran("JENIS_KENDARAAN"),
    "tree": simpul(0),
    "attr": {a.replace("_", " ").capitalize(): round(float(v), 3) for a, v in atribut.items()},
    "cm": metrik["cm"], "rows": daftar,
}

# format angka dengan koma, 0.412 jadi 0,412
koma = lambda x: f"{x:.3f}".replace(".", ",")
dekat = metrik["akurasi"] - metrik["pembanding"] < 0.03

# kalimat peringatan, isinya tergantung akurasi dekat dengan pembanding atau tidak
catatan = f"Akurasi model pada data uji {koma(metrik['akurasi'])}, " + (
    "sama dengan atau hampir sama dengan menebak kelas terbanyak (" + koma(metrik["pembanding"]) +
    "). Profil pemilik dan operasional belum cukup menjelaskan keterlambatan pada data ini."
    if dekat else f"di atas pembanding {koma(metrik['pembanding'])}, tetapi tetap perlu dibaca hati-hati.")

# isi template html
isian = {
    "__NPRED__": str(len(prediksi)), "__NUJI__": str(metrik["n_uji"]),
    "__AKURASI__": koma(metrik["akurasi"]), "__PEMBANDING__": koma(metrik["pembanding"]),
    "__CV__": koma(metrik["cv_akurasi"]), "__F1__": koma(metrik["cv_f1"]),
    "__RECALL__": "; ".join(f"{x:.2f}".replace(".", ",") for x in metrik["recall"]),
    "__CATATAN__": catatan,
}
html = open("dashboard_template.html", encoding="utf-8").read()
for kunci, nilai in isian.items():
    html = html.replace(kunci, nilai)
html = html.replace("__DATA__", json.dumps(data_dashboard, ensure_ascii=False))

open("dashboard_kir.html", "w", encoding="utf-8").write(html)
print("dashboard_kir.html dibuat:", len(prediksi), "kendaraan")
