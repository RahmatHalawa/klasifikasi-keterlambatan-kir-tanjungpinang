# script 1: pra-proses data kir. jalankan: python preprocessing_kir.py (setelah samarkan.py)
import re
import pandas as pd
from sklearn.model_selection import train_test_split

FILE_BELUM = "mentah_belum_uji_samaran.csv"   # hasil samarkan.py
FILE_LULUS = "mentah_lulus_uji_samaran.csv"

TANGGAL_ACUAN = pd.Timestamp("2026-10-15")   # tanggal cetak data
BATAS_SEDANG = 30        # telat 1-30 hari sedang, lebih dari itu tinggi (asumsi peneliti)
MODE_LABEL = "riwayat"   # "riwayat" atau "gabungan"
BATAS_TIDAK_AKTIF = 365  # hari setelah jatuh tempo tanpa uji dianggap tidak aktif (aturan UPT PKB)
KELUARKAN_AKTIF_KEMBALI = True   # tidak aktif lalu uji lagi, dikeluarkan dari label
ABAIKAN_UJI_BERDEKATAN = True    # uji yang disusul uji lain kurang dari 30 hari dianggap tidak lulus, diabaikan
BATAS_UJI_BERDEKATAN = 30        # hari
UKURAN_UJI = 0.2         # data uji 20%
SEED = 42                # supaya hasil selalu sama


def normalisasi_plat(seri):
    # hapus spasi, samakan huruf besar
    return seri.astype(str).str.upper().str.replace(r"\s+", "", regex=True)


def ke_tanggal_ddmmyyyy(seri):
    # nol di depan hilang di excel (1072025), isi lagi sebelum diubah ke tanggal
    return pd.to_datetime(seri.astype(str).str.zfill(8), format="%d%m%Y", errors="coerce")


def bersihkan_kecamatan(teks):
    # samakan ejaan kecamatan
    if pd.isna(teks) or str(teks).strip() in ("", "-"):
        return "TIDAK DIKETAHUI"
    t = re.sub(r"\s+", " ", str(teks).upper().strip())
    if "BUKIT BESTARI" in t:
        return "BUKIT BESTARI"
    if "TIMUR" in t and ("TPI" in t or "PINANG" in t):
        return "TANJUNGPINANG TIMUR"
    if "BARAT" in t and ("TPI" in t or "PINANG" in t):
        return "TANJUNGPINANG BARAT"
    if "KOTA" in t and ("TPI" in t or "PINANG" in t) and "BATAM" not in t:
        return "TANJUNGPINANG KOTA"
    return "LUAR TANJUNGPINANG"      # batam, lingga, bintan, dll


def jenis_pemilik(kode):
    # nama sudah jadi kode, awalan B = badan usaha, P = perorangan
    return "BADAN USAHA" if re.fullmatch(r"B\d+", str(kode)) else "PERORANGAN"


def bersihkan_status(teks):
    # selain umum dianggap tidak umum
    if pd.isna(teks):
        return "TIDAK DIKETAHUI"
    return "UMUM" if str(teks).upper().strip() == "UMUM" else "TIDAK UMUM"


def kelompok_kendaraan(teks):
    # kelompokkan jenis kendaraan, yang paling spesifik dicek dulu
    t = str(teks).upper()
    if "BUS" in t:
        return "BUS"
    if "TANGKI" in t:
        return "TANGKI"
    if "DUMP" in t:
        return "DUMP TRUCK"
    if any(k in t for k in ("BOX", "TERTUTUP", "BLIND VAN", "FREEZER")):
        return "BOX / BAK TERTUTUP"
    if "DOUBLE" in t or "CABIEN" in t or "CABIN" in t:
        return "DOUBLE CABIN"
    if "LIGHT" in t or "L. TRUCK" in t:
        return "LIGHT TRUCK"
    if "PICK" in t:
        return "PICK UP"
    if "TRUCK" in t:
        return "TRUCK"
    return "BAK TERBUKA LAINNYA"


def hitung_riwayat_telat(lulus):
    # telat = tanggal uji dikurangi masa berlaku uji sebelumnya, ambil yang terbesar per kendaraan
    lulus = lulus.sort_values(["PLAT", "TGL_UJI"]).copy()
    lulus["MASA_BERLAKU_SEBELUMNYA"] = lulus.groupby("PLAT")["MASA_BERLAKU"].shift()
    lulus["HARI_TELAT"] = (lulus["TGL_UJI"] - lulus["MASA_BERLAKU_SEBELUMNYA"]).dt.days
    riwayat = lulus.dropna(subset=["HARI_TELAT"])
    return riwayat.groupby("PLAT")["HARI_TELAT"].max().rename("TELAT_RIWAYAT_MAKS")


def beri_label(hari):
    if pd.isna(hari):
        return None
    if hari <= 0:
        return "RENDAH"
    if hari <= BATAS_SEDANG:
        return "SEDANG"
    return "TINGGI"


def main():
    laporan = []

    # baca data samaran
    belum = pd.read_csv(FILE_BELUM, dtype=str)
    lulus = pd.read_csv(FILE_LULUS, dtype=str)
    laporan += [f"Data belum uji awal  : {len(belum)} baris",
                f"Data lulus uji awal  : {len(lulus)} baris"]

    # bersihkan plat dan tanggal, buang duplikat
    belum["PLAT"] = normalisasi_plat(belum["NO. KEND"])   # sudah berupa kode samaran
    belum["TGL_MATI"] = pd.to_datetime(belum["TGL MATI"], format="%d-%m-%Y", errors="coerce")
    n_dup_belum = int(belum.duplicated("PLAT").sum())
    n_tgl_rusak = int(belum["TGL_MATI"].isna().sum())
    belum = belum.drop_duplicates("PLAT").dropna(subset=["TGL_MATI"])

    lulus["PLAT"] = normalisasi_plat(lulus["NO TNBK"])
    lulus["TGL_UJI"] = ke_tanggal_ddmmyyyy(lulus["TANGGAL UJI"])
    lulus["MASA_BERLAKU"] = ke_tanggal_ddmmyyyy(lulus["MASA BERLAKU"])
    n_tgl_rusak_lulus = int(lulus[["TGL_UJI", "MASA_BERLAKU"]].isna().any(axis=1).sum())
    n_dup_lulus = int(lulus.duplicated(["PLAT", "TGL_UJI"]).sum())
    lulus = lulus.dropna(subset=["TGL_UJI", "MASA_BERLAKU"]).drop_duplicates(["PLAT", "TGL_UJI"])

    # uji awal yang disusul uji ulang dalam waktu dekat dianggap tidak lulus, jadi diabaikan
    n_uji_dekat = 0
    if ABAIKAN_UJI_BERDEKATAN:
        lulus = lulus.sort_values(["PLAT", "TGL_UJI"])
        selisih = (lulus.groupby("PLAT")["TGL_UJI"].shift(-1) - lulus["TGL_UJI"]).dt.days
        n_uji_dekat = int((selisih < BATAS_UJI_BERDEKATAN).sum())
        lulus = lulus[~(selisih < BATAS_UJI_BERDEKATAN)]

    laporan += [f"Plat ganda (belum uji) dibuang       : {n_dup_belum}",
                f"Tanggal tidak valid (belum uji)      : {n_tgl_rusak}",
                f"Tanggal tidak valid (lulus uji)      : {n_tgl_rusak_lulus}",
                f"Catatan uji ganda (lulus uji) dibuang: {n_dup_lulus}",
                f"Uji awal disusul uji ulang < {BATAS_UJI_BERDEKATAN} hari (diabaikan): {n_uji_dekat}"]

    # pilih atribut dan rapikan isinya
    df = pd.DataFrame({
        "PLAT": belum["PLAT"],
        "JENIS_PEMILIK": belum["NAMA PEMILIK"].apply(jenis_pemilik),
        "KECAMATAN": belum["KECAMATAN"].apply(bersihkan_kecamatan),
        "STATUS": belum["STATUS"].apply(bersihkan_status),
        "JENIS_KENDARAAN": belum["JENIS KEND"].apply(kelompok_kendaraan),
        "TGL_MATI": belum["TGL_MATI"],
    })
    # tanggal mati uji diambil bulannya saja
    df["BULAN_JATUH_TEMPO"] = df["TGL_MATI"].dt.month.astype(str)

    # hitung hari telat dari riwayat uji
    riwayat = hitung_riwayat_telat(lulus)
    df = df.merge(riwayat, left_on="PLAT", right_index=True, how="left")

    # telat saat ini, hanya untuk yang sudah lewat jatuh tempo
    telat_sekarang = (TANGGAL_ACUAN - df["TGL_MATI"]).dt.days
    telat_sekarang = telat_sekarang.where(telat_sekarang > 0)
    df["HARI_TELAT_SEKARANG"] = telat_sekarang
    df["TIDAK_AKTIF"] = (telat_sekarang > BATAS_TIDAK_AKTIF).astype(int)

    # mode gabungan ikut menghitung telat saat ini, mode riwayat tidak
    if MODE_LABEL == "gabungan":
        telat_dipakai = telat_sekarang.where(telat_sekarang <= BATAS_TIDAK_AKTIF)
    else:
        telat_dipakai = pd.Series(float("nan"), index=df.index)
    df["HARI_TELAT_FINAL"] = pd.concat([df["TELAT_RIWAYAT_MAKS"], telat_dipakai], axis=1).max(axis=1)
    df["LABEL"] = df["HARI_TELAT_FINAL"].apply(beri_label)

    # aktif kembali = uji ulang setelah jeda lebih dari batas tidak aktif
    df["AKTIF_KEMBALI"] = (df["TELAT_RIWAYAT_MAKS"] > BATAS_TIDAK_AKTIF).astype(int)
    n_aktif_kembali = int(df["AKTIF_KEMBALI"].sum())
    if KELUARKAN_AKTIF_KEMBALI:
        df.loc[df["AKTIF_KEMBALI"] == 1, "LABEL"] = None

    n_tanpa = int(df["LABEL"].isna().sum())
    n_tak_aktif = int(((df["LABEL"].isna()) & (df["TIDAK_AKTIF"] == 1)).sum())
    laporan += ["",
                f"Mode label                : {MODE_LABEL}  (batas Sedang/Tinggi = {BATAS_SEDANG} hari)",
                f"Jumlah kendaraan          : {len(df)}",
                f"Kendaraan berlabel        : {int(df['LABEL'].notna().sum())}",
                f"Kendaraan tanpa label     : {n_tanpa}  (tidak aktif: {n_tak_aktif}; lainnya: {n_tanpa - n_tak_aktif})",
                f"Aktif kembali (jeda > {BATAS_TIDAK_AKTIF} hari lalu uji): {n_aktif_kembali}  (dikeluarkan dari label: {KELUARKAN_AKTIF_KEMBALI})",
                "Sebaran label:", df["LABEL"].value_counts().to_string()]

    # dataset bersih: hanya kolom yang dipakai untuk data mining
    df[["PLAT", "JENIS_PEMILIK", "KECAMATAN", "STATUS", "JENIS_KENDARAAN", "TGL_MATI", "LABEL"]].to_csv("dataset_bersih.csv", index=False)
    # audit label: jejak penghitungan label, bukan untuk data mining
    df[["PLAT", "TELAT_RIWAYAT_MAKS", "HARI_TELAT_SEKARANG", "TIDAK_AKTIF", "AKTIF_KEMBALI", "LABEL"]].to_csv("audit_label.csv", index=False)

    # fitur model. hari telat dan label tidak boleh jadi fitur (bocor)
    fitur = ["JENIS_PEMILIK", "KECAMATAN", "STATUS", "JENIS_KENDARAAN"]
    if MODE_LABEL == "riwayat":
        fitur.append("BULAN_JATUH_TEMPO")   # di mode gabungan dibuang, labelnya dari tanggal yang sama
    laporan += ["", "Fitur yang dipakai model: " + ", ".join(fitur)]

    # ubah teks jadi angka (one-hot) sekali untuk semua, biar kolomnya sama
    X = pd.get_dummies(df[fitur], dtype=int)
    punya_label = df["LABEL"].notna()
    belum_jatuh_tempo = df["TGL_MATI"] > TANGGAL_ACUAN       # sasaran prediksi

    # bagi data berlabel jadi latih dan uji, proporsi kelas dijaga sama
    X_lab, y_lab = X[punya_label], df.loc[punya_label, "LABEL"]
    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X_lab, y_lab, test_size=UKURAN_UJI, random_state=SEED, stratify=y_lab)

    X_latih.assign(PLAT=df.loc[X_latih.index, "PLAT"], LABEL=y_latih).to_csv("data_latih.csv", index=False)
    X_uji.assign(PLAT=df.loc[X_uji.index, "PLAT"], LABEL=y_uji).to_csv("data_uji.csv", index=False)
    X[belum_jatuh_tempo].assign(
        PLAT=df.loc[belum_jatuh_tempo, "PLAT"],
        ADA_RIWAYAT=punya_label[belum_jatuh_tempo].astype(int)).to_csv("data_prediksi.csv", index=False)

    laporan += [f"Data latih : {len(X_latih)} | Data uji : {len(X_uji)} | Jumlah kolom fitur : {X.shape[1]}",
                f"Kendaraan belum jatuh tempo (sasaran prediksi): {int(belum_jatuh_tempo.sum())}"]

    with open("laporan_pembersihan.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(laporan))
    print("\n".join(laporan))
    print("\nSelesai. Lanjutkan dengan: python model_decision_tree.py")


if __name__ == "__main__":
    main()
