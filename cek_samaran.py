# cek samaran: bandingkan data mentah samaran dengan data asli. jalankan: python cek_samaran.py
# file ini jangan diunggah (memuat nama file asli). jalankan setelah samarkan.py dan setelah semua script selesai
import glob
import os
import re
import pandas as pd

FILE_BELUM = "data_belum_uji_kir_2025-2027.xlsx"
FILE_LULUS = "data_lulus_uji_kir_2025-2027.xlsx"
FILE_PEMETAAN = "pemetaan_PRIVAT.csv"
LABEL_ACUAN = {"SEDANG": 138, "TINGGI": 130, "RENDAH": 56}   # sebaran label yang diharapkan dari preprocessing_kir.py
# kalau ABAIKAN_UJI_BERDEKATAN = False di preprocessing_kir.py, ganti RENDAH menjadi 66

hasil = []


def cek(nama, lolos, info=""):
    hasil.append(lolos)
    print(f"[{'LOLOS' if lolos else 'GAGAL'}] {nama}" + (f"  -> {info}" if info else ""))


def samakan(seri):
    # kosong jadi teks '<kosong>', angka 2014.0 jadi 2014, supaya bisa dibandingkan
    return seri.fillna("<kosong>").astype(str).str.replace(r"\.0$", "", regex=True).values


def norm_plat(seri):
    return seri.astype(str).str.upper().str.replace(r"\s+", "", regex=True)


def norm_teks(seri):
    t = seri.astype(str).str.upper().str.replace(r"[\.,]", " ", regex=True)
    return t.str.replace(r"\s+", " ", regex=True).str.strip()


def kosong(seri):
    return seri.isna() | seri.astype(str).str.fullmatch(r"[\s\-\.]*")


def jenis_pemilik(nama):
    t = " " + re.sub(r"[\.,]", " ", str(nama).upper()) + " "
    t = re.sub(r"\s+", " ", t)
    kata = ["PT", "CV", "UD", "PD", "KOPERASI", "KOP", "YAYASAN", "DINAS",
            "BADAN", "TBK", "PERSERO", "FIRMA", "PEMKO", "PEMERINTAH"]
    return "BADAN USAHA" if any(f" {k} " in t for k in kata) else "PERORANGAN"


if not os.path.exists("mentah_belum_uji_samaran.csv") or not os.path.exists(FILE_PEMETAAN):
    raise SystemExit("file samaran atau pemetaan belum ada, jalankan samarkan.py dulu")

asli_b = pd.read_excel(FILE_BELUM, sheet_name="Data", header=0, skiprows=[1], dtype=object)
asli_l = pd.read_excel(FILE_LULUS, sheet_name="Data", dtype=object)
baca = dict(dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
sam_b = pd.read_csv("mentah_belum_uji_samaran.csv", **baca)
sam_l = pd.read_csv("mentah_lulus_uji_samaran.csv", **baca)
peta_df = pd.read_csv(FILE_PEMETAAN, dtype=str)
peta = {(j, a): k for j, a, k in zip(peta_df["JENIS_DATA"], peta_df["ASLI"], peta_df["KODE"])}

print("\n=== A. BENTUK DATA ===")
cek("Belum uji: baris dan kolom sama dengan asli", sam_b.shape == asli_b.shape, f"{sam_b.shape} vs {asli_b.shape}")
cek("Lulus uji: baris dan kolom sama dengan asli", sam_l.shape == asli_l.shape, f"{sam_l.shape} vs {asli_l.shape}")
cek("Pemetaan 1-ke-1 (tidak ada nilai atau kode ganda)",
    not peta_df.duplicated(["JENIS_DATA", "ASLI"]).any() and not peta_df["KODE"].duplicated().any())

print("\n=== B. KOLOM IDENTITAS (kode konsisten) ===")
# (data asli, data samaran, kolom, jenis kode, normalisasi)
aturan = [(asli_b, sam_b, "NO. KEND", "PLAT", norm_plat),
          (asli_b, sam_b, "NAMA PEMILIK", "PEMILIK", norm_teks),
          (asli_b, sam_b, "ALAMAT", "ALAMAT", norm_teks),
          (asli_b, sam_b, "NO. UJI", "UJI", norm_plat),
          (asli_b, sam_b, "NO CHASIS", "CHASIS", norm_plat),
          (asli_b, sam_b, "NO. MESIN", "MESIN", norm_plat),
          (asli_l, sam_l, "NO TNBK", "PLAT", norm_plat),
          (asli_l, sam_l, "NAMA PEMILIK", "PEMILIK", norm_teks),
          (asli_l, sam_l, "ALAMAT PEMILIK", "ALAMAT", norm_teks),
          (asli_l, sam_l, "NO UJI KENDARAAN", "UJI", norm_plat),
          (asli_l, sam_l, "NO KARTU", "KARTU", norm_plat)]
for asli, sam, kol, jenis, fn in aturan:
    nama = ("belum uji" if asli is asli_b else "lulus uji") + f" {kol}"
    ada = ~kosong(asli[kol])
    harapan = asli[kol].copy()
    if ada.any():
        harapan[ada] = fn(asli.loc[ada, kol]).map(lambda n: peta[(jenis, n)])
    cek(f"{nama}: tiap baris dapat kode sesuai pemetaan", (samakan(harapan) == samakan(sam[kol])).all())
    n_asli = fn(asli.loc[ada, kol]).nunique() if ada.any() else 0
    n_kode = sam.loc[ada.values, kol].nunique() if ada.any() else 0
    cek(f"{nama}: 1 nilai asli = 1 kode", n_asli == n_kode, f"{n_asli} vs {n_kode}")
    sisa = set(fn(asli.loc[ada, kol])) & set(fn(sam.loc[ada.values, kol])) if ada.any() else set()
    cek(f"{nama}: tidak ada nilai asli tersisa", not sisa)

# entitas yang sama di kedua file harus punya kode yang sama
for jenis, (kb, kl, fn) in {"PLAT": ("NO. KEND", "NO TNBK", norm_plat),
                             "PEMILIK": ("NAMA PEMILIK", "NAMA PEMILIK", norm_teks),
                             "ALAMAT": ("ALAMAT", "ALAMAT PEMILIK", norm_teks),
                             "UJI": ("NO. UJI", "NO UJI KENDARAAN", norm_plat)}.items():
    ab, al = ~kosong(asli_b[kb]), ~kosong(asli_l[kl])
    n_asli = len(set(fn(asli_b.loc[ab, kb])) & set(fn(asli_l.loc[al, kl])))
    n_kode = len(set(sam_b.loc[ab.values, kb]) & set(sam_l.loc[al.values, kl]))
    cek(f"{jenis}: yang ada di kedua file tetap cocok", n_asli == n_kode, f"{n_asli} vs {n_kode}")

print("\n=== C. KOLOM LAIN TIDAK BERUBAH ===")
identitas_b = {"NO. UJI", "NO. KEND", "NAMA PEMILIK", "ALAMAT", "NO CHASIS", "NO. MESIN"}
identitas_l = {"NAMA PEMILIK", "ALAMAT PEMILIK", "NO TNBK", "NO UJI KENDARAAN", "NO KARTU"}
beda_b = [c for i, c in enumerate(asli_b.columns)
          if c not in identitas_b and not (samakan(asli_b.iloc[:, i]) == samakan(sam_b.iloc[:, i])).all()]
beda_l = [c for i, c in enumerate(asli_l.columns)
          if c not in identitas_l and not (samakan(asli_l.iloc[:, i]) == samakan(sam_l.iloc[:, i])).all()]
cek("Belum uji: semua kolom selain identitas identik", not beda_b, ", ".join(beda_b))
cek("Lulus uji: semua kolom selain identitas identik", not beda_l, ", ".join(beda_l))

print("\n=== D. JENIS PEMILIK ===")
ulang = asli_b["NAMA PEMILIK"].apply(jenis_pemilik).values
dari_kode = sam_b["NAMA PEMILIK"].str.fullmatch(r"B\d+").fillna(False).map({True: "BADAN USAHA", False: "PERORANGAN"}).values
cek("Awalan kode pemilik (B/P) sama dengan hitungan dari nama asli", (ulang == dari_kode).all())
cek("Jenis pemilik tidak semuanya PERORANGAN", len(set(dari_kode)) > 1, str(pd.Series(dari_kode).value_counts().to_dict()))

print("\n=== E. SISA DATA ASLI DI FILE KELUARAN (csv, html, txt, json, py) ===")
# nomor (plat, chasis, mesin, nomor uji) dicocokkan tanpa spasi
nomor = set(norm_plat(asli_b["NO. KEND"])) | set(norm_plat(asli_l["NO TNBK"]))
for kol in ["NO CHASIS", "NO. MESIN"]:
    nomor |= set(asli_b[kol].dropna().astype(str).str.upper().str.replace(" ", ""))
nomor |= {s.upper().replace(" ", "") for s in asli_l["NO UJI KENDARAAN"].dropna().astype(str)}
nomor = {n for n in nomor if len(n) >= 6}

# nama dan alamat dicocokkan utuh, minimal 8 huruf supaya nama pendek tidak salah cocok
teks_rahasia = set()
for ser in (asli_b["NAMA PEMILIK"], asli_b["ALAMAT"], asli_l["NAMA PEMILIK"], asli_l["ALAMAT PEMILIK"]):
    for x in ser.dropna().astype(str):
        x = re.sub(r"\s+", " ", x.upper().strip())
        if len(x) >= 8:
            teks_rahasia.add(x)
pola_teks = re.compile("|".join(r"(?<![A-Z0-9])" + re.escape(x) + r"(?![A-Z0-9])"
                                for x in sorted(teks_rahasia, key=len, reverse=True))) if teks_rahasia else None

diabaikan = {FILE_BELUM, FILE_LULUS, FILE_PEMETAAN, os.path.basename(__file__)}
pola_plat = re.compile(r"\bBP\s?\d{1,4}\s?[A-Z]{1,3}\b", re.I)
temuan = []
for pola in ("*.csv", "*.html", "*.txt", "*.json", "*.py"):
    for f in glob.glob(pola):
        if f in diabaikan:
            continue
        teks = open(f, encoding="utf-8", errors="ignore").read().upper()
        teks_rapat = re.sub(r"\s+", "", teks)
        ada = [n for n in nomor if n in teks_rapat]
        if pola_teks is not None:
            ada += pola_teks.findall(re.sub(r"[ \t]+", " ", teks))
        plat = pola_plat.findall(teks)
        if ada or plat:
            temuan.append((f, len(ada), len(plat)))
cek("Tidak ada nama, alamat, plat, chasis, mesin asli di file keluaran", not temuan)
for f, n_ada, n_plat in temuan:
    print(f"      !! {f}: {n_ada} kecocokan data asli, {n_plat} pola plat")

print("\n=== F. LABEL SETELAH PREPROCESSING ===")
if os.path.exists("dataset_bersih.csv"):
    sebaran = pd.read_csv("dataset_bersih.csv")["LABEL"].value_counts().to_dict()
    cek("Sebaran label sesuai yang diharapkan", sebaran == LABEL_ACUAN, f"sekarang {sebaran}")
else:
    print("      (dataset_bersih.csv belum ada, jalankan preprocessing_kir.py lalu cek ulang)")

print("\n=== G. KELOMPOK KECIL (info saja) ===")
print("Jumlah kendaraan per kecamatan (yang hanya 1 baris perlu dipertimbangkan):")
print(sam_b["KECAMATAN"].value_counts().to_string())
kombinasi = pd.DataFrame({"J": dari_kode, "K": sam_b["KECAMATAN"].values, "V": sam_b["JENIS KEND"].values}).groupby(["J", "K", "V"]).size()
print(f"\nKombinasi pemilik + kecamatan + jenis kendaraan yang hanya 1 kendaraan: "
      f"{int((kombinasi == 1).sum())} dari {len(kombinasi)} kombinasi")

print("\n" + "=" * 60)
print("HASIL AKHIR:", "SEMUA CEK LOLOS" if all(hasil) else f"ADA {hasil.count(False)} CEK GAGAL, perbaiki sebelum mengunggah")
