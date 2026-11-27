# script 0: samarkan data asli jadi data mentah samaran (semua kolom). jalankan: python samarkan.py
# hasil: mentah_belum_uji_samaran.csv dan mentah_lulus_uji_samaran.csv
# pemetaan_PRIVAT.csv jangan diunggah
import os
import re
import numpy as np
import pandas as pd

FILE_BELUM = "data_belum_uji_kir_2025-2027.xlsx"
FILE_LULUS = "data_lulus_uji_kir_2025-2027.xlsx"
FILE_PEMETAAN = "pemetaan_PRIVAT.csv"
SEED = 42                # supaya urutan kode selalu sama


def normalisasi_plat(seri):
    # hapus spasi, samakan huruf besar
    return seri.astype(str).str.upper().str.replace(r"\s+", "", regex=True)


def normalisasi_teks(seri):
    # untuk nama dan alamat: huruf besar, titik dan koma jadi spasi, spasi ganda dibuang
    t = seri.astype(str).str.upper().str.replace(r"[\.,]", " ", regex=True)
    return t.str.replace(r"\s+", " ", regex=True).str.strip()


def normalisasi_nomor(seri):
    # untuk nomor: huruf besar, tanpa spasi
    return seri.astype(str).str.upper().str.replace(r"\s+", "", regex=True)


def kosong(seri):
    # kosong atau hanya tanda strip, dibiarkan apa adanya (bukan identitas)
    return seri.isna() | seri.astype(str).str.fullmatch(r"[\s\-\.]*")


def jenis_pemilik(nama):
    # tebak dari nama: ada kata pt, cv, dst berarti badan usaha
    t = " " + re.sub(r"[\.,]", " ", str(nama).upper()) + " "
    t = re.sub(r"\s+", " ", t)
    kata_badan_usaha = ["PT", "CV", "UD", "PD", "KOPERASI", "KOP", "YAYASAN", "DINAS",
                        "BADAN", "TBK", "PERSERO", "FIRMA", "PEMKO", "PEMERINTAH"]
    return "BADAN USAHA" if any(f" {k} " in t for k in kata_badan_usaha) else "PERORANGAN"


def awalan(jenis, nilai):
    # awalan kode per jenis data. pemilik: B = badan usaha, P = perorangan
    if jenis == "PEMILIK":
        return "B" if jenis_pemilik(nilai) == "BADAN USAHA" else "P"
    return {"PLAT": "K", "ALAMAT": "A", "UJI": "U", "CHASIS": "CH", "MESIN": "MS", "KARTU": "KR"}[jenis]


def baca_belum():
    # baris 1 nama kolom, baris 2 sub-judul (P, L, T, sumbu). digabung supaya nama kolom jelas
    mentah = pd.read_excel(FILE_BELUM, sheet_name="Data", header=None, dtype=object)
    kolom, grup = [], ""
    for n, s in zip(mentah.iloc[0], mentah.iloc[1]):
        if not str(n).startswith("Column"):
            grup = str(n)
        kolom.append(f"{grup} {s}" if pd.notna(s) else str(n))
    df = mentah.iloc[2:].reset_index(drop=True)
    df.columns = kolom
    return df


def beri_kode(peta, urut, jenis, seri, normalisasi):
    # ganti isi kolom dengan kode. nilai yang sama selalu dapat kode yang sama
    ada = ~kosong(seri)
    norm = normalisasi(seri[ada])
    baru = [n for n in pd.unique(norm) if (jenis, n) not in peta]
    baru = [str(n) for n in np.random.default_rng(SEED).permutation(baru)]   # diacak supaya kode tidak mengikuti urutan data
    for n in baru:
        a = awalan(jenis, n)
        urut[a] = urut.get(a, 0) + 1
        peta[(jenis, n)] = f"{a}{urut[a]:04d}"
    hasil = seri.copy()
    hasil[ada] = norm.map(lambda n: peta[(jenis, n)])
    return hasil


def main():
    # kalau pemetaan sudah ada, dipakai lagi supaya kode tidak berubah
    peta, urut = {}, {}
    if os.path.exists(FILE_PEMETAAN):
        lama = pd.read_csv(FILE_PEMETAAN, dtype=str)
        if "JENIS_DATA" not in lama.columns:
            raise SystemExit("pemetaan_PRIVAT.csv versi lama, hapus file itu (dan pemetaan_mentah_PRIVAT.csv) lalu jalankan lagi")
        peta = {(j, a): k for j, a, k in zip(lama["JENIS_DATA"], lama["ASLI"], lama["KODE"])}
        for k in peta.values():
            m = re.fullmatch(r"([A-Z]+)(\d+)", k)
            urut[m.group(1)] = max(urut.get(m.group(1), 0), int(m.group(2)))
        print(f"Pemetaan lama dipakai lagi: {len(peta)} kode")

    belum = baca_belum()
    lulus = pd.read_excel(FILE_LULUS, sheet_name="Data", dtype=object)

    # kolom identitas, kode dibuat dari kedua file sekaligus supaya konsisten
    aturan = [(belum, "NO. KEND", "PLAT", normalisasi_plat),
              (belum, "NAMA PEMILIK", "PEMILIK", normalisasi_teks),
              (belum, "ALAMAT", "ALAMAT", normalisasi_teks),
              (belum, "NO. UJI", "UJI", normalisasi_nomor),
              (belum, "NO CHASIS", "CHASIS", normalisasi_nomor),
              (belum, "NO. MESIN", "MESIN", normalisasi_nomor),
              (lulus, "NO TNBK", "PLAT", normalisasi_plat),
              (lulus, "NAMA PEMILIK", "PEMILIK", normalisasi_teks),
              (lulus, "ALAMAT PEMILIK", "ALAMAT", normalisasi_teks),
              (lulus, "NO UJI KENDARAAN", "UJI", normalisasi_nomor),
              (lulus, "NO KARTU", "KARTU", normalisasi_nomor)]
    for df, kolom, jenis, normalisasi in aturan:
        df[kolom] = beri_kode(peta, urut, jenis, df[kolom], normalisasi)

    # kolom lain tidak diubah
    belum.to_csv("mentah_belum_uji_samaran.csv", index=False, encoding="utf-8-sig")
    lulus.to_csv("mentah_lulus_uji_samaran.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([(j, a, k) for (j, a), k in peta.items()],
                 columns=["JENIS_DATA", "ASLI", "KODE"]).to_csv(FILE_PEMETAAN, index=False)

    print(f"Belum uji : {belum.shape[0]} baris, {belum.shape[1]} kolom")
    print(f"Lulus uji : {lulus.shape[0]} baris, {lulus.shape[1]} kolom")
    print("Jumlah kode per jenis:")
    print(pd.Series([j for (j, _) in peta]).value_counts().to_string())
    print("\nSelesai. Lanjutkan dengan: python cek_samaran.py")


if __name__ == "__main__":
    main()
