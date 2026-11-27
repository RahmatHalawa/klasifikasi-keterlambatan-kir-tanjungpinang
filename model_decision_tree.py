# script 2: latih decision tree, evaluasi, prediksi. jalankan setelah script 1
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_val_score, StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, ConfusionMatrixDisplay

SEED = 42
URUTAN_KELAS = ["RENDAH", "SEDANG", "TINGGI"]
ATRIBUT = ["JENIS_PEMILIK", "KECAMATAN", "STATUS", "JENIS_KENDARAAN", "BULAN_JATUH_TEMPO"]

# baca hasil script 1
latih = pd.read_csv("data_latih.csv")
uji = pd.read_csv("data_uji.csv")
prediksi = pd.read_csv("data_prediksi.csv")
bersih = pd.read_csv("dataset_bersih.csv", parse_dates=["TGL_MATI"])

# fitur = semua kolom selain plat dan label
kolom_fitur = [c for c in latih.columns if c not in ("PLAT", "LABEL")]
X_latih, y_latih = latih[kolom_fitur], latih["LABEL"]
X_uji, y_uji = uji[kolom_fitur], uji["LABEL"]

# cari kedalaman pohon terbaik, hanya dari data latih
cari = GridSearchCV(
    DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
    param_grid={"max_depth": [3, 4, 5, 6], "min_samples_leaf": [5, 10, 20]},
    scoring="f1_macro", cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
cari.fit(X_latih, y_latih)
model = cari.best_estimator_
print("Parameter terbaik:", cari.best_params_)

# evaluasi di data uji
pred = model.predict(X_uji)
cm = confusion_matrix(y_uji, pred, labels=URUTAN_KELAS)
akurasi = accuracy_score(y_uji, pred)
pembanding = y_uji.value_counts(normalize=True).max()     # akurasi kalau selalu menebak kelas terbanyak

# cross-validation di semua data berlabel, karena data uji kecil
X_semua = pd.concat([X_latih, X_uji])
y_semua = pd.concat([y_latih, y_uji])
kfold = StratifiedKFold(5, shuffle=True, random_state=SEED)
model_cv = DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **cari.best_params_)
cv_akurasi = cross_val_score(model_cv, X_semua, y_semua, cv=kfold, scoring="accuracy")
cv_f1 = cross_val_score(model_cv, X_semua, y_semua, cv=kfold, scoring="f1_macro")

teks = [
    f"Data berlabel       : {len(X_semua)}  (latih {len(X_latih)}, uji {len(X_uji)})",
    f"Parameter terbaik   : {cari.best_params_}",
    f"Akurasi (data uji)  : {akurasi:.3f}",
    f"Pembanding          : {pembanding:.3f}  (akurasi bila selalu menebak kelas terbanyak)",
    f"Cross-validation 5x : akurasi {cv_akurasi.mean():.3f} (+/- {cv_akurasi.std():.3f}), F1 macro {cv_f1.mean():.3f}",
    "",
    "Confusion Matrix (baris = kelas sebenarnya, kolom = kelas prediksi)",
    pd.DataFrame(cm, index=URUTAN_KELAS, columns=URUTAN_KELAS).to_string(),
    "",
    "Presisi, Recall, F1 per kelas",
    classification_report(y_uji, pred, labels=URUTAN_KELAS, zero_division=0),
]
with open("hasil_evaluasi.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(teks))

# simpan metrik untuk dashboard
rep = classification_report(y_uji, pred, labels=URUTAN_KELAS, zero_division=0, output_dict=True)
json.dump({"akurasi": round(akurasi, 3), "pembanding": round(pembanding, 3),
           "cv_akurasi": round(cv_akurasi.mean(), 3), "cv_f1": round(cv_f1.mean(), 3),
           "cm": cm.tolist(), "recall": [round(rep[k]["recall"], 2) for k in URUTAN_KELAS],
           "n_uji": int(len(y_uji)), "param": cari.best_params_}, open("metrik.json", "w"))
print("\n".join(teks))

# gambar confusion matrix
ConfusionMatrixDisplay(cm, display_labels=URUTAN_KELAS).plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix (data uji)")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()

# aturan if-then
with open("aturan_if_then.txt", "w", encoding="utf-8") as f:
    f.write(export_text(model, feature_names=kolom_fitur))

# gambar pohon, 4 tingkat teratas saja biar terbaca
plt.figure(figsize=(22, 10))
plot_tree(model, feature_names=kolom_fitur, class_names=list(model.classes_),
          filled=True, rounded=True, fontsize=8, max_depth=4)
plt.title("Pohon Keputusan - Potensi Keterlambatan Uji Berkala")
plt.tight_layout(); plt.savefig("pohon_keputusan.png", dpi=150); plt.close()

# kepentingan tiap kolom, lalu dijumlahkan per atribut (kecamatan_* jadi kecamatan)
penting = pd.Series(model.feature_importances_, index=kolom_fitur).sort_values(ascending=False)
penting[penting > 0].rename("TINGKAT_PENTING").to_csv("fitur_dominan.csv")
per_atribut = {a: penting[[c for c in kolom_fitur if c.startswith(a + "_")]].sum() for a in ATRIBUT}
per_atribut = pd.Series(per_atribut).sort_values(ascending=False)
per_atribut[per_atribut > 0].rename("TINGKAT_PENTING").to_csv("atribut_dominan.csv")
print("\nAtribut paling dominan:\n", per_atribut.round(3).to_string())
print("\nKolom paling dominan:\n", penting.head(6).round(3).to_string())

# prediksi kendaraan yang belum jatuh tempo, model akhir dilatih dari semua data berlabel
akhir = DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **cari.best_params_).fit(X_semua, y_semua)
proba = pd.DataFrame(0.0, index=prediksi.index, columns=akhir.classes_)

# yang tanpa riwayat: prediksi langsung
murni = prediksi["ADA_RIWAYAT"] == 0
if murni.any():
    proba.loc[murni] = akhir.predict_proba(prediksi.loc[murni, kolom_fitur])

# yang punya riwayat: prediksi silang supaya model tidak menebak data yang sudah dilihat
plat_semua = pd.concat([latih["PLAT"], uji["PLAT"]]).reset_index(drop=True)
oof = cross_val_predict(
    DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **cari.best_params_),
    X_semua.reset_index(drop=True), y_semua.reset_index(drop=True), cv=kfold, method="predict_proba")
oof = pd.DataFrame(oof, index=plat_semua, columns=akhir.classes_)
silang = ~murni
proba.loc[silang] = oof.loc[prediksi.loc[silang, "PLAT"]].values

# tabel hasil: profil kendaraan, kelas prediksi, peluang
hasil = prediksi[["PLAT"]].merge(
    bersih[["PLAT", "JENIS_PEMILIK", "KECAMATAN", "STATUS", "JENIS_KENDARAAN", "TGL_MATI"]], on="PLAT", how="left")
hasil["KELAS_PREDIKSI"] = proba.idxmax(axis=1).values
for k in URUTAN_KELAS:
    hasil[f"PELUANG_{k}"] = proba[k].round(3).values
hasil["JENIS_PREDIKSI"] = ["silang (punya riwayat)" if s else "murni (tanpa riwayat)" for s in silang]
hasil.sort_values("PELUANG_TINGGI", ascending=False).to_csv("hasil_prediksi.csv", index=False)

print(f"\nPrediksi {len(hasil)} kendaraan belum jatuh tempo:")
print(hasil["KELAS_PREDIKSI"].value_counts().to_string())
print("\nSelesai. File hasil: hasil_evaluasi.txt, confusion_matrix.png, aturan_if_then.txt, pohon_keputusan.png,")
print("fitur_dominan.csv, atribut_dominan.csv, hasil_prediksi.csv")
