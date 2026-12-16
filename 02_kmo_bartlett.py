
import numpy as np
import pandas as pd
from scipy.stats import chi2

# 1. MEMBACA DATA

df = pd.read_excel("Hasil Data EFA.xlsx")

X = df.iloc[:, 5:21].copy()

nama_item = (
    [f"KS{i}" for i in range(1, 5)] +
    [f"PK{i}" for i in range(1, 5)] +
    [f"PM{i}" for i in range(1, 5)] +
    [f"NPB{i}" for i in range(1, 5)]
)

X.columns = nama_item
X = X.apply(pd.to_numeric, errors="coerce")

if X.isna().any().any():
    raise ValueError("Data kosong atau non-numerik.")

n, p = X.shape

# 2. MATRIKS KORELASI

R = X.corr().to_numpy()

if np.linalg.matrix_rank(R) < p:
    raise ValueError("Matriks korelasi tidak memiliki rank penuh.")

det_R = np.linalg.det(R)

if det_R <= 0:
    raise ValueError("Determinan matriks korelasi tidak positif.")

# 3. MENGHITUNG KMO

R_inverse = np.linalg.inv(R)

# Korelasi parsial
partial = -R_inverse / np.sqrt(
    np.outer(np.diag(R_inverse), np.diag(R_inverse))
)

np.fill_diagonal(partial, 0)
R_tanpa_diagonal = R.copy()
np.fill_diagonal(R_tanpa_diagonal, 0)

# KMO keseluruhan
jumlah_korelasi = np.sum(R_tanpa_diagonal**2)
jumlah_parsial = np.sum(partial**2)

KMO = jumlah_korelasi / (
    jumlah_korelasi + jumlah_parsial
)

# KMO setiap indikator
kmo_item = []

for i, item in enumerate(nama_item):

    r_item = np.sum(R_tanpa_diagonal[i]**2)
    p_item = np.sum(partial[i]**2)

    nilai = r_item / (r_item + p_item)

    kmo_item.append({
        "Indikator": item,
        "MSA": nilai
    })

tabel_kmo = pd.DataFrame(kmo_item)

# 4. UJI BARTLETT

chi_square = -(
    n - 1 - (2 * p + 5) / 6
) * np.log(det_R)

df_bartlett = p * (p - 1) / 2

p_value = chi2.sf(
    chi_square,
    df_bartlett
)

# 5. KETERANGAN HASIL

ket_kmo = (
    "Memenuhi"
    if KMO >= 0.50
    else "Belum Memenuhi"
)

ket_bartlett = (
    "Memenuhi"
    if p_value < 0.05
    else "Belum Memenuhi"
)

tabel_hasil = pd.DataFrame({
    "Pengujian": ["KMO", "Bartlett"],
    "Nilai": [KMO, chi_square],
    "P_Value": [np.nan, p_value],
    "Keterangan": [ket_kmo, ket_bartlett]
})

# 6. MENYIMPAN HASIL EXCEL

with pd.ExcelWriter(
    "02_Hasil_KMO_Bartlett.xlsx",
    engine="openpyxl"
) as writer:

    tabel_hasil.to_excel(
        writer,
        sheet_name="Hasil Pengujian",
        index=False
    )

    tabel_kmo.to_excel(
        writer,
        sheet_name="KMO Per Indikator",
        index=False
    )

# 7. MENAMPILKAN HASIL

print("================================")
print("HASIL UJI KMO DAN BARTLETT")
print("================================")

print("\nJumlah responden:", n)
print("Jumlah indikator:", p)

print("\nHasil pengujian:")
print(tabel_hasil.to_string(index=False))

print("\nKMO setiap indikator:")
print(tabel_kmo.to_string(index=False))

print("\nFile berhasil disimpan:")
print("02_Hasil_KMO_Bartlett.xlsx")
