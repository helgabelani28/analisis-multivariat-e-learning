
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t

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
    raise ValueError("Data mengandung nilai kosong atau non-numerik.")

n = len(X)

# 2. FUNGSI CRONBACH ALPHA

def cronbach_alpha(data):
    jumlah_item = data.shape[1]
    varians_item = data.var(axis=0, ddof=1)
    varians_total = data.sum(axis=1).var(ddof=1)

    return (
        jumlah_item / (jumlah_item - 1)
        * (1 - varians_item.sum() / varians_total)
    )

# 3. UJI VALIDITAS ITEM

# r tabel, df = n - 2, taraf signifikansi 5%
r_tabel = t.ppf(1 - 0.05 / 2, n - 2)
r_tabel = np.sqrt(r_tabel**2 / (r_tabel**2 + n - 2))

hasil_validitas = []

for item in nama_item:

    konstruk = item.rstrip("0123456789")

    # Skor total tanpa item yang sedang diuji
    skor_total = X.drop(columns=[item]).sum(axis=1)

    r_hitung, p_value = pearsonr(X[item], skor_total)

    hasil_validitas.append({
        "Konstruk": konstruk,
        "Indikator": item,
        "r_hitung": r_hitung,
        "r_tabel": r_tabel,
        "P_Value": p_value,
        "Keterangan": (
            "Valid"
            if r_hitung > r_tabel and p_value < 0.05
            else "Tidak Valid"
        )
    })

tabel_validitas = pd.DataFrame(hasil_validitas)

# 4. UJI RELIABILITAS

kelompok = {
    "KS": ["KS1", "KS2", "KS3", "KS4"],
    "PK": ["PK1", "PK2", "PK3", "PK4"],
    "PM": ["PM1", "PM2", "PM3", "PM4"],
    "NPB": ["NPB1", "NPB2", "NPB3", "NPB4"]
}

hasil_reliabilitas = []

for konstruk, indikator in kelompok.items():

    alpha = cronbach_alpha(X[indikator])

    hasil_reliabilitas.append({
        "Konstruk": konstruk,
        "Cronbach Alpha": alpha,
        "Keterangan": (
            "Reliabel" if alpha >= 0.70
            else "Belum Reliabel"
        )
    })

tabel_reliabilitas = pd.DataFrame(hasil_reliabilitas)

# 5. MENYIMPAN HASIL

with pd.ExcelWriter(
    "01_Hasil_Validitas_Reliabilitas.xlsx",
    engine="openpyxl"
) as writer:

    tabel_validitas.to_excel(
        writer,
        sheet_name="Uji Validitas",
        index=False
    )

    tabel_reliabilitas.to_excel(
        writer,
        sheet_name="Uji Reliabilitas",
        index=False
    )

# 6. MENAMPILKAN HASIL
print("\n===== HASIL UJI VALIDITAS =====")
print(tabel_validitas.to_string(index=False))

print("\n===== HASIL UJI RELIABILITAS =====")
print(tabel_reliabilitas.to_string(index=False))

print("\nJumlah responden:", n)
print("Jumlah indikator:", X.shape[1])
print("\nFile berhasil disimpan:")
print("01_Hasil_Validitas_Reliabilitas.xlsx")
