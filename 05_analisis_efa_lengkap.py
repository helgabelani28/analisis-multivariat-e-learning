# ============================================================
# ANALISIS EFA LENGKAP - PROYEK UAS PROBABILITAS DAN STATISTIKA
# Data: Hasil Data EFA.xlsx
# Metode: Corrected Item-Total, Cronbach Alpha, KMO-Bartlett,
#         Eigenvalue, Parallel Analysis, PAF, Varimax
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.linalg import eigh

FILE_INPUT = Path("Hasil Data EFA.xlsx")
FOLDER_OUTPUT = Path("HASIL_ANALISIS_EFA")
FOLDER_OUTPUT.mkdir(exist_ok=True)

ITEMS = [
    "KS1", "KS2", "KS3", "KS4",
    "PK1", "PK2", "PK3", "PK4",
    "PM1", "PM2", "PM3", "PM4",
    "NPB1", "NPB2", "NPB3", "NPB4"
]
KELOMPOK_AWAL = {
    "Kualitas Sistem": ["KS1", "KS2", "KS3", "KS4"],
    "Persepsi Kemudahan": ["PK1", "PK2", "PK3", "PK4"],
    "Persepsi Manfaat": ["PM1", "PM2", "PM3", "PM4"],
    "Niat Penggunaan Berkelanjutan": ["NPB1", "NPB2", "NPB3", "NPB4"]
}
JUMLAH_SIMULASI = 500
RANDOM_SEED = 20261216
BATAS_LOADING = 0.50

def cronbach_alpha(data):
    """Cronbach's alpha untuk sekumpulan item."""
    data = np.asarray(data, dtype=float)
    k = data.shape[1]
    if k < 2:
        return np.nan
    varians_item = data.var(axis=0, ddof=1).sum()
    varians_total = data.sum(axis=1).var(ddof=1)
    if varians_total == 0:
        return np.nan
    return (k / (k - 1)) * (1 - varians_item / varians_total)

def corrected_item_total(data):
    """Korelasi item dengan total skor kelompok tanpa item tersebut."""
    hasil = []
    n = len(data)
    dfree = n - 2
    t_kritis = stats.t.ppf(1 - 0.05 / 2, dfree)
    r_tabel = np.sqrt(t_kritis**2 / (t_kritis**2 + dfree))
    for item in data.columns:
        total_tanpa_item = data.drop(columns=item).sum(axis=1)
        r, p = stats.pearsonr(data[item], total_tanpa_item)
        hasil.append({
            "Indikator": item,
            "r_hitung": r,
            "r_tabel": r_tabel,
            "p_value": p,
            "Keputusan": "Valid" if (r > r_tabel and p < 0.05) else "Tidak valid"
        })
    return pd.DataFrame(hasil)

def hitung_kmo_bartlett(data):
    R = data.corr().to_numpy()
    inv_R = np.linalg.inv(R)
    partial = -inv_R / np.sqrt(np.outer(np.diag(inv_R), np.diag(inv_R)))
    np.fill_diagonal(partial, 0)
    r2 = R ** 2
    np.fill_diagonal(r2, 0)
    p2 = partial ** 2
    kmo_item = r2.sum(axis=0) / (r2.sum(axis=0) + p2.sum(axis=0))
    kmo_total = r2.sum() / (r2.sum() + p2.sum())

    n, p = data.shape
    det_R = np.linalg.det(R)
    chi_square = -(n - 1 - (2*p + 5)/6) * np.log(det_R)
    df_bartlett = p * (p - 1) // 2
    p_value = stats.chi2.sf(chi_square, df_bartlett)

    item_msa = pd.DataFrame({
        "Indikator": data.columns,
        "MSA": kmo_item,
        "Keputusan MSA": np.where(kmo_item >= 0.50, "Memadai", "Perlu ditinjau")
    })
    ringkasan = pd.DataFrame([
        ["Jumlah responden", n],
        ["Jumlah indikator", p],
        ["KMO keseluruhan", kmo_total],
        ["Bartlett Chi-Square", chi_square],
        ["Bartlett df", df_bartlett],
        ["Bartlett p-value", p_value],
        ["Determinan matriks korelasi", det_R]
    ], columns=["Ukuran", "Nilai"])
    return ringkasan, item_msa, R

def eigenvalue_korelasi(R):
    vals = np.linalg.eigvalsh(R)[::-1]
    p = len(vals)
    persen = vals / p * 100
    return pd.DataFrame({
        "Faktor": np.arange(1, p+1),
        "Eigenvalue": vals,
        "Persentase_varians": persen,
        "Kumulatif_varians": np.cumsum(persen)
    })

def parallel_analysis(data, n_sim=500, seed=20261216):
    """Parallel analysis permutation: tiap kolom diacak secara independen."""
    rng = np.random.default_rng(seed)
    arr = data.to_numpy(dtype=float)
    n, p = arr.shape
    R_obs = data.corr().to_numpy()
    eig_obs = np.linalg.eigvalsh(R_obs)[::-1]
    eig_random = np.empty((n_sim, p))
    for b in range(n_sim):
        simulasi = np.column_stack([rng.permutation(arr[:, j]) for j in range(p)])
        R_sim = np.corrcoef(simulasi, rowvar=False)
        eig_random[b] = np.linalg.eigvalsh(R_sim)[::-1]
    eig95 = np.percentile(eig_random, 95, axis=0)
    tabel = pd.DataFrame({
        "Faktor": np.arange(1, p+1),
        "Eigenvalue_observasi": eig_obs,
        "Persentil_95_random": eig95,
        "Keputusan": np.where(eig_obs > eig95, "Pertahankan", "Tidak dipertahankan")
    })
    jumlah = int(np.sum(eig_obs > eig95))
    return tabel, jumlah

def principal_axis_factoring(R, n_factors, max_iter=1000, tol=1e-7):
    """Principal Axis Factoring (PAF) dengan komunalitas awal SMC."""
    inv_R = np.linalg.inv(R)
    h2 = 1 - 1 / np.diag(inv_R)
    h2 = np.clip(h2, 0, 0.99)
    for _ in range(max_iter):
        R_reduced = R.copy()
        np.fill_diagonal(R_reduced, h2)
        vals, vecs = eigh(R_reduced)
        idx = np.argsort(vals)[::-1][:n_factors]
        vals = vals[idx]
        vecs = vecs[:, idx]
        loadings = vecs * np.sqrt(np.maximum(vals, 0))
        h2_new = np.clip(np.sum(loadings**2, axis=1), 0, 0.99)
        if np.max(np.abs(h2_new - h2)) < tol:
            h2 = h2_new
            break
        h2 = h2_new
    return loadings, h2

def rotasi_varimax(loadings, gamma=1, max_iter=1000, tol=1e-7):
    """Rotasi ortogonal Varimax."""
    p, k = loadings.shape
    rot = np.eye(k)
    d = 0
    for _ in range(max_iter):
        d_old = d
        L = loadings @ rot
        u, s, vh = np.linalg.svd(
            loadings.T @ (L**3 - (gamma/p) * L @ np.diag(np.diag(L.T @ L)))
        )
        rot = u @ vh
        d = s.sum()
        if d_old and d / d_old < 1 + tol:
            break
    return loadings @ rot

def main():
    if not FILE_INPUT.exists():
        raise FileNotFoundError(
            "Letakkan 'Hasil Data EFA.xlsx' satu folder dengan script ini."
        )

    raw = pd.read_excel(FILE_INPUT, sheet_name=0)
    # Kolom F sampai U pada file sumber adalah 16 indikator.
    X = raw.iloc[:, 5:21].copy()
    if X.shape[1] != 16:
        raise ValueError(f"Seharusnya 16 indikator, ditemukan {X.shape[1]}.")
    X.columns = ITEMS
    X = X.apply(pd.to_numeric, errors="coerce")

    if X.isna().any().any():
        raise ValueError("Terdapat data kosong/non-numerik pada 16 indikator.")
    if not X.isin([1, 2, 3, 4, 5]).all().all():
        raise ValueError("Jawaban indikator harus berada pada rentang 1 sampai 5.")

    # 1. Validitas dan reliabilitas konstruk awal
    validitas = corrected_item_total(X)
    reliabilitas_awal = pd.DataFrame([
        {
            "Konstruk_awal": nama,
            "Jumlah_item": len(item_list),
            "Cronbach_Alpha": cronbach_alpha(X[item_list])
        }
        for nama, item_list in KELOMPOK_AWAL.items()
    ])
    validitas.to_excel(FOLDER_OUTPUT / "01_Hasil_Validitas.xlsx", index=False)
    reliabilitas_awal.to_excel(FOLDER_OUTPUT / "01_Hasil_Reliabilitas_Konstruk_Awal.xlsx", index=False)

    # 2. KMO dan Bartlett
    ringkasan_kmo, msa, R = hitung_kmo_bartlett(X)
    with pd.ExcelWriter(FOLDER_OUTPUT / "02_Hasil_KMO_Bartlett.xlsx") as writer:
        ringkasan_kmo.to_excel(writer, sheet_name="Ringkasan", index=False)
        msa.to_excel(writer, sheet_name="MSA_per_item", index=False)

    # 3. Eigenvalue dan scree plot
    tabel_eigen = eigenvalue_korelasi(R)
    tabel_eigen.to_excel(FOLDER_OUTPUT / "03_Hasil_Eigenvalue.xlsx", index=False)
    plt.figure(figsize=(9, 5))
    plt.plot(tabel_eigen["Faktor"], tabel_eigen["Eigenvalue"], marker="o")
    plt.axhline(1, linestyle="--", linewidth=1, label="Eigenvalue = 1")
    plt.xticks(np.arange(1, len(ITEMS)+1))
    plt.xlabel("Nomor Faktor")
    plt.ylabel("Eigenvalue")
    plt.title("Scree Plot EFA")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FOLDER_OUTPUT / "Scree_Plot_EFA.png", dpi=300)
    plt.close()

    # 4. Parallel analysis
    tabel_pa, n_faktor_pa = parallel_analysis(X, JUMLAH_SIMULASI, RANDOM_SEED)
    tabel_pa.to_excel(FOLDER_OUTPUT / "04_Hasil_Parallel_Analysis.xlsx", index=False)

    # Jumlah faktor EFA mengikuti parallel analysis.
    # Jika ingin menguji solusi alternatif, ubah nilai ini secara sadar
    # dan dokumentasikan alasan teoritis/metodologisnya.
    n_faktor = max(1, n_faktor_pa)

    # 5. EFA: PAF + Varimax
    load_awal, h2 = principal_axis_factoring(R, n_faktor)
    load_rotasi = rotasi_varimax(load_awal)
    # Tanda faktor bersifat arbitrer; orientasikan agar jumlah loading dominan positif.
    for j in range(load_rotasi.shape[1]):
        if np.sum(load_rotasi[:, j]) < 0:
            load_rotasi[:, j] *= -1

    kolom_faktor = [f"Faktor_{i+1}" for i in range(n_faktor)]
    tabel_loading = pd.DataFrame(load_rotasi, index=ITEMS, columns=kolom_faktor)
    tabel_loading.index.name = "Indikator"
    komunalitas = pd.DataFrame({
        "Indikator": ITEMS,
        "Communality": np.sum(load_rotasi**2, axis=1),
        "Uniqueness": 1 - np.sum(load_rotasi**2, axis=1)
    })
    ss_loadings = np.sum(load_rotasi**2, axis=0)
    proporsi = ss_loadings / len(ITEMS)
    varians = pd.DataFrame({
        "Faktor": kolom_faktor,
        "SS_Loadings": ss_loadings,
        "Proporsi_Varians": proporsi,
        "Persentase_Varians": proporsi * 100,
        "Kumulatif_Persen": np.cumsum(proporsi) * 100
    })

    # 6. Interpretasi awal dan reliabilitas faktor hasil ekstraksi
    abs_load = np.abs(load_rotasi)
    urutan = np.argsort(abs_load, axis=1)[:, ::-1]
    interpretasi = []
    reliabilitas_faktor = []
    for i, item in enumerate(ITEMS):
        utama = int(urutan[i, 0])
        loading_utama = abs_load[i, utama]
        loading_kedua = abs_load[i, urutan[i, 1]] if n_faktor > 1 else 0
        if loading_utama < BATAS_LOADING:
            status = "Loading utama < 0,50"
        elif n_faktor > 1 and loading_kedua >= BATAS_LOADING:
            status = "Cross-loading"
        else:
            status = "Memenuhi batas loading"
        interpretasi.append({
            "Indikator": item,
            "Faktor_loading_tertinggi": kolom_faktor[utama],
            "Loading_tertinggi": load_rotasi[i, utama],
            "Loading_kedua_absolut": loading_kedua,
            "Communality": komunalitas.loc[i, "Communality"],
            "Status_awal": status
        })

    interpretasi = pd.DataFrame(interpretasi)
    faktor_alpha_groups = {}
    for j, faktor in enumerate(kolom_faktor):
        assigned = interpretasi.loc[
            interpretasi["Faktor_loading_tertinggi"] == faktor, "Indikator"
        ].tolist()
        alpha = cronbach_alpha(X[assigned]) if len(assigned) >= 2 else np.nan
        reliabilitas_faktor.append({
            "Faktor": faktor,
            "Indikator_berdasarkan_loading_tertinggi": ", ".join(assigned),
            "Jumlah_indikator": len(assigned),
            "Cronbach_Alpha": alpha,
            "Catatan": "Perlu interpretasi substantif; pengelompokan otomatis bersifat awal."
        })

    reliabilitas_faktor = pd.DataFrame(reliabilitas_faktor)
    with pd.ExcelWriter(FOLDER_OUTPUT / "05_Hasil_EFA.xlsx") as writer:
        tabel_loading.to_excel(writer, sheet_name="Factor_Loading")
        komunalitas.to_excel(writer, sheet_name="Communalities", index=False)
        varians.to_excel(writer, sheet_name="Total_Variance", index=False)
    with pd.ExcelWriter(FOLDER_OUTPUT / "06_Hasil_Interpretasi.xlsx") as writer:
        interpretasi.to_excel(writer, sheet_name="Interpretasi_Item", index=False)
        reliabilitas_faktor.to_excel(writer, sheet_name="Reliabilitas_Faktor", index=False)

    # Ringkasan teks untuk pemeriksaan cepat
    with open(FOLDER_OUTPUT / "RINGKASAN_HASIL.txt", "w", encoding="utf-8") as f:
        f.write(f"Jumlah responden: {len(X)}\n")
        f.write(f"Jumlah indikator: {X.shape[1]}\n")
        f.write(f"Data kosong: {int(X.isna().sum().sum())}\n")
        f.write(f"KMO: {ringkasan_kmo.loc[ringkasan_kmo['Ukuran']=='KMO keseluruhan','Nilai'].iloc[0]:.3f}\n")
        f.write(f"Bartlett Chi-Square: {ringkasan_kmo.loc[ringkasan_kmo['Ukuran']=='Bartlett Chi-Square','Nilai'].iloc[0]:.3f}\n")
        f.write(f"Bartlett df: {int(ringkasan_kmo.loc[ringkasan_kmo['Ukuran']=='Bartlett df','Nilai'].iloc[0])}\n")
        f.write(f"Parallel analysis menyarankan: {n_faktor_pa} faktor\n")
        f.write("Metode ekstraksi: Principal Axis Factoring (PAF)\n")
        f.write("Rotasi: Varimax\n")
        f.write("Catatan: periksa cross-loading, communality, dan makna teoritis sebelum menetapkan nama faktor.\n")

    print("Analisis selesai. File tersimpan di:", FOLDER_OUTPUT.resolve())
    print("KMO:", round(float(ringkasan_kmo.loc[ringkasan_kmo['Ukuran']=='KMO keseluruhan','Nilai'].iloc[0]), 3))
    print("Bartlett p-value:", float(ringkasan_kmo.loc[ringkasan_kmo['Ukuran']=='Bartlett p-value','Nilai'].iloc[0]))
    print("Jumlah faktor hasil parallel analysis:", n_faktor_pa)
    print("\nFactor loading:")
    print(tabel_loading.round(3))
    print("\nReliabilitas faktor (pengelompokan awal):")
    print(reliabilitas_faktor.to_string(index=False))

if __name__ == "__main__":
    main()
