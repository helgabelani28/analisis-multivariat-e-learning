
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Membaca dataset
file = "Hasil Data EFA.xlsx"
df = pd.read_excel(file)

# 2. Mengambil kolom numerik
X = df.select_dtypes(include="number").dropna()

# 3. Menghitung eigenvalue dari matriks korelasi
correlation_matrix = X.corr().to_numpy()
eigenvalues = np.linalg.eigvalsh(correlation_matrix)[::-1]

# 4. Membuat Scree Plot
cm = 1 / 2.54

plt.figure(figsize=(14.2 * cm, 8 * cm))

plt.plot(
    range(1, len(eigenvalues) + 1),
    eigenvalues,
    marker="o",
    linestyle="-",
    linewidth=1.5,
    markersize=5
)

# Garis Kaiser (Eigenvalue = 1)
plt.axhline(
    y=1,
    color="red",
    linestyle="--",
    linewidth=1,
    label="Eigenvalue = 1"
)

plt.title("Scree Plot Hasil Exploratory Factor Analysis")
plt.xlabel("Number of Factors")
plt.ylabel("Eigenvalue")
plt.xticks(range(1, len(eigenvalues) + 1))
plt.grid(axis="y", linestyle=":", alpha=0.5)
plt.legend()
plt.tight_layout()

# 5. Menyimpan grafik
plt.savefig("Scree_Plot_EFA.png", dpi=300)
plt.show()

# 6. Menampilkan nilai eigenvalue
print("\nHASIL EIGENVALUE")

for i, value in enumerate(eigenvalues, start=1):
    print(f"Faktor {i}: {value:.4f}")

print("\nGrafik berhasil disimpan!")


