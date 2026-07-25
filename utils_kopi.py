"""
utils_kopi.py
Modul untuk preprocessing dan pelatihan model clustering (K-Means)
lokasi gerai kopi, serta deteksi zona sepi (potensi pelanggan rendah).
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RANDOM_STATE = 42

CLUSTER_FEATURE_COLS = [
    "population_density",
    "traffic_flow",
    "competitor_count",
    "is_commercial",
]
COORD_COLS = ["x", "y"]


def load_data(path="data/lokasi_gerai_kopi_clean.csv"):
    df = pd.read_csv(path)
    return df


def scale_features(df, feature_cols=CLUSTER_FEATURE_COLS):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[feature_cols])
    return X_scaled, scaler


def find_best_k(X_scaled, k_range=range(2, 9)):
    """Menghitung inertia (elbow) dan silhouette score untuk beberapa nilai k."""
    inertias = []
    silhouettes = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
    return list(k_range), inertias, silhouettes


def train_kmeans(X_scaled, n_clusters=4, random_state=RANDOM_STATE):
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(X_scaled)
    return model, labels


def summarize_clusters(df, labels, feature_cols=CLUSTER_FEATURE_COLS):
    """Meringkas karakteristik tiap klaster dan menghitung skor potensi
    pelanggan, lalu menandai klaster dengan skor terendah sebagai 'Zona Sepi'."""
    df_c = df.copy()
    df_c["cluster"] = labels

    summary = df_c.groupby("cluster")[feature_cols].mean()
    summary["jumlah_lokasi"] = df_c.groupby("cluster").size()

    # Skor potensi pelanggan: kombinasi kepadatan penduduk & lalu lintas
    # dinormalisasi 0-1, semakin tinggi = semakin ramai/berpotensi.
    dens_norm = (summary["population_density"] - summary["population_density"].min()) / (
        summary["population_density"].max() - summary["population_density"].min() + 1e-9
    )
    traf_norm = (summary["traffic_flow"] - summary["traffic_flow"].min()) / (
        summary["traffic_flow"].max() - summary["traffic_flow"].min() + 1e-9
    )
    summary["skor_potensi"] = (dens_norm + traf_norm) / 2

    sepi_cluster_id = summary["skor_potensi"].idxmin()
    ramai_cluster_id = summary["skor_potensi"].idxmax()

    summary["status_zona"] = "Sedang"
    summary.loc[sepi_cluster_id, "status_zona"] = "Zona Sepi (Potensi Rendah)"
    summary.loc[ramai_cluster_id, "status_zona"] = "Zona Ramai (Potensi Tinggi)"

    df_c["status_zona"] = df_c["cluster"].map(summary["status_zona"])

    return df_c, summary, sepi_cluster_id, ramai_cluster_id


def predict_new_location(model, scaler, summary, new_features, feature_cols=CLUSTER_FEATURE_COLS):
    """Memprediksi klaster untuk lokasi baru berdasarkan fitur lingkungan."""
    X_new = pd.DataFrame([new_features], columns=feature_cols)
    X_new_scaled = scaler.transform(X_new)
    cluster_id = model.predict(X_new_scaled)[0]
    status = summary.loc[cluster_id, "status_zona"]
    return cluster_id, status
