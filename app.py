"""
app.py
Aplikasi UAS Data Mining (SIF304)
- Bagian A: Klasifikasi Risiko Diabetes (KNN, Naive Bayes, Decision Tree)
- Bagian B: Analisis Klaster Lokasi Gerai Kopi & Deteksi Zona Sepi (K-Means)

Jalankan dengan: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from utils_diabetes import build_pipeline, FEATURE_COLS
from utils_kopi import (
    load_data,
    scale_features,
    find_best_k,
    train_kmeans,
    summarize_clusters,
    predict_new_location,
    CLUSTER_FEATURE_COLS,
)

st.set_page_config(
    page_title="UAS Data Mining - SIF304",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar navigasi
# ---------------------------------------------------------------------------
st.sidebar.title("📊 UAS Data Mining")
st.sidebar.caption("SIF304 - Genap 2025/2026")
page = st.sidebar.radio(
    "Pilih Halaman",
    [
        "🏠 Beranda",
        "🩺 A. Klasifikasi Diabetes",
        "☕ B. Clustering Gerai Kopi",
    ],
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Dosen Pengampu:** Teuku Rizky Noviandy, S.Kom., M.Kom.\n\n"
    "**Tema:** Implementasi Supervised & Unsupervised Learning"
)

# ---------------------------------------------------------------------------
# Cache resource: training dijalankan sekali saja lalu disimpan di memori
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Melatih model klasifikasi diabetes...")
def get_diabetes_pipeline():
    return build_pipeline("data/diabetes.csv")


@st.cache_resource(show_spinner="Melatih model clustering gerai kopi...")
def get_kopi_pipeline(n_clusters):
    df = load_data("data/lokasi_gerai_kopi_clean.csv")
    X_scaled, scaler = scale_features(df)
    model, labels = train_kmeans(X_scaled, n_clusters=n_clusters)
    df_result, summary, sepi_id, ramai_id = summarize_clusters(df, labels)
    return df, X_scaled, scaler, model, df_result, summary, sepi_id, ramai_id


# ===========================================================================
# HALAMAN: BERANDA
# ===========================================================================
if page == "🏠 Beranda":
    st.title("Ujian Akhir Semester (UAS) - Data Mining (SIF304)")
    st.markdown(
        """
        ### Implementasi Supervised dan Unsupervised Learning

        Aplikasi ini mendemonstrasikan dua model berbasis *data mining*:

        1. **🩺 Klasifikasi Diabetes** — memprediksi status diabetes pasien
           menggunakan tiga algoritma: **KNN**, **Naive Bayes**, dan
           **Decision Tree**, lengkap dengan metrik evaluasi (akurasi,
           precision, recall, F1-score) dan visualisasi confusion matrix.

        2. **☕ Clustering Lokasi Gerai Kopi** — mengelompokkan lokasi gerai
           kopi menggunakan **K-Means** untuk mengidentifikasi zona dengan
           potensi pelanggan rendah ("zona sepi") berdasarkan kepadatan
           penduduk, arus lalu lintas, jumlah kompetitor, dan status area
           komersial.

        Gunakan menu di sebelah kiri untuk berpindah antar halaman.
        """
    )
    col1, col2 = st.columns(2)
    with col1:
        st.info("**Dataset Diabetes**\n\nPima Indians Diabetes Database (768 baris, 8 fitur)")
    with col2:
        st.info("**Dataset Gerai Kopi**\n\nLokasi gerai kopi sintetis (5.000 baris, 4 fitur lingkungan)")

# ===========================================================================
# HALAMAN A: KLASIFIKASI DIABETES
# ===========================================================================
elif page == "🩺 A. Klasifikasi Diabetes":
    st.title("Prediksi Risiko Diabetes Berdasarkan Data Pasien")
    st.markdown(
        "Halaman ini membangun dan membandingkan tiga model klasifikasi "
        "(**KNN**, **Naive Bayes**, **Decision Tree**) untuk memprediksi "
        "apakah seorang pasien berisiko mengidap diabetes, berdasarkan "
        "dataset *Pima Indians Diabetes*. Nilai 0 yang tidak masuk akal "
        "secara medis (mis. Glucose = 0) ditangani dengan imputasi median "
        "per kelas sebelum pelatihan model."
    )

    pipeline = get_diabetes_pipeline()
    df = pipeline["df"]
    scaler = pipeline["scaler"]
    models = pipeline["models"]
    results = pipeline["results"]
    y_test = pipeline["y_test"]

    tab1, tab2, tab3 = st.tabs(
        ["📈 Evaluasi Model", "🔍 Eksplorasi Data", "🧮 Prediksi Pasien Baru"]
    )

    # --- TAB 1: Evaluasi model -------------------------------------------
    with tab1:
        st.subheader("Perbandingan Metrik Evaluasi")

        metrics_df = pd.DataFrame(
            {name: res["metrics"] for name, res in results.items()}
        ).T
        metrics_df = metrics_df.rename(
            columns={
                "accuracy": "Akurasi",
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1-Score",
            }
        )
        st.dataframe(
            metrics_df.style.format("{:.3f}").highlight_max(axis=0, color="#c6efce"),
            use_container_width=True,
        )

        st.markdown("#### Visualisasi Confusion Matrix")
        model_choice_eval = st.selectbox(
            "Pilih model untuk melihat confusion matrix:", list(models.keys())
        )
        cm = results[model_choice_eval]["confusion_matrix"]

        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Tidak Diabetes", "Diabetes"],
            yticklabels=["Tidak Diabetes", "Diabetes"],
            ax=ax,
        )
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title(f"Confusion Matrix - {model_choice_eval}")
        st.pyplot(fig)

        with st.expander("Lihat classification report lengkap"):
            st.json(results[model_choice_eval]["report"])

    # --- TAB 2: Eksplorasi data -------------------------------------------
    with tab2:
        st.subheader("Cuplikan Data (setelah pembersihan)")
        st.dataframe(df.head(20), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Distribusi Status Diabetes**")
            fig1, ax1 = plt.subplots(figsize=(4, 3.5))
            df["Outcome"].map({0: "Tidak Diabetes", 1: "Diabetes"}).value_counts().plot(
                kind="bar", color=["#4C72B0", "#DD8452"], ax=ax1
            )
            ax1.set_ylabel("Jumlah Pasien")
            st.pyplot(fig1)
        with c2:
            st.markdown("**Korelasi Antar Fitur**")
            fig2, ax2 = plt.subplots(figsize=(4.5, 3.8))
            sns.heatmap(df[FEATURE_COLS + ["Outcome"]].corr(), cmap="coolwarm", ax=ax2)
            st.pyplot(fig2)

    # --- TAB 3: Prediksi interaktif ----------------------------------------
    with tab3:
        st.subheader("Masukkan Data Pasien")
        model_choice = st.selectbox(
            "Pilih model yang digunakan untuk prediksi:", list(models.keys()), key="pred_model"
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            pregnancies = st.number_input("Pregnancies", 0, 20, 2)
            glucose = st.number_input("Glucose", 0, 300, 120)
        with c2:
            blood_pressure = st.number_input("Blood Pressure", 0, 200, 70)
            skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)
        with c3:
            insulin = st.number_input("Insulin", 0, 900, 79)
            bmi = st.number_input("BMI", 0.0, 70.0, 28.0)
        with c4:
            dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.35, step=0.01)
            age = st.number_input("Age", 1, 120, 33)

        if st.button("🔎 Prediksi", type="primary"):
            input_df = pd.DataFrame(
                [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]],
                columns=FEATURE_COLS,
            )
            input_scaled = scaler.transform(input_df)
            model = models[model_choice]
            pred = model.predict(input_scaled)[0]
            proba = (
                model.predict_proba(input_scaled)[0][1]
                if hasattr(model, "predict_proba")
                else None
            )

            if pred == 1:
                st.error(f"⚠️ Pasien **diprediksi mengidap diabetes** (model: {model_choice}).")
            else:
                st.success(f"✅ Pasien **diprediksi TIDAK mengidap diabetes** (model: {model_choice}).")

            if proba is not None:
                st.metric("Probabilitas Diabetes", f"{proba*100:.1f}%")

# ===========================================================================
# HALAMAN B: CLUSTERING GERAI KOPI
# ===========================================================================
elif page == "☕ B. Clustering Gerai Kopi":
    st.title("Analisis Klaster Lokasi Gerai Kopi dan Deteksi Zona Sepi")
    st.markdown(
        "Halaman ini menggunakan **K-Means Clustering** untuk mengelompokkan "
        "lokasi gerai kopi berdasarkan kepadatan penduduk, arus lalu lintas, "
        "jumlah kompetitor, dan status area komersial, guna menentukan zona "
        "mana yang berisiko sepi (potensi pelanggan rendah)."
    )

    st.sidebar.markdown("### ⚙️ Pengaturan Clustering")
    n_clusters = st.sidebar.slider("Jumlah klaster (k)", 2, 8, 4)

    df, X_scaled, scaler, model, df_result, summary, sepi_id, ramai_id = get_kopi_pipeline(
        n_clusters
    )

    tab1, tab2, tab3 = st.tabs(
        ["📍 Visualisasi Klaster", "📊 Karakteristik Klaster", "🧮 Cek Lokasi Baru"]
    )

    # --- TAB 1: Visualisasi -------------------------------------------------
    with tab1:
        st.subheader("Sebaran Lokasi Gerai Kopi Berdasarkan Klaster")

        palette = sns.color_palette("tab10", n_clusters)
        fig, ax = plt.subplots(figsize=(8, 6.5))
        for cid in sorted(df_result["cluster"].unique()):
            sub = df_result[df_result["cluster"] == cid]
            label = f"Klaster {cid}"
            if cid == sepi_id:
                label += " (Zona Sepi)"
            elif cid == ramai_id:
                label += " (Zona Ramai)"
            ax.scatter(
                sub["x"], sub["y"], s=12, alpha=0.65, color=palette[cid], label=label
            )
        centers = scaler.inverse_transform(model.cluster_centers_)
        ax.set_xlabel("Koordinat X (longitude)")
        ax.set_ylabel("Koordinat Y (latitude)")
        ax.set_title(f"Scatter Plot Klaster Lokasi Gerai Kopi (k={n_clusters})")
        ax.legend(loc="upper right", fontsize=8)
        st.pyplot(fig)

        st.caption(
            "🔴 Titik-titik pada klaster yang ditandai **Zona Sepi** memiliki "
            "kombinasi kepadatan penduduk dan arus lalu lintas paling rendah, "
            "sehingga berpotensi kurang menguntungkan untuk membuka gerai baru."
        )

        with st.expander("Lihat metode Elbow & Silhouette Score (pemilihan k)"):
            ks, inertias, sils = find_best_k(X_scaled)
            fig2, (axa, axb) = plt.subplots(1, 2, figsize=(9, 3.5))
            axa.plot(ks, inertias, marker="o")
            axa.set_title("Elbow Method")
            axa.set_xlabel("k")
            axa.set_ylabel("Inertia")
            axb.plot(ks, sils, marker="o", color="orange")
            axb.set_title("Silhouette Score")
            axb.set_xlabel("k")
            axb.set_ylabel("Score")
            st.pyplot(fig2)

    # --- TAB 2: Karakteristik klaster ---------------------------------------
    with tab2:
        st.subheader("Ringkasan Karakteristik Tiap Klaster")
        show_summary = summary.copy()
        show_summary.index.name = "Klaster"
        st.dataframe(
            show_summary.style.format(
                {
                    "population_density": "{:.1f}",
                    "traffic_flow": "{:.1f}",
                    "competitor_count": "{:.2f}",
                    "is_commercial": "{:.2f}",
                    "jumlah_lokasi": "{:.0f}",
                    "skor_potensi": "{:.3f}",
                }
            ),
            use_container_width=True,
        )

        zona_sepi_df = df_result[df_result["cluster"] == sepi_id]
        st.warning(
            f"📉 **Klaster {sepi_id}** teridentifikasi sebagai **Zona Sepi** "
            f"dengan {len(zona_sepi_df)} lokasi — memiliki kepadatan penduduk "
            f"dan arus lalu lintas paling rendah di antara semua klaster."
        )
        zona_ramai_df = df_result[df_result["cluster"] == ramai_id]
        st.success(
            f"📈 **Klaster {ramai_id}** teridentifikasi sebagai **Zona Ramai** "
            f"dengan {len(zona_ramai_df)} lokasi — memiliki potensi pelanggan "
            f"paling tinggi."
        )

    # --- TAB 3: Cek lokasi baru ----------------------------------------------
    with tab3:
        st.subheader("Masukkan Data Lokasi Baru")
        c1, c2 = st.columns(2)
        with c1:
            pop_density = st.number_input("Kepadatan Penduduk (population_density)", 0.0, 20000.0, 3000.0)
            traffic = st.number_input("Arus Lalu Lintas (traffic_flow)", 0.0, 3000.0, 700.0)
        with c2:
            competitor = st.number_input("Jumlah Kompetitor (competitor_count)", 0, 20, 1)
            is_commercial = st.selectbox("Area Komersial? (is_commercial)", [0, 1])

        if st.button("🔎 Cek Zona Lokasi", type="primary"):
            new_features = {
                "population_density": pop_density,
                "traffic_flow": traffic,
                "competitor_count": competitor,
                "is_commercial": is_commercial,
            }
            cluster_id, status = predict_new_location(model, scaler, summary, new_features)

            st.metric("Klaster yang Diprediksi", f"Klaster {cluster_id}")
            if "Sepi" in status:
                st.error(f"⚠️ Lokasi ini tergolong **{status}**. Pertimbangkan lokasi lain.")
            elif "Ramai" in status:
                st.success(f"✅ Lokasi ini tergolong **{status}**. Sangat potensial!")
            else:
                st.info(f"ℹ️ Lokasi ini tergolong zona **{status}**.")

st.sidebar.markdown("---")
st.sidebar.caption("© 2026 - UAS Data Mining SIF304")
