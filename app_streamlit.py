import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import time
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb

# =============================================================================
# KONFIGURASI HALAMAN
# =============================================================================
st.set_page_config(
    page_title="Prediksi Gaji — LightGBM",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS Custom
st.markdown("""
<style>
    /* Font & background */
    html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }

    /* Header utama */
    .main-header {
        background: linear-gradient(135deg, #1a237e 0%, #283593 50%, #3949ab 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(26,35,126,0.3);
    }
    .main-header h1 { color: white; font-size: 2.4rem; margin: 0; font-weight: 700; }
    .main-header p  { color: #c5cae9; font-size: 1rem; margin: 0.4rem 0 0; }

    /* Metric card */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1rem;
        text-align: center;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        border-top: 4px solid #3949ab;
        margin-bottom: 1rem;
    }
    .metric-card .label { color: #666; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; }
    .metric-card .value { color: #1a237e; font-size: 1.6rem; font-weight: 700; margin-top: 0.2rem; }
    .metric-card .sub   { color: #888; font-size: 0.8rem; margin-top: 0.1rem; }

    /* Prediction box */
    .pred-box {
        background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
        border-left: 6px solid #2e7d32;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
    }
    .pred-box h2 { color: #1b5e20; margin: 0; font-size: 2rem; }
    .pred-box p  { color: #2e7d32; margin: 0.3rem 0 0; font-size: 1rem; }

    /* Section header */
    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #1a237e;
        border-bottom: 2px solid #e8eaf6;
        padding-bottom: 0.4rem;
        margin-bottom: 1rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] { background: #f5f5f5; }

    /* Tab */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: #e8eaf6;
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1.2rem;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] { background: #3949ab; color: white; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# LOAD & TRAIN MODEL (cache agar tidak re-train tiap interaksi)
# =============================================================================
@st.cache_resource(show_spinner=False)
def load_and_train(data_path: str):
    df = pd.read_csv(data_path)

    TARGET = "salary"
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    params = {
        "objective": "regression", "metric": "rmse",
        "boosting_type": "gbdt", "learning_rate": 0.05,
        "num_leaves": 63, "min_child_samples": 20,
        "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 5, "reg_alpha": 0.1, "reg_lambda": 0.1,
        "random_state": 42, "n_jobs": -1, "verbose": -1,
    }

    evals_result = {}
    train_set = lgb.Dataset(X_train, label=y_train)
    valid_set = lgb.Dataset(X_test,  label=y_test, reference=train_set)

    t0 = time.time()
    model = lgb.train(
        params, train_set,
        num_boost_round=500,
        valid_sets=[train_set, valid_set],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(30, verbose=False),
            lgb.log_evaluation(-1),
            lgb.record_evaluation(evals_result),
        ],
    )
    train_time = time.time() - t0

    y_train_pred = model.predict(X_train, num_iteration=model.best_iteration)
    y_test_pred  = model.predict(X_test,  num_iteration=model.best_iteration)

    def mape(yt, yp):
        yt, yp = np.array(yt), np.array(yp)
        m = yt != 0
        return np.mean(np.abs((yt[m] - yp[m]) / yt[m])) * 100

    metrics = {
        "MAE" : (mean_absolute_error(y_train, y_train_pred),
                 mean_absolute_error(y_test,  y_test_pred)),
        "MAPE": (mape(y_train, y_train_pred), mape(y_test, y_test_pred)),
        "MSE" : (mean_squared_error(y_train, y_train_pred),
                 mean_squared_error(y_test,  y_test_pred)),
        "RMSE": (np.sqrt(mean_squared_error(y_train, y_train_pred)),
                 np.sqrt(mean_squared_error(y_test,  y_test_pred))),
        "R²"  : (r2_score(y_train, y_train_pred),
                 r2_score(y_test,  y_test_pred)),
    }

    return (df, model, encoders, cat_cols, num_cols,
            X_train, X_test, y_train, y_test,
            y_train_pred, y_test_pred,
            metrics, evals_result, train_time)

# =============================================================================
# HEADER
# =============================================================================
st.markdown("""
<div class="main-header">
    <h1>💼 Prediksi Gaji Karyawan</h1>
    <p>Model Machine Learning — LightGBM &nbsp;|&nbsp; Dataset: Job Salary Prediction (250.000 data)</p>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# SIDEBAR — Upload / path dataset
# =============================================================================
with st.sidebar:
    st.image("https://lightgbm.readthedocs.io/en/latest/_images/LightGBM_logo_black_text.svg",
             width=180)
    st.markdown("---")
    st.markdown("### ⚙️ Konfigurasi Dataset")
    data_source = st.radio("Sumber Data", ["Path lokal", "Upload file"])

    data_path = None
    if data_source == "Path lokal":
        data_path = st.text_input("Path CSV", value="job_salary_prediction_dataset.csv")
    else:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            tmp = "tmp_upload.csv"
            with open(tmp, "wb") as f:
                f.write(uploaded.read())
            data_path = tmp

    st.markdown("---")
    st.markdown("### ℹ️ Info Model")
    st.markdown("""
    - **Algoritma** : LightGBM (GBDT)
    - **Train/Test** : 80% / 20%
    - **Trees** : 500 (early stop)
    - **Learning rate** : 0.05
    - **Num leaves** : 63
    """)
    st.markdown("---")
    st.caption("Kelompok Ganjil 2 · ML Praktikum")

# =============================================================================
# LOAD MODEL
# =============================================================================
if data_path and os.path.exists(data_path):
    with st.spinner("⏳ Memuat dataset & melatih model LightGBM..."):
        (df, model, encoders, cat_cols, num_cols,
         X_train, X_test, y_train, y_test,
         y_train_pred, y_test_pred,
         metrics, evals_result, train_time) = load_and_train(data_path)

    st.success(f"✅ Model berhasil dilatih dalam **{train_time:.2f} detik** "
               f"| Best iteration: **{model.best_iteration}** pohon "
               f"| R² Test: **{metrics['R²'][1]:.4f}**")

    # =========================================================================
    # TAB NAVIGASI
    # =========================================================================
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔮 Prediksi Gaji",
        "📊 Evaluasi Model",
        "📈 Visualisasi Training",
        "🗃️ Eksplorasi Data",
    ])

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 1 — PREDIKSI
    # ─────────────────────────────────────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-title">🔮 Input Data Karyawan</div>',
                    unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            job_title = st.selectbox(
                "💼 Job Title",
                options=sorted(encoders["job_title"].classes_),
            )
            education = st.selectbox(
                "🎓 Tingkat Pendidikan",
                options=sorted(encoders["education_level"].classes_),
            )
            industry = st.selectbox(
                "🏭 Industri",
                options=sorted(encoders["industry"].classes_),
            )

        with col2:
            experience = st.slider("📅 Pengalaman Kerja (tahun)", 0, 20, 5)
            skills_count = st.slider("🛠️ Jumlah Skill", 1, 19, 8)
            certifications = st.slider("📜 Jumlah Sertifikasi", 0, 5, 2)

        with col3:
            company_size = st.selectbox(
                "🏢 Ukuran Perusahaan",
                options=sorted(encoders["company_size"].classes_),
            )
            location = st.selectbox(
                "📍 Lokasi",
                options=sorted(encoders["location"].classes_),
            )
            remote_work = st.selectbox(
                "🏠 Remote Work",
                options=sorted(encoders["remote_work"].classes_),
            )

        st.markdown("---")
        predict_btn = st.button("🚀 Prediksi Gaji Sekarang", use_container_width=True,
                                 type="primary")

        if predict_btn:
            # Encode input
            row = {}
            user_raw = {
                "job_title": job_title, "education_level": education,
                "industry": industry, "company_size": company_size,
                "location": location, "remote_work": remote_work,
                "experience_years": experience, "skills_count": skills_count,
                "certifications": certifications,
            }
            for col in cat_cols:
                row[col] = encoders[col].transform([user_raw[col]])[0]
            for col in num_cols:
                row[col] = user_raw[col]

            X_new = pd.DataFrame([row])[X_train.columns]
            salary_pred = max(model.predict(X_new, num_iteration=model.best_iteration)[0], 0)

            # Tampilkan hasil
            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                st.markdown(f"""
                <div class="pred-box">
                    <p>💰 Estimasi Gaji Tahunan</p>
                    <h2>USD {salary_pred:,.0f}</h2>
                    <p>≈ USD {salary_pred/12:,.0f} per bulan</p>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.metric("Kisaran Bawah (−10%)", f"USD {salary_pred*0.9:,.0f}")
            with c3:
                st.metric("Kisaran Atas (+10%)", f"USD {salary_pred*1.1:,.0f}")

            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=salary_pred,
                number={"prefix": "USD ", "valueformat": ",.0f"},
                title={"text": "Prediksi Gaji Tahunan"},
                gauge={
                    "axis": {"range": [30000, 340000]},
                    "bar": {"color": "#3949ab"},
                    "steps": [
                        {"range": [30000,  100000], "color": "#e3f2fd"},
                        {"range": [100000, 180000], "color": "#bbdefb"},
                        {"range": [180000, 340000], "color": "#90caf9"},
                    ],
                    "threshold": {
                        "line": {"color": "#1a237e", "width": 4},
                        "thickness": 0.75,
                        "value": salary_pred,
                    },
                },
            ))
            fig_gauge.update_layout(height=300, margin=dict(t=40, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Ringkasan input
            with st.expander("📋 Lihat Ringkasan Input"):
                summary = pd.DataFrame([{
                    "Job Title": job_title, "Pengalaman": f"{experience} tahun",
                    "Pendidikan": education, "Skill": skills_count,
                    "Industri": industry, "Perusahaan": company_size,
                    "Lokasi": location, "Remote": remote_work,
                    "Sertifikasi": certifications,
                }]).T.rename(columns={0: "Nilai"})
                st.dataframe(summary, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 2 — EVALUASI
    # ─────────────────────────────────────────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-title">📊 Metrik Evaluasi Model</div>',
                    unsafe_allow_html=True)

        # Metric cards — baris atas
        cols = st.columns(5)
        icons = {"MAE": "📉", "MAPE": "📐", "MSE": "📏", "RMSE": "📊", "R²": "🎯"}
        for i, (name, (tr, te)) in enumerate(metrics.items()):
            with cols[i]:
                if name == "MAPE":
                    val_str = f"{te:.4f}%"
                    sub_str = f"Train: {tr:.4f}%"
                elif name == "R²":
                    val_str = f"{te:.4f}"
                    sub_str = f"Train: {tr:.4f}"
                else:
                    val_str = f"{te:,.0f}"
                    sub_str = f"Train: {tr:,.0f}"

                st.markdown(f"""
                <div class="metric-card">
                    <div class="label">{icons[name]} {name}</div>
                    <div class="value">{val_str}</div>
                    <div class="sub">{sub_str}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("---")
        col_a, col_b = st.columns(2)

        with col_a:
            # Tabel perbandingan lengkap
            st.markdown("**Tabel Perbandingan Train vs Test**")
            rows = []
            for name, (tr, te) in metrics.items():
                rows.append({"Metrik": name,
                             "Train": f"{tr:,.4f}{'%' if name=='MAPE' else ''}",
                             "Test":  f"{te:,.4f}{'%' if name=='MAPE' else ''}"})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            st.info(f"""
            **⏱ Waktu Training** : {train_time:.2f} detik  
            **🌳 Jumlah Pohon** : {model.best_iteration}  
            **📦 Data Train** : {len(X_train):,} baris  
            **📦 Data Test** : {len(X_test):,} baris  
            """)

        with col_b:
            # Bar chart metrik (R² saja skala 0-1, lainnya log)
            fig_met = go.Figure()
            metric_names = list(metrics.keys())
            train_vals = [metrics[m][0] for m in metric_names]
            test_vals  = [metrics[m][1] for m in metric_names]

            fig_met.add_trace(go.Bar(name="Train", x=metric_names, y=train_vals,
                                     marker_color="#3949ab"))
            fig_met.add_trace(go.Bar(name="Test",  x=metric_names, y=test_vals,
                                     marker_color="#ef5350"))
            fig_met.update_layout(
                title="Train vs Test — Semua Metrik",
                barmode="group", yaxis_type="log",
                height=320, margin=dict(t=40, b=10),
                legend=dict(orientation="h", y=1.1),
            )
            st.plotly_chart(fig_met, use_container_width=True)

        # Actual vs Predicted scatter
        st.markdown("---")
        st.markdown("**Actual vs Predicted — Test Set**")
        fig_avp = px.scatter(
            x=y_test.values, y=y_test_pred,
            labels={"x": "Actual Salary (USD)", "y": "Predicted Salary (USD)"},
            opacity=0.3, color_discrete_sequence=["#3949ab"],
        )
        lims = [y_test.min(), y_test.max()]
        fig_avp.add_trace(go.Scatter(x=lims, y=lims, mode="lines",
                                      line=dict(color="red", dash="dash"),
                                      name="Ideal"))
        fig_avp.update_layout(height=420)
        st.plotly_chart(fig_avp, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 3 — VISUALISASI TRAINING
    # ─────────────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="section-title">📈 Proses Training</div>',
                    unsafe_allow_html=True)

        col_lc, col_fi = st.columns(2)

        with col_lc:
            # Learning Curve
            train_rmse = evals_result["train"]["rmse"]
            valid_rmse = evals_result["valid"]["rmse"]
            iters = list(range(1, len(train_rmse) + 1))

            fig_lc = go.Figure()
            fig_lc.add_trace(go.Scatter(x=iters, y=train_rmse, name="Train RMSE",
                                         line=dict(color="#3949ab", width=2)))
            fig_lc.add_trace(go.Scatter(x=iters, y=valid_rmse, name="Valid RMSE",
                                         line=dict(color="#ef5350", width=2)))
            fig_lc.add_vline(x=model.best_iteration, line_dash="dash",
                              line_color="green",
                              annotation_text=f"Best ({model.best_iteration})")
            fig_lc.update_layout(
                title="Learning Curve — RMSE per Iterasi",
                xaxis_title="Iterasi (Pohon)", yaxis_title="RMSE",
                height=380, margin=dict(t=40, b=10),
                legend=dict(orientation="h", y=1.1),
            )
            st.plotly_chart(fig_lc, use_container_width=True)

        with col_fi:
            # Feature Importance
            fi_df = pd.DataFrame({
                "Fitur"     : model.feature_name(),
                "Importance": model.feature_importance(importance_type="gain"),
            }).sort_values("Importance", ascending=True)

            fig_fi = px.bar(
                fi_df, x="Importance", y="Fitur", orientation="h",
                color="Importance", color_continuous_scale="Blues",
                title="Feature Importance (Gain)",
            )
            fig_fi.update_layout(height=380, margin=dict(t=40, b=10),
                                  coloraxis_showscale=False)
            st.plotly_chart(fig_fi, use_container_width=True)

        # Residual
        st.markdown("---")
        st.markdown("**Analisis Residual — Test Set**")
        residuals = np.array(y_test) - y_test_pred

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            fig_rh = px.histogram(
                x=residuals, nbins=100,
                labels={"x": "Residual (Actual − Predicted)"},
                title="Distribusi Residual",
                color_discrete_sequence=["#7b1fa2"],
            )
            fig_rh.add_vline(x=0, line_dash="dash", line_color="red")
            fig_rh.update_layout(height=350)
            st.plotly_chart(fig_rh, use_container_width=True)

        with col_r2:
            fig_rs = px.scatter(
                x=y_test_pred, y=residuals,
                labels={"x": "Predicted Salary", "y": "Residual"},
                title="Residual vs Predicted",
                opacity=0.3, color_discrete_sequence=["#0097a7"],
            )
            fig_rs.add_hline(y=0, line_dash="dash", line_color="red")
            fig_rs.update_layout(height=350)
            st.plotly_chart(fig_rs, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 4 — EKSPLORASI DATA
    # ─────────────────────────────────────────────────────────────────────────
    with tab4:
        st.markdown('<div class="section-title">🗃️ Eksplorasi Dataset</div>',
                    unsafe_allow_html=True)

        col_d1, col_d2, col_d3, col_d4 = st.columns(4)
        col_d1.metric("Total Data", f"{len(df):,}")
        col_d2.metric("Fitur", f"{df.shape[1]-1}")
        col_d3.metric("Rata-rata Gaji", f"USD {df['salary'].mean():,.0f}")
        col_d4.metric("Median Gaji", f"USD {df['salary'].median():,.0f}")

        st.markdown("---")

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            # Distribusi salary
            fig_sal = px.histogram(df, x="salary", nbins=80,
                                   title="Distribusi Gaji",
                                   color_discrete_sequence=["#3949ab"])
            fig_sal.update_layout(height=320)
            st.plotly_chart(fig_sal, use_container_width=True)

        with col_e2:
            # Salary by job title
            jt_avg = df.groupby("job_title")["salary"].mean().reset_index()
            jt_avg = jt_avg.sort_values("salary")
            fig_jt = px.bar(jt_avg, x="salary", y="job_title", orientation="h",
                             title="Rata-rata Gaji per Job Title",
                             color="salary", color_continuous_scale="Blues")
            fig_jt.update_layout(height=320, coloraxis_showscale=False)
            st.plotly_chart(fig_jt, use_container_width=True)

        col_e3, col_e4 = st.columns(2)
        with col_e3:
            fig_exp = px.scatter(
                df.sample(3000, random_state=42),
                x="experience_years", y="salary",
                color="education_level",
                title="Pengalaman vs Gaji",
                opacity=0.5,
            )
            fig_exp.update_layout(height=320)
            st.plotly_chart(fig_exp, use_container_width=True)

        with col_e4:
            loc_avg = df.groupby("location")["salary"].mean().reset_index()
            fig_loc = px.bar(loc_avg.sort_values("salary"),
                              x="salary", y="location", orientation="h",
                              title="Rata-rata Gaji per Lokasi",
                              color="salary", color_continuous_scale="Greens")
            fig_loc.update_layout(height=320, coloraxis_showscale=False)
            st.plotly_chart(fig_loc, use_container_width=True)

        st.markdown("---")
        with st.expander("📄 Lihat Sample Data (100 baris)"):
            st.dataframe(df.sample(100, random_state=42), use_container_width=True)

else:
    st.warning("⚠️ Dataset belum ditemukan. Masukkan path CSV yang benar di sidebar, "
               "atau upload file CSV kamu.")
    st.markdown("""
    ### 🚀 Cara Menjalankan App Ini

    **1. Install dependensi:**
    ```bash
    pip install streamlit lightgbm scikit-learn pandas numpy matplotlib seaborn plotly
    ```

    **2. Letakkan file dataset di folder yang sama:**
    ```
    📁 folder_project/
    ├── app_streamlit.py
    └── job_salary_prediction_dataset.csv
    ```

    **3. Jalankan app:**
    ```bash
    streamlit run app_streamlit.py
    ```

    **4. Buka browser** → `http://localhost:8501`
    """)