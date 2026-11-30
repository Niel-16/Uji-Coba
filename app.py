import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from kmodes.kprototypes import KPrototypes
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="K-Prototypes Telco Churn", page_icon="📊", layout="wide")

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


# ----------------------------------------------------------------------------
# Fungsi bantu
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    # Pembersihan (sama seperti notebook)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes", "0": "No", "1": "Yes"}).fillna(df["SeniorCitizen"])
    return df


def prepare(df: pd.DataFrame):
    cat_cols = [c for c in df.columns if c not in NUM_COLS + ["customerID", "Churn"]]
    df_model = df[NUM_COLS + cat_cols].copy()
    scaler = StandardScaler()
    df_model[NUM_COLS] = scaler.fit_transform(df_model[NUM_COLS])
    X = df_model.to_numpy()
    cat_idx = list(range(len(NUM_COLS), df_model.shape[1]))
    return df_model, X, cat_idx, cat_cols, scaler


@st.cache_data(show_spinner=False)
def run_elbow(df: pd.DataFrame, k_max: int, n_init: int, init: str, seed: int):
    _, X, cat_idx, _, _ = prepare(df)
    costs = []
    for k in range(1, k_max + 1):
        m = KPrototypes(n_clusters=k, init=init, n_init=n_init, random_state=seed)
        m.fit(X, categorical=cat_idx)
        costs.append(m.cost_)
    return costs


@st.cache_data(show_spinner=False)
def run_final(df: pd.DataFrame, k: int, n_init: int, init: str, seed: int):
    df_model, X, cat_idx, cat_cols, scaler = prepare(df)
    kp = KPrototypes(n_clusters=k, init=init, n_init=n_init, random_state=seed)
    labels = kp.fit_predict(X, categorical=cat_idx)

    # Prototipe klaster, numerik dikembalikan ke satuan asli
    proto = pd.DataFrame(kp.cluster_centroids_, columns=NUM_COLS + cat_cols)
    proto[NUM_COLS] = scaler.inverse_transform(proto[NUM_COLS].astype(float))
    proto.index.name = "Cluster"

    # Proyeksi PCA 2D dari seluruh variabel
    X_enc = pd.get_dummies(df_model).astype(float)
    pca = PCA(n_components=2, random_state=seed)
    Z = pca.fit_transform(X_enc)
    return labels, kp.cost_, proto, Z, pca.explained_variance_ratio_


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("⚙️ Pengaturan")
uploaded = st.sidebar.file_uploader("Unggah CSV Telco Customer Churn", type="csv")
default_path = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

source = uploaded
if source is None:
    try:
        open(default_path).close()
        source = default_path
    except FileNotFoundError:
        pass

st.sidebar.markdown("---")
st.sidebar.subheader("Parameter K-Prototypes")
init = st.sidebar.selectbox("Inisialisasi", ["Cao", "Huang", "random"], index=0)
seed = st.sidebar.number_input("random_state", value=42, step=1)
k_max = st.sidebar.slider("k maksimum (Elbow)", 3, 12, 8)
n_init_elbow = st.sidebar.slider("n_init (Elbow)", 1, 10, 3)
k_opt = st.sidebar.slider("Jumlah klaster (k) model akhir", 2, 10, 3)
n_init_final = st.sidebar.slider("n_init (model akhir)", 1, 10, 5)

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("📊 Dashboard K-Prototypes: Telco Customer Churn")
st.caption("Nama: Mohammad Daniel Arrifqi  |  NRP: 5003241120")

if source is None:
    st.info("Unggah file **WA_Fn-UseC_-Telco-Customer-Churn.csv** melalui sidebar untuk memulai.")
    st.stop()

df = load_data(source)

tab_data, tab_elbow, tab_hasil, tab_profil, tab_viz = st.tabs(
    ["📁 Data", "📉 Elbow", "🧩 Hasil Klaster", "👥 Profil & Churn", "🎨 Visualisasi"]
)

# ----------------------------------------------------------------------------
# Tab Data
# ----------------------------------------------------------------------------
with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah pelanggan", f"{len(df):,}")
    c2.metric("Jumlah variabel", df.shape[1])
    c3.metric("Persentase churn", f"{(df['Churn'] == 'Yes').mean() * 100:.1f}%")
    st.subheader("Cuplikan data (setelah pembersihan)")
    st.dataframe(df.head(50), width="stretch")
    st.subheader("Statistik deskriptif variabel numerik")
    st.dataframe(df[NUM_COLS].describe().round(2), width="stretch")

# ----------------------------------------------------------------------------
# Tab Elbow
# ----------------------------------------------------------------------------
with tab_elbow:
    st.write("Metode Elbow membantu memilih jumlah klaster berdasarkan biaya (cost) K-Prototypes.")
    if st.button("▶️ Jalankan Elbow"):
        with st.spinner("Menghitung cost untuk setiap k..."):
            st.session_state["elbow"] = run_elbow(df, k_max, n_init_elbow, init, int(seed))
    if "elbow" in st.session_state:
        costs = st.session_state["elbow"]
        ed = pd.DataFrame({"k": range(1, len(costs) + 1), "Cost": costs})
        fig = px.line(ed, x="k", y="Cost", markers=True, title="Elbow K-Prototypes - Telco Churn")
        fig.update_traces(line_color="crimson")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(ed.round(2), width="stretch", hide_index=True)
    else:
        st.info("Klik tombol di atas untuk menghitung Elbow (butuh beberapa menit pada data penuh).")

# ----------------------------------------------------------------------------
# Model akhir
# ----------------------------------------------------------------------------
with st.spinner("Melatih model K-Prototypes..."):
    labels, cost, proto, Z, evr = run_final(df, k_opt, n_init_final, init, int(seed))

dfc = df.copy()
dfc["Cluster"] = labels
cluster_order = sorted(dfc["Cluster"].unique())
dfc["Cluster_str"] = dfc["Cluster"].astype(str)

# ----------------------------------------------------------------------------
# Tab Hasil Klaster
# ----------------------------------------------------------------------------
with tab_hasil:
    st.metric("Cost akhir", f"{cost:,.2f}")
    counts = dfc["Cluster"].value_counts().sort_index().rename("Jumlah").reset_index()
    counts.columns = ["Cluster", "Jumlah"]
    counts["Cluster"] = counts["Cluster"].astype(str)
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Ukuran klaster")
        st.dataframe(counts, hide_index=True, width="stretch")
    with right:
        fig = px.bar(counts, x="Cluster", y="Jumlah", color="Cluster", text="Jumlah")
        st.plotly_chart(fig, width="stretch")
    st.subheader("Prototipe klaster")
    st.dataframe(proto.round(2).astype(str), width="stretch")

# ----------------------------------------------------------------------------
# Tab Profil & Churn
# ----------------------------------------------------------------------------
with tab_profil:
    st.caption("Churn tidak ikut dalam pengklasteran; hanya dipakai untuk interpretasi.")
    prof = dfc.groupby("Cluster")[NUM_COLS].mean().round(2)
    st.subheader("Rata-rata variabel numerik per klaster")
    st.dataframe(prof, width="stretch")

    churn = pd.crosstab(dfc["Cluster"], dfc["Churn"], normalize="index").round(3)
    st.subheader("Proporsi churn per klaster")
    cl, cr = st.columns([1, 2])
    cl.dataframe(churn, width="stretch")
    ch = churn.reset_index().melt(id_vars="Cluster", var_name="Churn", value_name="Proporsi")
    ch["Cluster"] = ch["Cluster"].astype(str)
    cr.plotly_chart(
        px.bar(ch, x="Cluster", y="Proporsi", color="Churn", barmode="stack"),
        width="stretch",
    )

    st.subheader("Distribusi variabel kategorik per klaster")
    cat_choice = st.selectbox("Pilih variabel", [c for c in df.columns if c not in NUM_COLS + ["customerID", "Churn"]])
    ct = pd.crosstab(dfc["Cluster"], dfc[cat_choice], normalize="index").reset_index()
    ct = ct.melt(id_vars="Cluster", var_name=cat_choice, value_name="Proporsi")
    ct["Cluster"] = ct["Cluster"].astype(str)
    st.plotly_chart(px.bar(ct, x="Cluster", y="Proporsi", color=cat_choice, barmode="stack"),
                    width="stretch")

# ----------------------------------------------------------------------------
# Tab Visualisasi
# ----------------------------------------------------------------------------
with tab_viz:
    v1, v2 = st.columns(2)
    with v1:
        st.subheader("tenure vs MonthlyCharges")
        zdf = dfc.copy()
        zdf[NUM_COLS] = (zdf[NUM_COLS] - zdf[NUM_COLS].mean()) / zdf[NUM_COLS].std(ddof=0)
        zscore = st.checkbox("Tampilkan dalam z-score", value=True)
        pdf = zdf if zscore else dfc
        fig = px.scatter(
            pdf, x="tenure", y="MonthlyCharges", color="Cluster_str", opacity=0.5,
            category_orders={"Cluster_str": [str(c) for c in cluster_order]},
            labels={"Cluster_str": "Klaster"},
        )
        st.plotly_chart(fig, width="stretch")
    with v2:
        st.subheader("Proyeksi PCA 2D")
        zp = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "Klaster": dfc["Cluster_str"]})
        fig = px.scatter(
            zp, x="PC1", y="PC2", color="Klaster", opacity=0.5,
            category_orders={"Klaster": [str(c) for c in cluster_order]},
            labels={"PC1": f"PC1 ({evr[0]*100:.1f}%)", "PC2": f"PC2 ({evr[1]*100:.1f}%)"},
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Unduh hasil")
    st.download_button(
        "⬇️ Unduh data + label klaster (CSV)",
        dfc.drop(columns="Cluster_str").to_csv(index=False).encode("utf-8"),
        file_name="telco_kprototypes_hasil.csv",
        mime="text/csv",
    )
