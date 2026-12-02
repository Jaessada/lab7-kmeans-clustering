from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. กำหนดตำแหน่งไฟล์ CSV
DATA_PATH = Path(__file__).resolve().parent / "World Population Growth.csv"


# 2. ฟังก์ชันอ่านและทำความสะอาดข้อมูล (Data Cleaning)
@st.cache_data
def load_data():
  df = pd.read_csv(DATA_PATH)

  # ทำความสะอาดข้อมูลตัวเลข
  df["Population_clean"] = (
      df["Population"].astype(str).str.replace(",", "").astype(float)
  )
  df["Yearly_Growth_clean"] = (
      df["Yearly Growth %"].astype(str).str.replace("%", "").astype(float)
  )
  df["Density_clean"] = pd.to_numeric(df["Density (Pop/km2)"], errors="coerce")

  # ลบแถวที่มีค่าสูญหาย (ถ้ามี)
  df = df.dropna(
      subset=["Population_clean", "Yearly_Growth_clean", "Density_clean"]
  ).reset_index(drop=True)
  return df


# 3. ตั้งค่าหน้าเว็บ Streamlit
st.set_page_config(
    page_title="Lab 7: K-Means Clustering", page_icon="📊", layout="wide"
)
st.title("Lab 7: K-Means Clustering")
st.caption("เว็ปแอปพลิเคชันแบ่งกลุ่มข้อมูลประชากรโลกด้วย K-Means Clustering")

df = load_data()

# 4. เมนูแถบข้าง (Sidebar) สำหรับปรับแต่งค่า
with st.sidebar:
  st.header("ตั้งค่าการแบ่งกลุ่ม (Setting)")

  # แมปชื่อป้ายกำกับกับคอลัมน์จริง
  feature_options = {
      "Population (ประชากร)": "Population_clean",
      "Yearly Growth % (อัตราการเติบโต)": "Yearly_Growth_clean",
      "Density Pop/km2 (ความหนาแน่น)": "Density_clean",
  }

  # เลือกฟีเจอร์ที่จะใช้ในการจัดกลุ่ม (เลือกกี่ฟีเจอร์ก็ได้)
  selected_labels = st.multiselect(
      "เลือก Features สำหรับการจัดกลุ่ม:",
      options=list(feature_options.keys()),
      default=[
          "Population (ประชากร)",
          "Yearly Growth % (อัตราการเติบโต)",
          "Density Pop/km2 (ความหนาแน่น)",
      ],
  )

  # ปรับค่าจำนวนกลุ่ม K
  k_clusters = st.slider(
      "เลือกจำนวนกลุ่ม (K):", min_value=2, max_value=8, value=3
  )

  # ตัวเลือก Feature Scaling
  use_scaling = st.checkbox("ทำ Feature Scaling (StandardScaler)", value=True)

# 5. การประมวลผลและการแสดงผล
if len(selected_labels) < 2:
  st.warning("⚠️️ กรุณาเลือกอย่างน้อย 2 Features เพื่อสร้างกราฟและประมวลผล")
else:
  # แปลงป้ายชื่อเป็นชื่อคอลัมน์จริง
  feature_cols = [feature_options[lbl] for lbl in selected_labels]
  X = df[feature_cols].values

  # ปรับ Scale ของข้อมูลเพื่อให้ทุกฟีเจอร์มีน้ำหนักเท่ากัน
  if use_scaling:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
  else:
    X_scaled = X

  # รันโมเดล K-Means
  kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
  df["Cluster"] = kmeans.fit_predict(X_scaled)

  # แสดงผลการทำงานแบ่งเป็น 2 คอลัมน์
  col1, col2 = st.columns([1, 2])

  with col1:
    st.subheader("📌 สรุปผลการจัดกลุ่ม")
    st.write(f"- **จำนวน Features ที่ใช้:** {len(selected_labels)} ฟีเจอร์")
    st.write(f"- **จำนวนกลุ่ม (K):** {k_clusters} กลุ่ม")

    # จำนวนข้อมูลในแต่ละกลุ่ม
    cluster_counts = (
        df["Cluster"]
        .value_counts()
        .sort_index()
        .rename(index=lambda x: f"Cluster {x}")
    )
    st.write("**จำนวนสมาชิกในแต่ละ Cluster:**")
    st.dataframe(cluster_counts, use_container_width=True)

  with col2:
    st.subheader("📈 กราฟกระจายตัวของข้อมูล (Scatter Plot)")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.scatterplot(
        x=df[feature_cols[0]],
        y=df[feature_cols[1]],
        hue=df["Cluster"],
        palette="Set2",
        s=80,
        ax=ax,
    )

    if use_scaling:
      cluster_centers = scaler.inverse_transform(kmeans.cluster_centers_)
    else:
      cluster_centers = kmeans.cluster_centers_

    cluster_colors = sns.color_palette("Set2", n_colors=k_clusters)
    ax.scatter(
        cluster_centers[:, 0],
        cluster_centers[:, 1],
        s=220,
        marker="X",
        c=cluster_colors,
        edgecolors="black",
        linewidths=1.5,
        label="Centroid",
        zorder=3,
    )

    for cluster_id, center in enumerate(cluster_centers):
      x_center, y_center = center[:2]
      ax.annotate(
          f"C{cluster_id}",
          (x_center, y_center),
          xytext=(8, 8),
          textcoords="offset points",
          fontsize=9,
          fontweight="bold",
          color="black",
          bbox={"boxstyle": "round,pad=0.2", "fc": "white", "alpha": 0.8},
      )

    plot_labels = [label.split(" (", 1)[0] for label in selected_labels]
    ax.set_title(
      f"K-Means Clustering (K={k_clusters}): {plot_labels[0]} vs"
      f" {plot_labels[1]}"
    )
    ax.legend(title="Cluster")
    st.pyplot(fig)

  # ค่าเฉลี่ยของแต่ละกลุ่ม (Centroids)
  st.subheader("📊 ค่าเฉลี่ยของแต่ละกลุ่ม (Cluster Centers)")
  cluster_summary = df.groupby("Cluster")[feature_cols].mean()
  cluster_summary.columns = selected_labels

  # แสดงค่าเฉลี่ยแบบบัตรสำหรับแต่ละกลุ่ม
  cluster_cols = st.columns(len(cluster_summary.index))
  for col_index, (cluster_id, row) in enumerate(cluster_summary.iterrows()):
      with cluster_cols[col_index]:
          st.markdown(f"### Cluster {cluster_id}")
          for feature_name, value in row.items():
              st.metric(
                  label=feature_name,
                  value=f"{value:.2f}",
                  delta=None,
              )

  st.dataframe(cluster_summary.style.highlight_max(axis=0, color="#d6f5d6"))

  # แสดงผลตารางข้อมูลทั้งหมดพร้อม Label กลุ่ม
  st.subheader("📋 ตารางข้อมูลหลังจัดกลุ่มเรียบร้อยแล้ว")
  display_cols = [
      "Year",
      "Population",
      "Yearly Growth %",
      "Density (Pop/km2)",
      "Cluster",
  ]
  st.dataframe(df[display_cols], use_container_width=True)