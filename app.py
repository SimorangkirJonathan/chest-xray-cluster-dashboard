import streamlit as st
import pandas as pd
import plotly.express as px


# =========================================================
# 1. KONFIGURASI DASAR APLIKASI
# =========================================================

APP_TITLE = "Chest X-Ray Phenotype Cluster Explorer"
DATA_PATH = "hasil_cluster.csv"
CLUSTER_COLUMN = "cluster_label_hdbscan"


st.set_page_config(
    page_title=APP_TITLE,
    layout="wide"
)


# =========================================================
# 2. FUNGSI LOAD DATA
# =========================================================

@st.cache_data
def load_data(path):
    """
    Fungsi ini digunakan untuk membaca file CSV hasil clustering.
    Data hanya dibaca satu kali lalu disimpan di cache Streamlit
    agar aplikasi lebih cepat saat filter digunakan.
    """
    data = pd.read_csv(path)
    return data


def validate_data(data, cluster_column):
    """
    Fungsi ini memastikan kolom cluster tersedia.
    Jika kolom cluster tidak ada, aplikasi akan dihentikan.
    """
    if cluster_column not in data.columns:
        st.error(f"Kolom '{cluster_column}' tidak ditemukan di file CSV.")
        st.stop()


# =========================================================
# 3. FUNGSI PREPROCESSING RINGAN
# =========================================================

def prepare_data(data):
    """
    Fungsi ini melakukan penyesuaian ringan agar data lebih aman
    digunakan untuk visualisasi.
    """
    data = data.copy()

    if "umur" in data.columns:
        data["umur"] = pd.to_numeric(data["umur"], errors="coerce")

    if CLUSTER_COLUMN in data.columns:
        data[CLUSTER_COLUMN] = data[CLUSTER_COLUMN].astype(int)

    return data


# =========================================================
# 4. FUNGSI SIDEBAR FILTER
# =========================================================

def create_sidebar_filter(data, cluster_column):
    """
    Fungsi ini membuat filter di sidebar.
    Filter digunakan agar pengguna dapat menganalisis data berdasarkan:
    - cluster
    - jenis kelamin
    - label penyakit
    """
    st.sidebar.title("Filter Data")

    st.sidebar.markdown(
        """
        Gunakan filter ini untuk memilih data yang ingin dianalisis.
        Perubahan filter akan langsung memengaruhi grafik dan tabel.
        """
    )

    filtered_data = data.copy()

    cluster_options = sorted(data[cluster_column].dropna().unique())

    selected_clusters = st.sidebar.multiselect(
        "Pilih Cluster",
        options=cluster_options,
        default=cluster_options
    )

    filtered_data = filtered_data[filtered_data[cluster_column].isin(selected_clusters)]

    if "jenis_kelamin" in data.columns:
        gender_options = sorted(data["jenis_kelamin"].dropna().unique())

        selected_gender = st.sidebar.multiselect(
            "Pilih Jenis Kelamin",
            options=gender_options,
            default=gender_options
        )

        filtered_data = filtered_data[filtered_data["jenis_kelamin"].isin(selected_gender)]

    if "label" in data.columns:
        label_options = sorted(data["label"].dropna().unique())

        selected_labels = st.sidebar.multiselect(
            "Pilih Label Penyakit",
            options=label_options,
            default=label_options
        )

        filtered_data = filtered_data[filtered_data["label"].isin(selected_labels)]

    st.sidebar.divider()

    st.sidebar.write("Jumlah data setelah filter:")
    st.sidebar.metric("Data Ditampilkan", len(filtered_data))

    return filtered_data


# =========================================================
# 5. FUNGSI HEADER DAN PENJELASAN AWAL
# =========================================================

def show_header():
    """
    Fungsi ini menampilkan judul dan penjelasan awal aplikasi.
    """
    st.title(APP_TITLE)

    st.markdown(
        """
        Aplikasi ini digunakan untuk menampilkan dan menganalisis hasil clustering
        data pasien atau laporan penyakit toraks berdasarkan data klinis dan fitur citra X-Ray.

        Aplikasi ini bukan alat diagnosis medis otomatis. Aplikasi ini berfungsi
        sebagai alat bantu eksplorasi untuk memahami pola kelompok data yang
        terbentuk dari hasil proses clustering.
        """
    )

    with st.expander("Penjelasan singkat tentang cluster"):
        st.markdown(
            """
            Cluster adalah kelompok data yang memiliki kemiripan pola.

            Contohnya:
            - Cluster 0 berisi sekumpulan data yang memiliki pola tertentu.
            - Cluster 1 berisi data dengan pola lain.
            - Cluster 2 berisi data dengan karakteristik yang berbeda dari cluster lainnya.

            Angka cluster bukan menunjukkan tingkat keparahan penyakit.
            Angka tersebut hanya digunakan sebagai identitas kelompok.
            """
        )

    with st.expander("Batasan aplikasi"):
        st.markdown(
            """
            Aplikasi ini hanya menampilkan hasil clustering dari data yang sudah diproses sebelumnya.
            Aplikasi ini tidak melakukan prediksi diagnosis baru dari gambar X-Ray.

            Interpretasi medis tetap harus dilakukan oleh tenaga medis profesional.
            """
        )


# =========================================================
# 6. FUNGSI RINGKASAN DATA
# =========================================================

def show_summary_metrics(data, filtered_data, cluster_column):
    """
    Fungsi ini menampilkan ringkasan jumlah data utama.
    Ringkasan ini membantu pengguna memahami ukuran data yang sedang dianalisis.
    """
    total_data = len(data)
    filtered_count = len(filtered_data)
    total_cluster = data[cluster_column].nunique()
    noise_count = (data[cluster_column] == -1).sum()
    clustered_count = total_data - noise_count

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Total Data CSV", total_data)
    col2.metric("Data Ditampilkan", filtered_count)
    col3.metric("Jumlah Cluster", total_cluster)
    col4.metric("Data Noise", noise_count)
    col5.metric("Data Terklaster", clustered_count)

    st.markdown(
        """
        Keterangan:
        - Total Data CSV adalah jumlah seluruh baris data yang ada pada file hasil_cluster.csv.
        - Data Ditampilkan adalah jumlah data setelah filter diterapkan.
        - Jumlah Cluster adalah jumlah kelompok yang terbentuk.
        - Data Noise adalah data yang tidak masuk ke cluster tertentu.
        - Data Terklaster adalah data yang berhasil masuk ke salah satu cluster.
        """
    )


# =========================================================
# 7. FUNGSI VISUALISASI CLUSTER
# =========================================================

def show_cluster_distribution(filtered_data, cluster_column):
    """
    Fungsi ini menampilkan grafik jumlah data pada setiap cluster.
    Grafik ini berguna untuk melihat apakah pembagian cluster seimbang atau tidak.
    """
    st.subheader("1. Distribusi Data Berdasarkan Cluster")

    st.markdown(
        """
        Grafik ini menunjukkan jumlah data pada setiap cluster.
        Jika satu cluster memiliki jumlah data yang jauh lebih besar, berarti banyak data
        yang memiliki pola mirip dengan cluster tersebut.
        """
    )

    cluster_count = (
        filtered_data[cluster_column]
        .value_counts()
        .reset_index()
    )

    cluster_count.columns = ["Cluster", "Jumlah Data"]
    cluster_count["Cluster"] = cluster_count["Cluster"].astype(str)

    fig = px.bar(
        cluster_count,
        x="Cluster",
        y="Jumlah Data",
        text="Jumlah Data",
        title="Jumlah Data pada Setiap Cluster"
    )

    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Cluster",
        yaxis_title="Jumlah Data",
        uniformtext_minsize=8,
        uniformtext_mode="hide"
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 8. FUNGSI VISUALISASI LABEL PENYAKIT
# =========================================================

def show_label_distribution(filtered_data):
    """
    Fungsi ini menampilkan jumlah data berdasarkan label penyakit.
    Grafik ini membantu melihat label penyakit mana yang paling dominan.
    """
    if "label" not in filtered_data.columns:
        return

    st.subheader("2. Distribusi Label Penyakit")

    st.markdown(
        """
        Grafik ini menunjukkan label penyakit yang paling sering muncul
        pada data yang sedang ditampilkan.
        """
    )

    label_count = (
        filtered_data["label"]
        .value_counts()
        .reset_index()
    )

    label_count.columns = ["Label Penyakit", "Jumlah Data"]

    fig = px.bar(
        label_count,
        x="Label Penyakit",
        y="Jumlah Data",
        text="Jumlah Data",
        title="Jumlah Data Berdasarkan Label Penyakit"
    )

    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Label Penyakit",
        yaxis_title="Jumlah Data",
        xaxis_tickangle=-30,
        uniformtext_minsize=8,
        uniformtext_mode="hide"
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 9. FUNGSI VISUALISASI LABEL PER CLUSTER
# =========================================================

def show_label_by_cluster(filtered_data, cluster_column):
    """
    Fungsi ini menampilkan hubungan antara cluster dan label penyakit.
    Visualisasi ini membantu melihat label penyakit apa yang paling dominan
    pada masing-masing cluster.
    """
    if "label" not in filtered_data.columns:
        return

    st.subheader("3. Komposisi Label Penyakit pada Setiap Cluster")

    st.markdown(
        """
        Grafik ini membantu melihat isi setiap cluster berdasarkan label penyakit.
        Jika satu cluster didominasi oleh label tertentu, maka cluster tersebut
        dapat dianggap memiliki pola yang dekat dengan label tersebut.
        """
    )

    cluster_label_count = (
        filtered_data
        .groupby([cluster_column, "label"])
        .size()
        .reset_index(name="Jumlah Data")
    )

    cluster_label_count["Cluster"] = cluster_label_count[cluster_column].astype(str)

    fig = px.bar(
        cluster_label_count,
        x="Cluster",
        y="Jumlah Data",
        color="label",
        text="Jumlah Data",
        title="Komposisi Label Penyakit per Cluster",
        barmode="stack"
    )

    fig.update_layout(
        xaxis_title="Cluster",
        yaxis_title="Jumlah Data",
        legend_title="Label Penyakit"
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 10. FUNGSI VISUALISASI JENIS KELAMIN PER CLUSTER
# =========================================================

def show_gender_by_cluster(filtered_data, cluster_column):
    """
    Fungsi ini menampilkan distribusi jenis kelamin pada setiap cluster.
    Visualisasi ini berguna untuk melihat apakah cluster tertentu lebih banyak
    berisi data laki-laki atau perempuan.
    """
    if "jenis_kelamin" not in filtered_data.columns:
        return

    st.subheader("4. Distribusi Jenis Kelamin pada Setiap Cluster")

    st.markdown(
        """
        Grafik ini menunjukkan komposisi jenis kelamin pada setiap cluster.
        Informasi ini dapat membantu analisis demografis sederhana.
        """
    )

    gender_count = (
        filtered_data
        .groupby([cluster_column, "jenis_kelamin"])
        .size()
        .reset_index(name="Jumlah Data")
    )

    gender_count["Cluster"] = gender_count[cluster_column].astype(str)

    fig = px.bar(
        gender_count,
        x="Cluster",
        y="Jumlah Data",
        color="jenis_kelamin",
        text="Jumlah Data",
        title="Distribusi Jenis Kelamin per Cluster",
        barmode="group"
    )

    fig.update_layout(
        xaxis_title="Cluster",
        yaxis_title="Jumlah Data",
        legend_title="Jenis Kelamin"
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 11. FUNGSI VISUALISASI UMUR
# =========================================================

def show_age_distribution(filtered_data, cluster_column):
    """
    Fungsi ini menampilkan distribusi umur pasien.
    Jika kolom umur tersedia, pengguna dapat melihat sebaran umur pada data.
    """
    if "umur" not in filtered_data.columns:
        return

    st.subheader("5. Distribusi Umur Pasien")

    st.markdown(
        """
        Grafik ini menunjukkan sebaran umur pasien pada data yang sedang ditampilkan.
        Grafik ini dapat membantu melihat kelompok usia yang dominan.
        """
    )

    age_data = filtered_data.dropna(subset=["umur"]).copy()

    if len(age_data) == 0:
        st.warning("Data umur tidak tersedia untuk divisualisasikan.")
        return

    age_data["Cluster"] = age_data[cluster_column].astype(str)

    fig = px.histogram(
        age_data,
        x="umur",
        color="Cluster",
        nbins=20,
        title="Sebaran Umur Pasien Berdasarkan Cluster"
    )

    fig.update_layout(
        xaxis_title="Umur",
        yaxis_title="Jumlah Data",
        legend_title="Cluster"
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 12. FUNGSI RINGKASAN SETIAP CLUSTER
# =========================================================

def show_cluster_summary(filtered_data, cluster_column):
    """
    Fungsi ini menampilkan ringkasan detail untuk setiap cluster.
    Ringkasan berisi:
    - jumlah data
    - label dominan
    - distribusi label
    - distribusi jenis kelamin
    - statistik umur
    - contoh clinical report
    """
    st.subheader("6. Ringkasan Detail Setiap Cluster")

    st.markdown(
        """
        Bagian ini digunakan untuk membaca karakteristik setiap cluster secara lebih detail.
        Analisis ini penting untuk memahami isi cluster, bukan hanya melihat jumlah datanya.
        """
    )

    cluster_list = sorted(filtered_data[cluster_column].dropna().unique())

    for cluster_id in cluster_list:
        cluster_data = filtered_data[filtered_data[cluster_column] == cluster_id]

        with st.expander(f"Cluster {cluster_id} - {len(cluster_data)} data"):
            st.write(
                f"Cluster ini berisi {len(cluster_data)} data pasien atau laporan "
                f"yang memiliki kemiripan pola berdasarkan hasil clustering."
            )

            if "label" in cluster_data.columns:
                dominant_label = cluster_data["label"].mode()[0]

                st.markdown("Label dominan:")
                st.info(dominant_label)

                label_summary = (
                    cluster_data["label"]
                    .value_counts()
                    .reset_index()
                )

                label_summary.columns = ["Label Penyakit", "Jumlah Data"]

                st.markdown("Distribusi label penyakit dalam cluster:")
                st.dataframe(label_summary, use_container_width=True, hide_index=True)

            if "jenis_kelamin" in cluster_data.columns:
                gender_summary = (
                    cluster_data["jenis_kelamin"]
                    .value_counts()
                    .reset_index()
                )

                gender_summary.columns = ["Jenis Kelamin", "Jumlah Data"]

                st.markdown("Distribusi jenis kelamin dalam cluster:")
                st.dataframe(gender_summary, use_container_width=True, hide_index=True)

            if "umur" in cluster_data.columns:
                age_data = cluster_data["umur"].dropna()

                if len(age_data) > 0:
                    col1, col2, col3 = st.columns(3)

                    col1.metric("Rata-rata Umur", f"{age_data.mean():.1f}")
                    col2.metric("Umur Minimum", f"{age_data.min():.0f}")
                    col3.metric("Umur Maksimum", f"{age_data.max():.0f}")

            if "clinical_report" in cluster_data.columns:
                st.markdown("Contoh clinical report dalam cluster:")

                reports = cluster_data["clinical_report"].dropna().head(5)

                for index, report in enumerate(reports, start=1):
                    st.markdown(f"Contoh {index}:")
                    st.write(report)


# =========================================================
# 13. FUNGSI TABEL DATA
# =========================================================

def show_data_table(filtered_data):
    """
    Fungsi ini menampilkan tabel data hasil clustering.
    Kolom yang ditampilkan dipilih agar lebih mudah dibaca.
    """
    st.subheader("7. Tabel Data Hasil Clustering")

    st.markdown(
        """
        Tabel ini menampilkan data hasil clustering secara detail.
        Gunakan tabel ini untuk memeriksa isi data satu per satu.
        """
    )

    preferred_columns = [
        "image_file",
        "umur",
        "jenis_kelamin",
        "clinical_report",
        "cluster_label_hdbscan",
        "cluster_prob_hdbscan",
        "label"
    ]

    available_columns = [
        col for col in preferred_columns
        if col in filtered_data.columns
    ]

    st.dataframe(
        filtered_data[available_columns],
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 14. FUNGSI DOWNLOAD DATA
# =========================================================

def show_download_button(filtered_data):
    """
    Fungsi ini menyediakan tombol untuk mengunduh data yang sedang ditampilkan.
    Data yang diunduh mengikuti filter yang sedang aktif.
    """
    csv_data = filtered_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Data Terfilter",
        data=csv_data,
        file_name="filtered_hasil_cluster.csv",
        mime="text/csv"
    )


# =========================================================
# 15. FUNGSI PENUTUP
# =========================================================

def show_conclusion():
    """
    Fungsi ini menampilkan kesimpulan penggunaan aplikasi.
    """
    st.subheader("Kesimpulan")

    st.markdown(
        """
        Aplikasi ini membantu pengguna memahami hasil clustering data penyakit toraks
        melalui beberapa visualisasi dan ringkasan cluster.

        Fokus utama aplikasi ini adalah eksplorasi pola data, bukan prediksi diagnosis.
        Oleh karena itu, hasil cluster perlu dibaca sebagai hasil pengelompokan data,
        bukan sebagai keputusan medis.
        """
    )


# =========================================================
# 16. FUNGSI UTAMA APLIKASI
# =========================================================

def main():
    """
    Fungsi utama yang menjalankan seluruh bagian aplikasi.
    Alur aplikasi:
    1. Membaca data
    2. Validasi data
    3. Menampilkan header
    4. Membuat filter
    5. Menampilkan ringkasan dan visualisasi
    6. Menampilkan tabel dan tombol download
    """
    data = load_data(DATA_PATH)
    validate_data(data, CLUSTER_COLUMN)
    data = prepare_data(data)

    show_header()

    st.divider()

    filtered_data = create_sidebar_filter(data, CLUSTER_COLUMN)

    if len(filtered_data) == 0:
        st.warning("Tidak ada data yang sesuai dengan filter yang dipilih.")
        st.stop()

    show_summary_metrics(data, filtered_data, CLUSTER_COLUMN)

    st.divider()

    show_cluster_distribution(filtered_data, CLUSTER_COLUMN)

    st.divider()

    show_label_distribution(filtered_data)

    st.divider()

    show_label_by_cluster(filtered_data, CLUSTER_COLUMN)

    st.divider()

    show_gender_by_cluster(filtered_data, CLUSTER_COLUMN)

    st.divider()

    show_age_distribution(filtered_data, CLUSTER_COLUMN)

    st.divider()

    show_cluster_summary(filtered_data, CLUSTER_COLUMN)

    st.divider()

    show_data_table(filtered_data)

    st.divider()

    show_download_button(filtered_data)

    st.divider()

    show_conclusion()


# =========================================================
# 17. MENJALANKAN APLIKASI
# =========================================================

if __name__ == "__main__":
    main()