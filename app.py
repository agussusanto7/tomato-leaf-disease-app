"""Streamlit web application for tomato leaf disease classification (EfficientNetB0 S1)."""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd
from PIL import Image
import streamlit as st

from disease_info import CLASS_NAMES, DISEASE_INFO
from model_utils import CONFIDENCE_THRESHOLD, LoadedModelBundle, load_model_bundle, predict_image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_images")

RESEARCH_TITLE = (
    "Klasifikasi Penyakit Daun Tomat pada Dataset PlantVillage Menggunakan Transfer Learning "
    "DenseNet121, MobileNetV2, dan EfficientNetB0 dengan Skenario Augmentasi dan Preprocessing CLAHE"
)
TEAM_MEMBERS = [
    ("Agus Susanto", "202310370311373"),
    ("Boby Yohansyah", "202310370311374"),
]
AFFILIATION = "Program Studi Informatika • Fakultas Teknik • Universitas Muhammadiyah Malang (2026)"

CLASS_CATEGORY = {
    "Healthy": ("Sehat", "green"),
    "Bacterial_spot": ("Bakteri", "orange"),
    "Early_blight": ("Jamur", "blue"),
    "Late_blight": ("Oomycete", "blue"),
    "Leaf_Mold": ("Jamur", "blue"),
    "Septoria_leaf_spot": ("Jamur", "blue"),
    "Target_Spot": ("Jamur", "blue"),
    "Spider_mites Two-spotted_spider_mite": ("Hama Tungau", "red"),
    "Tomato_Yellow_Leaf_Curl_Virus": ("Virus", "violet"),
    "Tomato_mosaic_virus": ("Virus", "violet"),
}

st.set_page_config(
    page_title="Klasifikasi Penyakit Daun Tomat | UMM",
    page_icon=":material/eco:",
    layout="wide",
)


@st.cache_resource
def get_model_bundle() -> LoadedModelBundle:
    return load_model_bundle()


def _list_sample_images() -> list[str]:
    if not os.path.isdir(SAMPLE_DIR):
        return []
    return sorted(
        f
        for f in os.listdir(SAMPLE_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )


def _responsive_slots(count: int, min_column_width: int, gap: str = "small"):
    """Create responsive grid cells on Streamlit >=1.65 with st.columns fallback."""
    if hasattr(st, "grid"):
        grid = st.grid(columns="auto", min_column_width=min_column_width, gap=gap)
        return [grid.cell() for _ in range(count)]
    return list(st.columns(count, gap=gap))


def _render_research_header(bundle: LoadedModelBundle) -> None:
    """Display responsive academic header with research title, team members, and NIMs."""
    with st.container(border=True):
        with st.container(horizontal=True):
            st.badge("Final Project Pembelajaran Mesin", icon=":material/school:", color="blue")
            st.badge("Informatika UMM • 2026", icon=":material/apartment:", color="gray")
            st.badge("EfficientNetB0 • Skenario 1", icon=":material/neurology:", color="green")
            if bundle.is_trained:
                st.badge("Model Terlatih Aktif", icon=":material/check_circle:", color="green")
            else:
                st.badge("Mode Simulasi", icon=":material/warning:", color="orange")

        st.title(":material/eco: Klasifikasi Penyakit Daun Tomat", anchor=False)
        st.markdown(f"**{RESEARCH_TITLE}**")

        cards = _responsive_slots(3, min_column_width=210, gap="small")
        with cards[0]:
            with st.container(border=True):
                st.markdown(f":material/person: **{TEAM_MEMBERS[0][0]}**")
                st.caption(f"NIM: `{TEAM_MEMBERS[0][1]}`")
        with cards[1]:
            with st.container(border=True):
                st.markdown(f":material/person: **{TEAM_MEMBERS[1][0]}**")
                st.caption(f"NIM: `{TEAM_MEMBERS[1][1]}`")
        with cards[2]:
            with st.container(border=True):
                st.markdown(":material/science: **Bidang Minat: Sains Data**")
                st.caption("Prodi Informatika, Fakultas Teknik UMM")


def _render_prediction_page(bundle: LoadedModelBundle) -> None:
    if not bundle.is_trained:
        st.warning(
            f"{bundle.status_message}\n\n"
            "Untuk hasil diagnosis sesungguhnya, letakkan file `efficientnetb0_S1.keras` "
            "(atau `.weights.h5` / `.tflite`) dari output Kaggle ke folder `app/models/`, "
            "lalu muat ulang halaman.",
            title="Mode Verifikasi Antarmuka (Model Belum Terlatih)",
            icon=":material/warning:",
        )
    else:
        st.caption(
            f":material/check_circle: {bundle.status_message} • "
            "Preprocessing otomatis: konversi RGB, resize bilinear 224×224, skala float32 [0, 255] (tanpa CLAHE)"
        )

    with st.container(border=True):
        st.subheader(":material/upload_file: Pilih Sumber Gambar", anchor=False)
        source_mode = st.segmented_control(
            "Sumber citra daun tomat",
            ["Unggah Gambar (JPG/PNG)", "Ambil Foto Kamera", "Contoh Gambar Uji"],
            default="Unggah Gambar (JPG/PNG)",
            key="source_mode",
            label_visibility="collapsed",
        )
        if source_mode is None:
            source_mode = "Unggah Gambar (JPG/PNG)"

        pil_image: Optional[Image.Image] = None
        image_label = ""

        if source_mode == "Unggah Gambar (JPG/PNG)":
            uploaded = st.file_uploader(
                "Unggah foto daun tomat (JPG, JPEG, atau PNG)",
                type=["jpg", "jpeg", "png"],
                help="Gunakan foto satu helai daun tomat dengan pencahayaan cukup.",
                key="file_uploader",
            )
            if uploaded is not None:
                try:
                    pil_image = Image.open(uploaded)
                    pil_image.load()
                    image_label = uploaded.name
                except Exception as exc:
                    st.error(f"Gagal membaca file gambar: {exc}", icon=":material/error:")

        elif source_mode == "Ambil Foto Kamera":
            camera_photo = st.camera_input(
                "Arahkan kamera ke daun tomat lalu ambil foto",
                key="camera_input",
            )
            if camera_photo is not None:
                try:
                    pil_image = Image.open(camera_photo)
                    pil_image.load()
                    image_label = "Foto Kamera"
                except Exception as exc:
                    st.error(f"Gagal memproses foto kamera: {exc}", icon=":material/error:")

        else:
            samples = _list_sample_images()
            if not samples:
                st.info("Belum ada gambar contoh di folder `app/sample_images/`.")
            else:
                selected_sample = st.selectbox(
                    "Pilih contoh citra uji dari dataset test set:",
                    samples,
                    key="sample_select",
                )
                sample_path = os.path.join(SAMPLE_DIR, selected_sample)
                pil_image = Image.open(sample_path)
                pil_image.load()
                image_label = selected_sample

    if pil_image is None:
        with st.container(border=True):
            st.markdown("#### :material/lightbulb: Panduan Pengambilan Foto Daun")
            tip_cards = _responsive_slots(3, min_column_width=210, gap="medium")
            with tip_cards[0]:
                st.markdown("**1. Fokus Satu Helai Daun**")
                st.caption("Pastikan bercak atau gejala utama pada daun tampak jelas dan tidak terpotong.")
            with tip_cards[1]:
                st.markdown("**2. Pencahayaan Merata**")
                st.caption("Hindari bayangan gelap berlebih atau pantulan cahaya terlalu silau.")
            with tip_cards[2]:
                st.markdown("**3. Latar Sederhana**")
                st.caption("Model dilatih pada dataset PlantVillage berlatar seragam, sehingga latar polos memberi hasil terbaik.")
        return

    panel_img, panel_res = _responsive_slots(2, min_column_width=320, gap="large")

    with panel_img:
        with st.container(border=True):
            st.subheader(":material/image: Citra Masukan", anchor=False)
            st.image(
                pil_image,
                caption=f"{image_label} ({pil_image.size[0]}×{pil_image.size[1]} piksel)",
                width="stretch",
            )
            st.markdown(f"**Berkas:** `{image_label}`")
            st.caption(
                f"Resolusi asli `{pil_image.size[0]}×{pil_image.size[1]} px` • Dinormalisasi ke `224×224×3`"
            )

    with panel_res:
        with st.container(border=True):
            st.subheader(":material/biotech: Hasil Klasifikasi", anchor=False)
            result = predict_image(bundle, pil_image)
            info = DISEASE_INFO[result.top_class]
            cat_label, cat_color = CLASS_CATEGORY.get(result.top_class, ("Penyakit", "blue"))

            for msg in result.warnings:
                if result.is_low_confidence and "Confidence rendah" in msg:
                    st.error(
                        msg,
                        title="Confidence Rendah — Perlu Verifikasi",
                        icon=":material/error:",
                    )
                else:
                    st.warning(msg, icon=":material/warning:")

            # Render disease name in a full-width wrapping container so long names never ellipsize
            with st.container(border=True):
                st.caption("Prediksi Utama")
                st.markdown(f"### {info['nama_id']}")
                with st.container(horizontal=True):
                    st.badge(cat_label, color=cat_color)
                    if result.is_low_confidence:
                        st.badge("Confidence Rendah", color="red")
                    else:
                        st.badge("Keyakinan Tinggi", color="green")
                st.markdown(f"**Label dataset:** `{result.top_class}`")
                st.markdown(f"**Patogen / Penyebab:** {info['patogen']}")

            kpi_slots = _responsive_slots(2, min_column_width=155, gap="small")
            with kpi_slots[0]:
                st.metric(
                    label="Tingkat Keyakinan",
                    value=f"{result.top_confidence * 100:.2f}%",
                    border=True,
                )
            with kpi_slots[1]:
                st.metric(
                    label="Selisih vs #2",
                    value=f"+{result.margin_top1_top2 * 100:.1f} poin",
                    border=True,
                )

            st.markdown("#### Top-3 Probabilitas Kelas")
            for rank, (cls_name, prob) in enumerate(result.top3, start=1):
                cls_label = DISEASE_INFO[cls_name]["nama_id"]
                st.markdown(f"**{rank}. {cls_label}** (`{cls_name}`) — **{prob * 100:.2f}%**")
                st.progress(min(max(float(prob), 0.0), 1.0))

            with st.expander("Ringkasan Penyakit & Saran Penanganan", icon=":material/menu_book:", expanded=True):
                st.markdown(f"**Ringkasan:** {info['ringkasan']}")
                st.markdown(f"**Gejala visual utama:** {info['gejala']}")
                st.markdown(f"**Saran penanganan:** {info['penanganan']}")

            with st.expander("Distribusi Probabilitas Seluruh 10 Kelas", icon=":material/bar_chart:", expanded=False):
                dist_rows = [
                    {
                        "Kelas Singkat": DISEASE_INFO[c]["nama_id"].split(" (")[0],
                        "Kelas Lengkap": DISEASE_INFO[c]["nama_id"],
                        "Label Dataset": c,
                        "Probabilitas (%)": round(float(p) * 100, 2),
                    }
                    for c, p in zip(CLASS_NAMES, result.all_probs)
                ]
                dist_df = pd.DataFrame(dist_rows).sort_values("Probabilitas (%)", ascending=False).reset_index(drop=True)
                st.bar_chart(
                    dist_df.set_index("Kelas Singkat")[["Probabilitas (%)"]],
                    horizontal=True,
                    width="stretch",
                )
                st.dataframe(
                    dist_df[["Kelas Lengkap", "Label Dataset", "Probabilitas (%)"]],
                    width="stretch",
                    hide_index=True,
                )

            st.caption(
                f"Catatan: classifier closed-set 10 kelas daun tomat (ambang peringatan confidence < {CONFIDENCE_THRESHOLD * 100:.0f}%). "
                "Citra non-daun tetap dipetakan ke kelas terdekat dan ditandai melalui peringatan."
            )


def _matches_category(cls_name: str, selected_cat: str) -> bool:
    if selected_cat == "Semua":
        return True
    if selected_cat == "Sehat":
        return cls_name == "Healthy"
    if selected_cat == "Jamur & Oomycete":
        return cls_name in {"Early_blight", "Late_blight", "Leaf_Mold", "Septoria_leaf_spot", "Target_Spot"}
    return cls_name in {"Bacterial_spot", "Spider_mites Two-spotted_spider_mite", "Tomato_Yellow_Leaf_Curl_Virus", "Tomato_mosaic_virus"}


def _render_catalog_page() -> None:
    st.subheader(":material/menu_book: Katalog 10 Kelas Daun Tomat", anchor=False)
    st.caption(
        "Panduan gejala visual, penyebab patogen, dan langkah penanganan awal untuk ke-10 kelas pada dataset PlantVillage."
    )

    with st.container(border=True):
        f1, f2 = _responsive_slots(2, min_column_width=280, gap="medium")
        with f1:
            query = st.text_input(
                "Cari nama penyakit atau patogen",
                placeholder="Misal: blight, virus, Xanthomonas...",
                key="catalog_search",
            ).strip().lower()
        with f2:
            with st.container():
                selected_cat = st.segmented_control(
                    "Filter kategori",
                    ["Semua", "Sehat", "Jamur & Oomycete", "Bakteri, Virus & Hama"],
                    default="Semua",
                    key="catalog_filter",
                )
                if selected_cat is None:
                    selected_cat = "Semua"

    filtered_classes = [
        cls_name
        for cls_name in CLASS_NAMES
        if _matches_category(cls_name, selected_cat)
        and (
            not query
            or query in cls_name.lower()
            or query in DISEASE_INFO[cls_name]["nama_id"].lower()
            or query in DISEASE_INFO[cls_name]["patogen"].lower()
        )
    ]

    if not filtered_classes:
        st.info("Tidak ada kelas yang cocok dengan kata kunci atau filter tersebut.")
        return

    slots = _responsive_slots(len(filtered_classes), min_column_width=320, gap="medium")
    for slot, cls_name in zip(slots, filtered_classes):
        info = DISEASE_INFO[cls_name]
        cat_label, cat_color = CLASS_CATEGORY.get(cls_name, ("Penyakit", "blue"))
        with slot:
            with st.container(border=True):
                st.badge(cat_label, color=cat_color)
                st.markdown(f"#### {info['nama_id']}")
                st.caption(f"Label dataset: `{cls_name}`")
                st.markdown(f"**Patogen / Penyebab:** {info['patogen']}")
                with st.expander("Lihat ringkasan, gejala & penanganan", expanded=(len(filtered_classes) <= 4)):
                    st.markdown(f"**Ringkasan:** {info['ringkasan']}")
                    st.markdown(f"**Gejala:** {info['gejala']}")
                    st.markdown(f"**Saran Penanganan:** {info['penanganan']}")


def _render_about_page() -> None:
    st.subheader(":material/analytics: Ringkasan Performa Model Terbaik (EfficientNetB0 • Skenario 1)", anchor=False)
    kpi_cards = _responsive_slots(4, min_column_width=170, gap="small")
    with kpi_cards[0]:
        st.metric("Accuracy Uji", "96,41%", "3.150 uji", border=True)
    with kpi_cards[1]:
        st.metric("Weighted F1", "96,41%", "Prec 96,48%", border=True)
    with kpi_cards[2]:
        st.metric("ROC-AUC Macro", "0,9973", "10 kelas OvR", border=True)
    with kpi_cards[3]:
        st.metric("Parameter", "4,84 Juta", "4.842.413", border=True)

    info_slots = _responsive_slots(2, min_column_width=320, gap="medium")
    with info_slots[0]:
        with st.container(border=True):
            st.markdown("#### :material/groups: Identitas Penelitian & Tim")
            st.markdown(f"**Judul Penelitian:** {RESEARCH_TITLE}")
            st.markdown(f"**Peneliti 1:** {TEAM_MEMBERS[0][0]} (NIM `{TEAM_MEMBERS[0][1]}`)")
            st.markdown(f"**Peneliti 2:** {TEAM_MEMBERS[1][0]} (NIM `{TEAM_MEMBERS[1][1]}`)")
            st.caption(AFFILIATION)
    with info_slots[1]:
        with st.container(border=True):
            st.markdown("#### :material/neurology: Spesifikasi Arsitektur & Pelatihan")
            st.markdown(
                "- **Backbone:** `EfficientNetB0` pralatih ImageNet (Skenario 1: citra RGB `224×224` asli tanpa CLAHE)\n"
                "- **Classification Head:** `GlobalAveragePooling2D` → `Dense(512, L2)` → `BatchNorm` → `ReLU` → `Dropout(0.4)` → `Dense(256, L2)` → `BatchNorm` → `ReLU` → `Dropout(0.2)` → `Dense(10, Softmax)`\n"
                "- **Strategi Latih:** Dua fase (`AdamW`, label smoothing `0,1`, *class weights*, pembagian `14.699 / 3.150 / 3.150`)"
            )

    with st.container(border=True):
        st.subheader(":material/table_chart: Perbandingan Seluruh Skenario pada Data Uji (3.150 Citra)", anchor=False)
        comp_df = pd.DataFrame(
            [
                {"Skenario": "S1 (Data Asli)", "Model": "DenseNet121", "Accuracy (%)": 95.94, "F1-Score (%)": 95.94, "ROC-AUC": 0.9964, "Param (Juta)": 7.70, "Waktu Latih (mnt)": "66,62"},
                {"Skenario": "S1 (Data Asli)", "Model": "MobileNetV2", "Accuracy (%)": 94.95, "F1-Score (%)": 94.95, "ROC-AUC": 0.9941, "Param (Juta)": 3.05, "Waktu Latih (mnt)": "54,10"},
                {"Skenario": "S1 (Data Asli)", "Model": "EfficientNetB0 (Terbaik)", "Accuracy (%)": 96.41, "F1-Score (%)": 96.41, "ROC-AUC": 0.9973, "Param (Juta)": 4.84, "Waktu Latih (mnt)": "61,71"},
                {"Skenario": "S2 (Augmentasi)", "Model": "DenseNet121†", "Accuracy (%)": 96.41, "F1-Score (%)": 96.41, "ROC-AUC": 0.9977, "Param (Juta)": 7.70, "Waktu Latih (mnt)": "–"},
                {"Skenario": "S2 (Augmentasi)", "Model": "MobileNetV2", "Accuracy (%)": 93.24, "F1-Score (%)": 93.26, "ROC-AUC": 0.9957, "Param (Juta)": 3.05, "Waktu Latih (mnt)": "41,98"},
                {"Skenario": "S2 (Augmentasi)", "Model": "EfficientNetB0", "Accuracy (%)": 95.68, "F1-Score (%)": 95.67, "ROC-AUC": 0.9972, "Param (Juta)": 4.84, "Waktu Latih (mnt)": "56,18"},
                {"Skenario": "S3 (CLAHE+Aug)", "Model": "DenseNet121", "Accuracy (%)": 95.71, "F1-Score (%)": 95.71, "ROC-AUC": 0.9970, "Param (Juta)": 7.70, "Waktu Latih (mnt)": "95,09"},
                {"Skenario": "S3 (CLAHE+Aug)", "Model": "MobileNetV2", "Accuracy (%)": 89.94, "F1-Score (%)": 90.02, "ROC-AUC": 0.9949, "Param (Juta)": 3.05, "Waktu Latih (mnt)": "42,51"},
                {"Skenario": "S3 (CLAHE+Aug)", "Model": "EfficientNetB0", "Accuracy (%)": 95.90, "F1-Score (%)": 95.90, "ROC-AUC": 0.9975, "Param (Juta)": 4.84, "Waktu Latih (mnt)": "56,48"},
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)
        st.caption("Catatan (†): pada artikel penelitian, hasil DenseNet121 S2 merujuk pada eksekusi replikasi awal dengan konfigurasi identik.")

    st.info(
        "Dataset PlantVillage berisi citra daun tunggal pada latar belakang laboratorium seragam, "
        "sehingga performa pada foto lapangan langsung dengan latar kompleks dapat berbeda dan disarankan tetap diverifikasi secara agronomi. "
        "Pada pengujian data uji, kesalahan terbanyak terjadi antara kelas Late blight dan Leaf mold karena kemiripan gejala bercak.",
        title="Batasan Penerapan",
        icon=":material/info:",
    )


def main() -> None:
    bundle = get_model_bundle()

    with st.sidebar:
        st.markdown("### :material/eco: TomatoLeaf AI")
        st.caption("Final Project • Informatika UMM 2026")
        page = st.radio(
            "Navigasi Halaman",
            ["Prediksi Penyakit", "Katalog 10 Kelas", "Tentang"],
            key="nav_page",
        )

        with st.container(border=True):
            st.caption("**Tim Penyusun**")
            for member_name, member_nim in TEAM_MEMBERS:
                st.markdown(f"**{member_name}**  \n`{member_nim}`")
            st.caption("Prodi Informatika • FT UMM")

        with st.container(border=True):
            st.caption("**Status Model**")
            if bundle.is_trained:
                st.badge("Terlatih Aktif", icon=":material/check_circle:", color="green")
                model_fname = os.path.basename(bundle.model_path) if bundle.model_path else "-"
                st.caption(f"Berkas: `{model_fname}`  \nInput: `224×224 RGB` • Acc `96,41%`")
            else:
                st.badge("Mode Simulasi", icon=":material/warning:", color="orange")
                st.caption("Belum ada model di `app/models/`")

    _render_research_header(bundle)

    if page == "Prediksi Penyakit":
        _render_prediction_page(bundle)
    elif page == "Katalog 10 Kelas":
        _render_catalog_page()
    else:
        _render_about_page()

    st.caption(
        f"© 2026 • {TEAM_MEMBERS[0][0]} ({TEAM_MEMBERS[0][1]}) & {TEAM_MEMBERS[1][0]} ({TEAM_MEMBERS[1][1]}) • {AFFILIATION}"
    )


if __name__ == "__main__":
    main()
