"""Metadata and Indonesian descriptions for the 10 PlantVillage tomato leaf classes."""

from typing import Dict, List

# Exact alphabetical order used by keras.utils.image_dataset_from_directory during training
CLASS_NAMES: List[str] = [
    "Bacterial_spot",
    "Early_blight",
    "Healthy",
    "Late_blight",
    "Leaf_Mold",
    "Septoria_leaf_spot",
    "Spider_mites Two-spotted_spider_mite",
    "Target_Spot",
    "Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_mosaic_virus",
]

DISEASE_INFO: Dict[str, Dict[str, str]] = {
    "Bacterial_spot": {
        "nama_id": "Bercak Bakteri (Bacterial Spot)",
        "patogen": "Bakteri Xanthomonas spp.",
        "ringkasan": (
            "Infeksi bakteri yang menimbulkan bercak kecil gelap (cokelat hingga hitam) "
            "berdiameter beberapa milimeter, sering tampak basah di awal lalu mengering dan "
            "terkadang dikelilingi tepi kekuningan."
        ),
        "gejala": (
            "Bintik-bintik kecil berwarna cokelat kehitaman pada permukaan daun yang dapat "
            "menyatu saat serangan berat sehingga daun menguning dan rontok."
        ),
        "penanganan": (
            "Buang dan musnahkan daun terinfeksi, hindari penyiraman dari atas tajuk (overhead), "
            "gunakan benih sehat/bebas patogen, rotasi tanaman, serta aplikasikan bakterisida "
            "berbasis tembaga sesuai anjuran agronomis bila diperlukan."
        ),
    },
    "Early_blight": {
        "nama_id": "Bercak Kering (Early Blight)",
        "patogen": "Jamur Alternaria solani / Alternaria tomatophila",
        "ringkasan": (
            "Penyakit jamur yang umumnya menyerang daun bagian bawah terlebih dahulu dan "
            "membentuk bercak cokelat tua dengan pola cincin konsentris menyerupai papan target."
        ),
        "gejala": (
            "Bercak cokelat kehitaman berbentuk bulat/sudut dengan lingkaran konsentris dan "
            "halo kuning di sekeliling bercak; daun tua menguning lalu mengering."
        ),
        "penanganan": (
            "Pangkas daun bagian bawah yang terinfeksi, beri mulsa untuk mencegah percikan "
            "spora dari tanah, jaga jarak tanam agar sirkulasi udara baik, lakukan rotasi tanaman, "
            "dan gunakan fungisida sesuai dosis anjuran jika gejala meluas."
        ),
    },
    "Healthy": {
        "nama_id": "Daun Sehat (Healthy)",
        "patogen": "Tidak ada patogen terdeteksi",
        "ringkasan": (
            "Daun tomat tampak sehat dengan warna hijau merata, permukaan utuh, dan tidak "
            "menunjukkan lesi nekrosis, bercak jamur, klorosis berat, maupun keriting daun."
        ),
        "gejala": (
            "Warna hijau segar normal, tidak ditemukan bercak bakteri/jamur maupun perubahan "
            "bentuk daun yang tidak wajar."
        ),
        "penanganan": (
            "Pertahankan pemupukan berimbang, penyiraman teratur di pangkal tanaman, sanitasi "
            "gulma di sekitar lahan, serta pemantauan rutin agar infeksi dini segera terdeteksi."
        ),
    },
    "Late_blight": {
        "nama_id": "Busuk Daun (Late Blight)",
        "patogen": "Oomycete Phytophthora infestans",
        "ringkasan": (
            "Penyakit agresif yang berkembang cepat pada kondisi sejuk dan lembap. Pada dataset "
            "penelitian ini, gejala bercaknya paling sering tertukar secara visual dengan Leaf mold."
        ),
        "gejala": (
            "Bercak lebar tidak beraturan berwarna hijau pucat hingga cokelat kehitaman yang "
            "tampak basah (water-soaked), sering disertai lapisan kapang keputihan di sisi bawah daun "
            "saat kelembapan tinggi."
        ),
        "penanganan": (
            "Segera pangkas dan musnahkan bagian tanaman yang terinfeksi berat agar tidak menular cepat, "
            "kurangi kelembapan berlebih (perbaiki drainase dan sirkulasi udara), hindari menyiram malam hari, "
            "dan konsultasikan penggunaan fungisida anti-oomycete dengan petugas pertanian."
        ),
    },
    "Leaf_Mold": {
        "nama_id": "Jamur Daun (Leaf Mold)",
        "patogen": "Jamur Passalora fulva (sebelumnya Fulvia fulva / Cladosporium fulvum)",
        "ringkasan": (
            "Penyakit jamur yang sering muncul di rumah kaca atau lingkungan berkelembapan tinggi "
            "dengan gejala bercak kuning pucat di permukaan atas dan lapisan beludru zaitun/ungu di bawah daun."
        ),
        "gejala": (
            "Bercak kuning tidak beraturan pada sisi atas daun disertai pertumbuhan jamur seperti "
            "beludru berwarna hijau zaitun hingga kecokelatan pada permukaan bawah daun."
        ),
        "penanganan": (
            "Tingkatkan ventilasi udara dan turunkan kelembapan relatif (< 85%), pangkas daun tua "
            "yang rimbun, siram pada pagi hari di area perakaran, musnahkan sisa tanaman sakit, "
            "serta gunakan varietas tahan bila tersedia."
        ),
    },
    "Septoria_leaf_spot": {
        "nama_id": "Bercak Daun Septoria (Septoria Leaf Spot)",
        "patogen": "Jamur Septoria lycopersici",
        "ringkasan": (
            "Infeksi jamur yang menghasilkan banyak bercak kecil bundar dengan pusat berwarna "
            "abu-abu pucat/keputihan dan tepian cokelat tua."
        ),
        "gejala": (
            "Banyak bercak bulat kecil (2–3 mm) di daun bawah, bagian tengah bercak tampak kelabu "
            "terang dengan bintik hitam halus (piknidia) dan pinggiran gelap."
        ),
        "penanganan": (
            "Buang daun terinfeksi di bagian bawah, pasang mulsa organik atau plastik untuk "
            "menahan percikan tanah, bersihkan gulma keluarga Solanaceae, jaga kebersihan alat "
            "pangkas, dan lakukan rotasi tanaman minimal 2–3 tahun."
        ),
    },
    "Spider_mites Two-spotted_spider_mite": {
        "nama_id": "Hama Tungau Laba-Laba (Two-Spotted Spider Mite)",
        "patogen": "Hama Tetranychus urticae (tungau/arthropoda, bukan jamur/bakteri)",
        "ringkasan": (
            "Kerusakan akibat hisapan tungau berukuran sangat kecil di sisi bawah daun, umumnya "
            "meningkat pada cuaca panas dan kering."
        ),
        "gejala": (
            "Bintik-bintik kuning halus (stippling) pada permukaan daun, daun tampak kusam atau "
            "perunggu, dan pada serangan berat terlihat jaring halus di sisi bawah daun."
        ),
        "penanganan": (
            "Periksa sisi bawah daun secara rutin, semprot air bertekanan sedang pada bawah daun "
            "untuk menekan populasi, jaga kelembapan cukup, manfaatkan musuh alami (tungau predator), "
            "atau gunakan akarisida/sabun insektisida nabati sesuai aturan pakai."
        ),
    },
    "Target_Spot": {
        "nama_id": "Bercak Target (Target Spot)",
        "patogen": "Jamur Corynespora cassiicola",
        "ringkasan": (
            "Penyakit jamur yang menimbulkan bercak cokelat dengan cincin konsentris halus sehingga "
            "sekilas mirip Early blight maupun bercak Septoria."
        ),
        "gejala": (
            "Bercak cokelat kemerahan hingga cokelat tua berbentuk bulat sampai agak bersudut, "
            "kadang berlubang di tengah (shot-hole) dan menyebabkan daun menguning serta gugur."
        ),
        "penanganan": (
            "Pangkas daun terinfeksi untuk memperbaiki aliran udara, kurangi kelembapan daun, "
            "bersihkan residu tanaman setelah panen, lakukan rotasi tanaman, dan aplikasikan "
            "fungisida yang sesuai apabila gejala menyebar ke daun atas."
        ),
    },
    "Tomato_Yellow_Leaf_Curl_Virus": {
        "nama_id": "Virus Keriting Daun Kuning (Tomato Yellow Leaf Curl Virus)",
        "patogen": "Begomovirus (ditularkan vektor kutu kebul Bemisia tabaci)",
        "ringkasan": (
            "Infeksi virus sistemik yang menyebabkan pertumbuhan tanaman terhambat (kerdil) dan "
            "penurunan drastis pembentukan bunga serta buah."
        ),
        "gejala": (
            "Daun muda mengecil, menguning terutama di tepi dan antar tulang daun, serta melengkung "
            "atau menggulung ke atas berbentuk seperti mangkuk."
        ),
        "penanganan": (
            "Cabut dan musnahkan tanaman terinfeksi dini agar tidak menjadi sumber penularan, "
            "kendalikan vektor kutu kebul (perangkap kuning, mulsa reflektif, jaring serangga/screenhouse), "
            "bersihkan gulma inang, dan tanam varietas tahan TYLCV."
        ),
    },
    "Tomato_mosaic_virus": {
        "nama_id": "Virus Mosaik Tomat (Tomato Mosaic Virus)",
        "patogen": "Tobamovirus (ToMV)",
        "ringkasan": (
            "Penyakit virus yang sangat mudah menular secara mekanis melalui sentuhan tangan, "
            "alat pertanian, maupun sisa tanaman terinfeksi."
        ),
        "gejala": (
            "Pola belang hijau muda dan hijau tua (mosaik) pada helaian daun, kadang disertai "
            "bentuk daun menyempit/berkerut atau pertumbuhan tidak merata."
        ),
        "penanganan": (
            "Pisahkan atau musnahkan tanaman yang terinfeksi, cuci tangan dan sterilkan alat "
            "pangkas sebelum menyentuh tanaman sehat, hindari merokok/kontak tembakau saat bekerja "
            "di kebun tomat, dan gunakan benih bersertifikat bebas virus."
        ),
    },
}
