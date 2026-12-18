# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan Jaya Jaya Institut

## Ringkasan Proyek

Jaya Jaya Institut merupakan institusi pendidikan yang telah berdiri sejak tahun 2000 dan berhasil menghasilkan banyak lulusan dengan reputasi yang baik. Namun, institusi ini masih menghadapi permasalahan tingginya jumlah siswa yang tidak menyelesaikan pendidikan atau dropout.

Tingginya angka dropout dapat berdampak pada pencapaian institusi dalam mempertahankan kualitas pendidikan serta keberhasilan akademik siswa. Salah satu upaya yang dapat dilakukan untuk mengatasi permasalahan tersebut adalah dengan mengidentifikasi siswa yang memiliki potensi dropout sejak dini, sehingga pihak institusi dapat memberikan bimbingan dan pendampingan yang sesuai.

Oleh karena itu, proyek ini bertujuan untuk menganalisis data students performance guna memahami pola dan faktor-faktor yang berkaitan dengan dropout, serta membangun model klasifikasi yang dapat membantu memprediksi siswa yang berpotensi mengalami dropout. Hasil analisis diharapkan dapat menjadi dasar bagi institusi dalam menentukan langkah pencegahan dan memberikan intervensi lebih awal.

## Business Understanding

### Permasalahan Bisnis
1. Institusi Pendidikan membutuhkan gambaran terukur mengenai proporsi siswa berstatus Dropout, Enrolled, dan Graduate.
2. Institusi Pendidikan perlu memahami kelompok siswa yang menunjukkan tingkat dropout relatif tinggi berdasarkan karakteristik performa dan demografi yang tersedia.
3. Institusi Pendidikan membutuhkan pendekatan berbasis data untuk membantu mengidentifikasi siswa yang berpotensi mengalami dropout sehingga institusi dapat memberikan intervensi lebih awal.

### Tujuan Analisis
- Mengidentifikasi distribusi status akhir siswa.
- Mengeksplorasi karakteristik akademik, finansial, dan demografis yang berkaitan dengan status siswa.
- Membandingkan model klasifikasi dan memilih model berdasarkan hasil evaluasi.
- Menyajikan hasil analisis dalam dashboard serta prototype prediksi.

### Cakupan Proyek

1.  **Data understanding**
    -   Memahami struktur dataset dan memeriksa tipe data, nilai kosong,
        duplikasi, serta kolom konstan.
2.  **Exploratory Data Analysis (EDA)**
    -   Menganalisis data siswa (demografis, sosial-ekonomi, dan akademik) untuk memahami faktor-faktor yang berkaitan dengan dropout.
    -   Membandingkan distribusi fitur numerik dan fitur kategorikal berdasarkan target status.
4.  **Data preparation dan preprocessing**
    -   Melakukan encoding label Target Status
    -   Membagi data menjadi training set dan testing set menggunakan train-test split.
    -   Menangani ketidakseimbangan kelas menggunakan SMOTE.
    -   Menyiapkan dataset dashboard secara terpisah dengan nilai
        numerik dalam skala aslinya.
5.  **Modeling**
    -   Melatih model menggunakan algoritma Logistic Regression dan Random Forest.
6.  **Evaluation**
    -   Mengevaluasi performa model menggunakan data testing yang tidak terlibat dalam proses training.
    -   Mengukur precision, recall, dan F1-score.
    -   Menganalisis confusion matrix.
    -   Mengidentifikasi kontribusi prediktif fitur terhadap model.
7.  **Business dashboard dan artefak**
    -   Menyiapkan dataset untuk visualisasi.
    -   Membuat dashboard menggunakan Metabase.
    -   Menampilkan metrik dan karakteristik attrition yang relevan untuk departemen HR.
    -   Menyimpan model pipeline dan hasil evaluasi.
  
## Persiapan

**Sumber data**: [Students' Performance Dataset](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md)

-   Total dataset: 4,424 baris
-   Jumlah Kolom: 37 kolom
-   Target: `Status` (Dropout, Enrolled, Graduate)

Notebook melakukan pemeriksaan struktur dan tipe data, statistik deskriptif, missing values, duplikasi, serta distribusi target. Pada pemeriksaan yang dilakukan, tidak ditemukan missing value maupun baris duplikat.


## Exploratory Data Analysis (EDA)

Analisis dilakukan pada fitur numerik dan kategorikal, dengan membandingkan karakteristik siswa berdasarkan status.

### Temuan Utama
- Status siswa terdiri atas `Graduate` (49,93%), `Dropout` (32,12%), dan `Enrolled` (17,95%).
- Jumlah mata kuliah yang disetujui (`Curricular_units_*_approved`) dan nilai akademik semester 1 serta 2 merupakan fitur yang paling menonjol dalam analisis hubungan dengan status siswa.
- Siswa berstatus `Dropout` cenderung memiliki jumlah mata kuliah yang disetujui dan nilai akademik lebih rendah dibandingkan kelompok `Graduate`.
- Ketepatan pembayaran biaya pendidikan (`Tuition_fees_up_to_date`) dan status tunggakan (`Debtor`) juga menunjukkan hubungan dengan status akhir siswa.
- Usia saat pendaftaran (`Age_at_enrollment`) perlu dipertimbangkan sebagai karakteristik pendukung dalam monitoring.

Korelasi dan feature importance menunjukkan asosiasi atau kontribusi prediktif, bukan bukti hubungan sebab-akibat.

## Data Preprocessing

Tahapan preprocessing pada notebook:

1. Memisahkan fitur (`X`) dan target (`y`).
2. Melakukan encoding pada label target.
3. Membagi data menjadi training set dan testing set dengan `train_test_split`, `test_size=0.2`, `random_state=42`, dan stratifikasi target.
4. Melakukan standardisasi fitur menggunakan `StandardScaler` yang di-fit pada data training.
5. Menyeimbangkan kelas data training menggunakan SMOTE.

**Catatan metodologis:** Dataset memuat fitur kategorikal yang direpresentasikan dalam kode angka. StandardScaler dan SMOTE biasa dapat memperlakukan kode kategori sebagai nilai kontinu dan menghasilkan sampel sintetis yang tidak selalu bermakna. Untuk pengembangan berikutnya, perlu diuji pendekatan resampling yang sesuai dengan fitur kategorikal, misalnya SMOTENC atau strategi lain. Evaluasi model saat ini perlu dipahami dengan mempertimbangkan keterbatasan tersebut.

## Modeling dan Evaluation

Dua algoritma dibandingkan:
- Logistic Regression sebagai model baseline.
- Random Forest sebagai model ensemble yang dapat menangkap pola non-linear.

Evaluasi menggunakan classification report, precision, recall, F1-score, accuracy, dan confusion matrix pada test set yang tidak digunakan saat training.

### Hasil Random Forest

| Metrik | Hasil |
|---|---:|
| Accuracy | 0,77 |
| F1-score Dropout | 0,77 |
| F1-score Enrolled | 0,52 |
| F1-score Graduate | 0,86 |
| Macro F1-score | 0,72 |
| Weighted F1-score | 0,77 |

Random Forest dipilih sebagai model final berdasarkan hasil pada pembagian train-test ini. Kelas Enrolled masih relatif sulit diprediksi, sehingga hasil prediksi perlu ditinjau bersama konteks akademik siswa.

Model menggunakan fitur hingga semester 2. Oleh karena itu, model ini lebih sesuai untuk monitoring setelah data semester 2 tersedia. Jika institusi ingin melakukan prediksi pada awal pendaftaran atau akhir semester 1, model perlu dilatih ulang menggunakan fitur yang memang tersedia pada waktu tersebut.

## Business Dashboard

Dashboard dibuat menggunakan **Metabase** untuk membantu monitoring performa siswa. Dashboard menampilkan:

1. Distribusi status siswa: Dropout, Enrolled, dan Graduate.
2. Rata-rata jumlah mata kuliah yang disetujui berdasarkan status.
3. Status siswa berdasarkan kepemilikan beasiswa.
4. Status siswa berdasarkan ketepatan pembayaran biaya pendidikan.
5. Rata-rata usia saat pendaftaran berdasarkan status.
6. Jumlah siswa berdasarkan program studi.

Berikut tampilan hasil Screenshot dashboard yang telah dibuat:

```markdown
![Dashboard Jaya Jaya Institut](dashboard/fatikha-hudi_aryani_dicoding-dashboard1.png)
![Dashboard Jaya Jaya Institut](dashboard/fatikha-hudi_aryani_dicoding-dashboard2.png)
![Dashboard Jaya Jaya Institut](dashboard/fatikha-hudi_aryani_dicoding-dashboard3.png)
```

### Menjalankan Dashboard secara Lokal

1. Jalankan Metabase dengan Docker:
   ```bash
   docker pull metabase/metabase:v0.46.4
   docker run -d -p 3000:3000 --name metabase metabase/metabase:v0.46.4
   ```
2. Jika file database Metabase yang sudah diekspor tersedia di folder submission, salin ke container:
   ```bash
   docker cp metabase.db.mv.db metabase:/metabase.db/metabase.db.mv.db
   docker restart metabase
   ```
3. Buka `http://localhost:3000`.
4. Kredensial instance yang disertakan untuk reviewer:
   - Email: `root@mail.com`
   - Password: `root123`


## Prototype Machine Learning

Prototype sistem machine learning dibuat menggunakan Streamlit dan telah di-deploy ke Streamlit Community Cloud, sehingga dapat diakses secara online tanpa perlu instalasi apapun.

**Akses online:** https://fatikha-performancestudents.streamlit.app/

### Menjalankan secara Lokal

```bash
python -m venv venv
# Windows
venv\\Scripts\\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Setelah dijalankan, aplikasi streamlit dapat diakses melalui browser di `http://localhost:8501`. Isi data siswa pada form yang tersedia (terbagi dalam 4 tab: Demografis, Finansial, Akademik Awal, dan Performa Semester), lalu klik tombol "Prediksi Status Siswa" untuk mendapatkan hasil prediksi beserta probabilitasnya.

## Struktur file proyek

```text
submission/
├── data/
│   ├── data.csv
│   └── data-students.csv
├── dashboard/
│   └── fatikha-hudi_aryani_dicoding-dashboard1.png
│   ├── fatikha-hudi_aryani_dicoding-dashboard2.png
│   └── fatikha-hudi_aryani_dicoding-dashboard3.png
├── model/
│   ├── model_rf.pkl
│   ├── label_encoder.pkl
│   └── scaler.pkl
├── notebook_jayajayainstitut.ipynb
├── app.py
├── requirements.txt
└── README.md
```

## Conclusion

Berdasarkan analisis terhadap data performa siswa, proyek ini berhasil mencapai tujuan utama yaitu:

### 1. Gambaran terukur proporsi status siswa

| Status | Jumlah | Persentase |
|---|---:|---:|
| Graduate | 2.209 | 49,93% |
| Dropout | 1.421 | 32,12% |
| Enrolled | 794 | 17,95% |
| **Total** | **4.424** | **100%** |

Status Graduate merupakan kelompok terbesar. Namun, **32,12% siswa berstatus Dropout**, sehingga dropout merupakan masalah penting yang perlu ditangani. Status Enrolled menunjukkan siswa yang masih menjalani pendidikan dan perlu dipantau perkembangannya.

### 2. Kelompok dan karakteristik yang menunjukkan dropout relatif tinggi

Hasil EDA menunjukkan bahwa siswa Dropout cenderung memiliki jumlah mata kuliah yang disetujui (*approved*) dan nilai akademik semester 1 maupun 2 lebih rendah dibandingkan siswa Graduate. Aktivitas akademik seperti jumlah mata kuliah yang dievaluasi juga menjadi pembeda. Selain itu, status pembayaran biaya pendidikan yang belum tepat waktu dan usia saat pendaftaran yang cenderung lebih tinggi pada kelompok Dropout merupakan karakteristik yang patut diperhatikan.

Pada model Random Forest, fitur dengan importance tertinggi mencakup jumlah mata kuliah approved semester 2, nilai semester 2, jumlah mata kuliah approved semester 1, nilai semester 1, jumlah evaluasi akademik, ketepatan pembayaran biaya pendidikan, serta usia saat pendaftaran. Hasil tersebut menggambarkan kontribusi prediktif fitur terhadap model, bukan bukti bahwa fitur-fitur tersebut secara langsung menyebabkan dropout. Temuan EDA juga menunjukkan pola asosiasi, bukan hubungan sebab-akibat.

### 3. Pendekatan berbasis data untuk mengidentifikasi siswa yang berpotensi dropout

Logistic Regression dan Random Forest dibandingkan menggunakan data testing. Random Forest menghasilkan accuracy **0,77** dan macro F1-score **0,72**, sedangkan Logistic Regression menghasilkan accuracy **0,74** dan macro F1-score **0,70**. Pada kelas Dropout, Random Forest memperoleh precision **0,83**, recall **0,73**, dan F1-score **0,77**. Hasil ini menunjukkan model dapat membantu mengenali sebagian besar siswa Dropout pada data testing, meskipun masih ada siswa berisiko yang belum terdeteksi dan prediksi tetap memiliki kemungkinan salah.

Model dan prototype Streamlit dapat menjadi alat bantu untuk menyaring siswa yang perlu ditinjau lebih lanjut. Hasil prediksi sebaiknya digunakan bersama evaluasi pihak akademik, bukan sebagai keputusan otomatis. Siswa yang terindikasi berisiko dapat ditindaklanjuti melalui konsultasi, pendampingan belajar, pemantauan progres akademik, atau bantuan terkait kendala pembayaran sesuai kebutuhan. Karena model menggunakan fitur semester 2, penggunaannya lebih sesuai untuk identifikasi berdasarkan data akademik yang telah tersedia dan belum dapat diklaim sebagai peringatan sejak awal semester 1.

Secara keseluruhan, proyek menyediakan gambaran proporsi status siswa, mengidentifikasi karakteristik yang relevan untuk pemantauan, serta menghasilkan model klasifikasi yang dapat mendukung proses penentuan prioritas intervensi. Efektivitas intervensi perlu dipantau institusi dan model perlu dievaluasi secara berkala.

## Rekomendasi Action Items

1. **Bangun monitoring akademik berkala.** Pantau jumlah mata kuliah yang disetujui dan nilai siswa, terutama pada akhir semester 1. Siswa dengan indikator akademik rendah dapat ditawarkan konsultasi atau bimbingan belajar.
2. **Lakukan tindak lanjut pada kendala pembayaran.** Hubungi siswa yang memiliki tunggakan secara suportif dan evaluasi opsi cicilan, bantuan finansial, atau beasiswa sesuai kebijakan institusi.
3. **Evaluasi akses dan efektivitas beasiswa.** Analisis kelompok siswa yang membutuhkan dukungan finansial dan akademik, lalu tinjau apakah program beasiswa menjangkau kelompok tersebut secara tepat.
4. **Sediakan pendampingan yang sesuai kebutuhan siswa.** Pertimbangkan dukungan tambahan bagi siswa dengan usia pendaftaran lebih tinggi atau kebutuhan khusus, berdasarkan asesmen individual dan bukan semata-mata prediksi model.
5. **Gunakan dashboard sebagai alat monitoring.** Tinjau indikator dan perubahan tren setiap semester oleh tim akademik agar tindak lanjut dilakukan secara proaktif.
6. **Gunakan prediksi sebagai sinyal, bukan keputusan final.** Setiap siswa yang terindikasi berisiko perlu ditinjau oleh dosen wali atau konselor, dengan mempertimbangkan konteks dan komunikasi langsung.
7. **Pantau dan evaluasi model secara berkala.** Catat hasil tindak lanjut, periksa kesalahan prediksi, dan evaluasi performa model dari waktu ke waktu sebelum digunakan dalam proses operasional.

