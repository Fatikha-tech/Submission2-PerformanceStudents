# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan Jaya Jaya Institut

## Business Understanding
Jaya Jaya Institut merupakan institusi pendidikan yang telah berdiri sejak tahun 2000 dan berhasil menghasilkan banyak lulusan dengan reputasi yang baik. Namun, institusi ini masih menghadapi permasalahan tingginya jumlah siswa yang tidak menyelesaikan pendidikan atau dropout.

Tingginya angka dropout dapat berdampak pada pencapaian institusi dalam mempertahankan kualitas pendidikan serta keberhasilan akademik siswa. Salah satu upaya yang dapat dilakukan untuk mengatasi permasalahan tersebut adalah dengan mengidentifikasi siswa yang memiliki potensi dropout sejak dini, sehingga pihak institusi dapat memberikan bimbingan dan pendampingan yang sesuai.

Oleh karena itu, proyek ini bertujuan untuk menganalisis data students performance guna memahami pola dan faktor-faktor yang berkaitan dengan dropout, serta membangun model klasifikasi yang dapat membantu memprediksi siswa yang berpotensi mengalami dropout. Hasil analisis diharapkan dapat menjadi dasar bagi institusi dalam menentukan langkah pencegahan dan memberikan intervensi lebih awal.

### Permasalahan Bisnis
1. Institusi Pendidikan membutuhkan gambaran terukur mengenai proporsi siswa yang dropout.
2. Institusi Pendidikan perlu mengetahui kelompok siswa dengan dropout rate relatif tinggi berdasarkan karakteristik performa dan demografi yang tersedia.
3. Institusi Pendidika membutuhkan pendekatan berbasis data untuk membantu mengidentifikasi siswa yang berpotensi mengalami dropout sehingga institusi dapat memberikan intervensi lebih awal.
   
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
    -   Mengukur precision, recall, F1-score, ROC-AUC, dan PR-AUC.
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

## Exploratory Data Analysis (EDA)
Sebelum membangun model dan dashboard, dilakukan eksplorasi data untuk memahami pola dan hubungan antar fitur terhadap status kelulusan siswa. Analisis lengkap dapat dilihat pada notebook.ipynb, berikut beberapa temuan utamanya:


Correlation heatmap di atas menunjukkan bahwa fitur-fitur performa akademik semester 1 dan 2 (jumlah mata kuliah credited, enrolled, evaluated, approved, dan grade) saling berkorelasi kuat satu sama lain, dan juga berkorelasi cukup kuat terhadap status kelulusan siswa.


Boxplot di atas memperlihatkan pola yang jelas: siswa dengan status Dropout secara konsisten memiliki median jumlah mata kuliah yang disetujui (approved) mendekati 0-2, jauh lebih rendah dibanding siswa Graduate (5-7), baik di semester 1 maupun 2. Usia saat mendaftar juga terlihat lebih tinggi dan lebih tersebar pada kelompok Dropout dibanding Graduate.

## Business Dashboard

Dashboard dibuat menggunakan **Metabase** untuk membantu Jaya Jaya Institut monitoring performa siswa. Dashboard berfokus pada informasi berikut:

1. Distribusi status siswa yang meliputi: Dropout, Enrolled, dan Graduate.
2. Rata-rata jumlah mata kuliah yang disetujui per status (indikator performa akademik).
3. Perbandingan status siswa berdasarkan kepemilikan beasiswa.
4. Perbandingan status siswa berdasarkan status pembayaran SPP.
5. Rata-rata usia saat mendaftar per status.
6. Jumlah siswa per program studi.

Berikut tampilan hasil Screenshot dashboard yang telah dibuat:

INI BERISI DASHBOARD

**Cara menjalankan dashboard secara lokal melalui Metabase dengan Docker**:

1. Jalankan Metabase melalui Docker:
   ```
   docker pull metabase/metabase:v0.46.4
   docker run -p 3000:3000 --name metabase metabase/metabase:v0.46.4
   ```
2. Copy file `metabase.db.mv.db` yang ada di folder submission ini ke dalam container:
   ```
   docker cp metabase.db.mv.db metabase:/metabase.db/metabase.db.mv.db
   docker restart metabase
   ```
3. Akses dashboard melalui browser: `http://localhost:3000`
4. Akses dengan kredensial berikut:
   - Email: root@mail.com
   - Password: root123

## Menjalankan Sistem Machine Learning
Prototype sistem machine learning dibuat menggunakan Streamlit dan telah di-deploy ke Streamlit Community Cloud, sehingga dapat diakses secara online tanpa perlu instalasi apapun.

Akses online: 🔗 https://fatikha-performancestudents.streamlit.app/

Menjalankan secara lokal:
```
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Setelah dijalankan, aplikasi streamlit dapat diakses melalui browser di http://localhost:8501. Isi data siswa pada form yang tersedia (terbagi dalam 4 tab: Demografis, Finansial, Akademik Awal, dan Performa Semester), lalu klik tombol "Prediksi Status Siswa" untuk mendapatkan hasil prediksi beserta probabilitasnya.

## Struktur file proyek

``` text
submission/
├── data/
│   └── student_dashboard_data.csv
├── images/
│   └── immges.
│   ├── images.
│   └── images.png
├── model/
│   └── model_rf.pkl
│   ├── label_encoder.pkl
│   └── scaler.pkl
├── notebook-jayajayainstitut.ipynb
├── prediction.py
├── requirements.txt
└── README.md
```

## Conclusion

Berdasarkan analisis terhadap data performa siswa, proyek ini berhasil mencapai tujuan utama yaitu:

1. Mengidentifikasi gambaran umum data, dimana dari hasil analisis EDA ditemukan:

2. Mengidentifikasi faktor utama penyebab dropout tinggi

3. Membangun model prediktif yang akurat

Pada tahap modeling, Logistic Regression dan Random Forest dibandingkan.


### Rekomendasi Action Items
Berdasarkan hasil analisis di atas, berikut rekomendasi action items untuk Jaya Jaya Institut:

1. 

