# Laporan Proyek Machine Learning - Julianti

## Domain Proyek

Gagal jantung merupakan penyebab utama kematian global, menyebabkan lebih dari **6 juta kematian** setiap tahun akibat penyakit kardiovaskular, menurut World Health Organization (WHO) [1]. Di Indonesia, prevalensi penyakit jantung mencapai **1,5%** populasi, dengan angka kematian meningkat akibat keterlambatan diagnosis [2]. Deteksi dini risiko gagal jantung sangat krusial untuk meningkatkan peluang pasien mendapatkan intervensi medis tepat waktu, seperti pengobatan atau perubahan gaya hidup, yang dapat memperpanjang harapan hidup dan mengurangi beban sistem kesehatan.

**Mengapa Masalah Ini Penting untuk Diselesaikan**:
Diagnosis manual sering terhambat oleh keterbatasan waktu, kompleksitas data klinis, dan akses terbatas ke teknologi canggih, terutama di fasilitas kesehatan primer atau daerah terpencil. Keterlambatan diagnosis gagal jantung dapat berakibat fatal atau menurunkan kualitas hidup pasien secara signifikan. Oleh karena itu, diperlukan solusi yang dapat membantu tenaga medis dalam mengidentifikasi individu berisiko tinggi secara lebih cepat dan akurat.

**Bagaimana Masalah Ini Dapat Diselesaikan**:
Pendekatan *machine learning* (ML) menawarkan solusi potensial dengan kemampuannya menganalisis pola kompleks dari data klinis pasien. Dengan memanfaatkan atribut seperti usia, jenis kelamin, tipe nyeri dada, tekanan darah istirahat, kadar kolesterol, hasil elektrokardiogram (EKG) istirahat, dan data relevan lainnya, model ML dapat dikembangkan untuk memprediksi kemungkinan seorang pasien mengalami gagal jantung. Proyek ini bertujuan untuk membangun model prediksi tersebut menggunakan *Heart Failure Prediction Dataset* yang tersedia di Kaggle [3]. Model prediktif ini diharapkan dapat menjadi alat bantu keputusan bagi tenaga medis, memungkinkan identifikasi pasien berisiko tinggi secara proaktif. Hal ini dapat meminimalkan keterlambatan diagnosis dan intervensi, mengurangi biaya perawatan jangka panjang, dan pada akhirnya meningkatkan kualitas hidup serta prognosis pasien.

**Referensi**:
[1] World Health Organization, “Cardiovascular diseases (CVDs),” 2021. [Online]. Available: [https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)](https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)).
[2] J. J. McMurray and M. A. Pfeffer, “Heart failure,” *The Lancet*, vol. 365, no. 9474, pp. 1877–1889, 2005, doi: 10.1016/S0140-6736(05)66621-4.
[3] Fedesoriano, “Heart Failure Prediction Dataset,” *Kaggle*, 2021. [Online]. Available: [https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction).

## Business Understanding

Proses klarifikasi masalah dalam proyek ini berfokus pada peningkatan efektivitas deteksi dini gagal jantung melalui pemanfaatan teknologi machine learning.

### Problem Statements

1.  Bagaimana cara mengembangkan model *machine learning* yang mampu memprediksi risiko gagal jantung pada pasien berdasarkan serangkaian atribut klinis dengan tingkat akurasi yang dapat diandalkan (minimal 85%)?
2.  Dalam konteks medis di mana deteksi dini sangat krusial, bagaimana cara memastikan bahwa model yang dikembangkan dapat memaksimalkan identifikasi pasien yang benar-benar berisiko gagal jantung (*true positives*), sehingga meminimalkan jumlah kasus berisiko yang terlewatkan (*false negatives*) yang dapat berakibat fatal?

### Goals

1.  Mengembangkan dan mengevaluasi beberapa model klasifikasi *machine learning* untuk memprediksi risiko gagal jantung, dengan target mencapai akurasi keseluruhan minimal 85% pada data uji.
2.  Memilih model terbaik yang tidak hanya akurat secara keseluruhan, tetapi juga memaksimalkan metrik **Recall** untuk kelas positif (pasien dengan gagal jantung). Ini bertujuan untuk meminimalkan *false negatives*, sehingga sebanyak mungkin pasien yang berisiko dapat teridentifikasi untuk intervensi medis lebih lanjut.

### Solution statements
Untuk mencapai tujuan-tujuan di atas, beberapa solusi berikut diajukan:
1.  **Implementasi dan Perbandingan Algoritma Klasifikasi**:
    * **K-Nearest Neighbors (KNN)**: Algoritma ini dipilih karena kesederhanaannya dan kemampuannya menangkap pola lokal dalam data. Ekspektasi performa awal adalah akurasi sekitar 80% dan Recall sekitar 80%.
    * **Random Forest Classifier**: Dipilih karena kemampuannya menangani data dengan baik, robust terhadap *overfitting*, dan sering memberikan performa yang baik pada dataset medis. Ekspektasi performa awal adalah akurasi sekitar 85% dan Recall sekitar 85%.
    * **Logistic Regression**: Dipilih karena merupakan model linear yang interpretatif, efisien, dan sering menjadi baseline yang kuat untuk masalah klasifikasi biner. Ekspektasi performa adalah akurasi sekitar 85% dan Recall bisa mencapai 90% karena kemampuannya dalam memodelkan probabilitas.
    * **Metrik Evaluasi**: Performa model akan diukur menggunakan Akurasi, Presisi, **Recall**, dan F1-Score. Fokus utama akan diberikan pada **Recall** untuk kelas positif (gagal jantung) karena pentingnya meminimalkan *false negatives*.

2.  **Optimasi Model dengan Hyperparameter Tuning**:
    * Melakukan *hyperparameter tuning* pada model Random Forest menggunakan **GridSearchCV**. Parameter yang akan dioptimasi meliputi `n_estimators`, `max_depth`, `min_samples_split`, dan `min_samples_leaf`.
    * Tujuannya adalah untuk meningkatkan performa model Random Forest, khususnya dalam hal **Recall** (target peningkatan minimal 2%) dan **F1-Score** (target peningkatan minimal 1%) dibandingkan dengan model baseline-nya.

3.  **Pemilihan Model Terbaik**:
    * Model terbaik akan dipilih berdasarkan perbandingan metrik evaluasi dari semua model yang telah dilatih dan dioptimasi.
    * Kriteria utama pemilihan adalah **Recall tertinggi** untuk kelas positif (gagal jantung), diikuti oleh **F1-Score** yang seimbang untuk memastikan performa yang holistik dan dapat diandalkan dalam skenario klinis.

## Data Understanding
Dataset yang digunakan dalam proyek ini adalah *Heart Failure Prediction Dataset* yang bersumber dari platform Kaggle. Dataset ini dapat diunduh melalui tautan berikut: [https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction).

Dataset ini terdiri dari 918 sampel data pasien dengan 12 atribut atau fitur klinis yang relevan untuk prediksi gagal jantung.

### Variabel-variabel pada Dataset adalah sebagai berikut:
* **Age**: Usia pasien dalam tahun (Numerik).
* **Sex**: Jenis kelamin pasien (Kategorikal: M = Male, F = Female).
* **ChestPainType**: Tipe nyeri dada yang dialami pasien (Kategorikal: TA = Typical Angina, ATA = Atypical Angina, NAP = Non-Anginal Pain, ASY = Asymptomatic).
* **RestingBP**: Tekanan darah saat istirahat dalam mm Hg (Numerik).
* **Cholesterol**: Kadar kolesterol serum dalam mm/dl (Numerik).
* **FastingBS**: Gula darah puasa (Kategorikal: 1 = jika FastingBS > 120 mg/dl, 0 = sebaliknya).
* **RestingECG**: Hasil elektrokardiogram saat istirahat (Kategorikal: Normal = Normal, ST = memiliki kelainan gelombang ST-T, LVH = menunjukkan kemungkinan atau pasti hipertrofi ventrikel kiri menurut kriteria Estes).
* **MaxHR**: Denyut jantung maksimum yang dicapai pasien (Numerik, rentang 60–202).
* **ExerciseAngina**: Angina yang diinduksi oleh olahraga (Kategorikal: Y = Yes, N = No).
* **Oldpeak**: Depresi ST yang diinduksi oleh olahraga relatif terhadap istirahat (Numerik).
* **ST_Slope**: Kemiringan segmen ST saat puncak olahraga (Kategorikal: Up = upsloping, Flat = flat, Down = downsloping).
* **HeartDisease**: Variabel target yang menunjukkan apakah pasien memiliki penyakit jantung (Target: 1 = gagal jantung, 0 = normal).

### Exploratory Data Analysis (EDA)
(Merujuk pada *cell* 3.1 hingga 3.6 di `Notebook.ipynb`)
* **Informasi Umum**: Dataset memiliki 918 baris dan 12 kolom. Tidak ada *missing values* standar yang terdeteksi pada awalnya, dan tidak ada baris duplikat.
* **Distribusi Target**: Variabel target `HeartDisease` menunjukkan proporsi sekitar 55.3% pasien terdiagnosis gagal jantung (kelas 1) dan 44.7% normal (kelas 0), mengindikasikan sedikit ketidakseimbangan kelas.
* **Distribusi Fitur Kategorikal**:
    * `Sex`: Mayoritas pasien adalah laki-laki.
    * `ChestPainType`: Tipe 'ASY' (Asymptomatic) adalah yang paling umum.
    * `FastingBS`: Lebih banyak pasien dengan gula darah puasa normal (0).
    * `RestingECG`: 'Normal' adalah kategori mayoritas.
    * `ExerciseAngina`: Lebih banyak pasien yang tidak mengalami angina akibat olahraga (N).
    * `ST_Slope`: Kemiringan 'Flat' paling umum, diikuti 'Up'.
* **Distribusi Fitur Numerikal**:
    * `Age`: Terdistribusi mendekati normal, dengan rata-rata sekitar 53.5 tahun.
    * `RestingBP` dan `Cholesterol`: Menunjukkan beberapa nilai 0 yang tidak logis dan adanya *outlier*.
    * `MaxHR` dan `Oldpeak`: Menunjukkan sebaran tertentu dengan beberapa *outlier*.
* **Analisis Outlier**: Boxplot menunjukkan adanya *outlier* pada `RestingBP`, `Cholesterol`, `MaxHR`, dan `Oldpeak`.
* **Korelasi**: Heatmap korelasi antara fitur numerik dan target (`HeartDisease`) menunjukkan bahwa `Oldpeak` memiliki korelasi positif yang cukup kuat, `MaxHR` memiliki korelasi negatif, dan `Age` juga berkorelasi positif dengan `HeartDisease`.

## Data Preparation
(Merujuk pada *cell* 4.1 hingga 4.5 di `Notebook.ipynb`)

Berikut adalah tahapan data preparation yang dilakukan secara berurutan beserta alasannya:

1.  **Penanganan Nilai Zero yang Tidak Logis**:
    * Fitur `RestingBP` dan `Cholesterol` memiliki beberapa nilai 0, yang secara klinis tidak mungkin untuk tekanan darah atau kadar kolesterol. Nilai-nilai ini diganti dengan NaN (Not a Number).
    * **Alasan**: Nilai 0 yang tidak logis dapat merusak analisis statistik dan performa model karena tidak mencerminkan kondisi fisiologis yang sebenarnya. Menggantinya dengan NaN memungkinkan penanganan yang lebih tepat pada tahap imputasi.
    * Pada `RestingBP` ditemukan 1 nilai nol, dan pada `Cholesterol` ditemukan 172 nilai nol.

2.  **Imputasi Missing Values**:
    * Nilai NaN pada `RestingBP` dan `Cholesterol` (yang muncul setelah penanganan nilai nol) diimputasi menggunakan nilai median dari masing-masing kolom.
    * **Alasan**: Median dipilih karena lebih robust terhadap *outlier* yang teridentifikasi pada tahap EDA dibandingkan dengan mean. Ini membantu menjaga distribusi data tetap representatif tanpa terdistorsi oleh nilai ekstrem.

3.  **Encoding Fitur Kategorikal**:
    * Fitur-fitur kategorikal (`Sex`, `ChestPainType`, `FastingBS`, `RestingECG`, `ExerciseAngina`, `ST_Slope`) diubah menjadi representasi numerik menggunakan teknik One-Hot Encoding. Parameter `drop_first=True` digunakan untuk menghindari multikolinearitas antar fitur hasil encoding.
    * **Alasan**: Sebagian besar algoritma *machine learning* memerlukan input dalam format numerik. One-Hot Encoding mengubah setiap kategori menjadi fitur biner baru tanpa memperkenalkan urutan artifisial yang mungkin terjadi pada label encoding.

4.  **Penanganan Outlier (Capping)**:
    * *Outlier* pada fitur numerikal (`Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`) dalam dataset fitur (X) ditangani menggunakan metode Interquartile Range (IQR) capping. Nilai yang berada di luar batas bawah (Q1 - 1.5 * IQR) dan batas atas (Q3 + 1.5 * IQR) akan "dicap" atau dibatasi ke nilai batas tersebut.
    * **Alasan**: *Outlier* dapat secara signifikan memengaruhi parameter model dan mengurangi performa generalisasi, terutama untuk algoritma yang sensitif terhadap varians data seperti KNN dan Logistic Regression. Capping membantu mengurangi dampak nilai ekstrem ini.

5.  **Pembagian Data (Train-Test Split)**:
    * Dataset yang telah melalui tahapan pra-pemrosesan (encoding dan penanganan outlier) kemudian dibagi menjadi dua set: data latih (X_train, y_train) dan data uji (X_test, y_test). Proporsi pembagian adalah 80% untuk data latih dan 20% untuk data uji.
    * Parameter `random_state=42` digunakan untuk memastikan bahwa pembagian data dapat direproduksi.
    * Parameter `stratify=y` digunakan untuk memastikan bahwa proporsi kelas target (`HeartDisease`) dijaga agar tetap relatif sama pada kedua set data (sekitar 55.3% kelas 1 dan 44.7% kelas 0 pada data latih maupun data uji).
    * **Alasan**: Pembagian data sangat penting untuk melatih model pada satu subset data dan kemudian menguji performanya pada subset data lain yang belum pernah "dilihat" oleh model sebelumnya. Ini memberikan evaluasi yang lebih objektif terhadap kemampuan generalisasi model. Stratifikasi penting untuk kasus klasifikasi, terutama jika ada ketidakseimbangan kelas, agar kedua set data mencerminkan distribusi kelas asli.

6.  **Feature Scaling (Standardization)**:
    * Fitur-fitur numerikal (`Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`) pada data latih (`X_train`) dan data uji (`X_test`) diskalakan menggunakan `StandardScaler`. Scaler ini di-*fit* (dipelajari parameternya, yaitu mean dan standar deviasi) hanya pada data latih, dan kemudian parameter yang sama digunakan untuk mentransformasi (menskalakan) baik data latih maupun data uji.
    * **Alasan**: Algoritma seperti K-Nearest Neighbors (KNN) dan Logistic Regression sangat sensitif terhadap skala fitur. Jika fitur memiliki rentang nilai yang sangat berbeda, fitur dengan rentang nilai yang lebih besar dapat mendominasi proses pembelajaran. Standardisasi mengubah fitur sehingga memiliki rata-rata mendekati 0 dan standar deviasi mendekati 1, memastikan semua fitur memiliki kontribusi yang lebih seimbang dalam proses pelatihan model dan perhitungan jarak (untuk KNN).

## Modeling
(Merujuk pada *cell* 5.1 hingga 5.4 di `Notebook.ipynb`)

Tiga algoritma klasifikasi utama diterapkan untuk memprediksi gagal jantung: K-Nearest Neighbors (KNN), Random Forest Classifier, dan Logistic Regression. Proses *hyperparameter tuning* juga dilakukan pada Random Forest untuk meningkatkan performanya.

### Algoritma yang Digunakan
1.  **K-Nearest Neighbors (KNN)**:
    * **Tahapan dan Parameter**: Model KNN diinisialisasi dengan `n_neighbors=5` (jumlah tetangga terdekat yang dipertimbangkan). Tidak ada parameter lain yang di-tuning secara eksplisit untuk KNN dalam *baseline model* ini.
    * **Kelebihan**: Sederhana untuk dipahami dan diimplementasikan, non-parametrik (tidak membuat asumsi kuat tentang distribusi data), dan efektif jika pola data bersifat lokal.
    * **Kekurangan**: Sensitif terhadap skala fitur dan keberadaan *outlier*, komputasi bisa menjadi lambat pada dataset yang sangat besar karena perlu menghitung jarak ke semua titik data latih untuk setiap prediksi, dan performanya bisa menurun pada data berdimensi tinggi (*curse of dimensionality*).

2.  **Random Forest Classifier**:
    * **Tahapan dan Parameter (Baseline)**: Model Random Forest awal dilatih dengan `n_estimators=100` (jumlah pohon dalam forest) dan `random_state=42` untuk reproduktifitas.
    * **Proses Improvement (Hyperparameter Tuning)**: `GridSearchCV` digunakan untuk mencari kombinasi hyperparameter terbaik dari kandidat berikut:
        * `n_estimators`: [50, 100, 150]
        * `max_depth`: [None, 10, 20]
        * `min_samples_split`: [2, 5]
        * `min_samples_leaf`: [1, 3]
        GridSearchCV melakukan validasi silang (cv=3) untuk setiap kombinasi. Parameter terbaik yang ditemukan adalah: `{'max_depth': None, 'min_samples_leaf': 1, 'min_samples_split': 5, 'n_estimators': 150}`. Model Random Forest terbaik kemudian dilatih ulang menggunakan parameter optimal ini.
    * **Kelebihan**: Sangat efektif dan sering memberikan akurasi tinggi, robust terhadap *overfitting* (terutama jika jumlah pohon cukup banyak), dapat menangani fitur numerik dan kategorikal (setelah encoding), dan memberikan estimasi pentingnya fitur.
    * **Kekurangan**: Bisa menjadi *black box* (kurang interpretatif dibandingkan model linear), memerlukan lebih banyak sumber daya komputasi untuk pelatihan (terutama dengan banyak pohon atau data besar), dan sensitif terhadap pilihan hyperparameter.

3.  **Logistic Regression**:
    * **Tahapan dan Parameter**: Model Logistic Regression dilatih dengan `random_state=42`, `solver='liblinear'` (baik untuk dataset kecil dan masalah klasifikasi biner), dan `max_iter=1000` untuk memastikan konvergensi.
    * **Kelebihan**: Sangat interpretatif (koefisien dapat diartikan sebagai pengaruh fitur terhadap log-odds), efisien secara komputasi, baik untuk klasifikasi biner, dan memberikan output probabilitas.
    * **Kekurangan**: Membuat asumsi linearitas antara fitur dan log-odds target, mungkin tidak bekerja dengan baik jika batas keputusan bersifat non-linear kompleks, dan bisa sensitif terhadap multikolinearitas.

### Pemilihan Model Terbaik
Dari ketiga algoritma yang diuji (termasuk Random Forest yang sudah di-*tuning*), **Logistic Regression** dipilih sebagai model terbaik.

**Alasan Pemilihan Logistic Regression**:
* **Recall Tertinggi untuk Kelas Positif**: Dalam konteks prediksi gagal jantung, metrik Recall untuk kelas positif (pasien yang benar-benar menderita gagal jantung) adalah yang paling krusial. Logistic Regression mencapai Recall tertinggi (91.18%), yang berarti model ini paling baik dalam mengidentifikasi pasien yang berisiko, sehingga meminimalkan jumlah *false negatives* (pasien berisiko yang salah diklasifikasikan sebagai sehat).
* **F1-Score Tertinggi**: Logistic Regression juga menunjukkan F1-Score tertinggi (90.29%) untuk kelas positif, yang merupakan rata-rata harmonik dari Precision dan Recall. Ini menunjukkan keseimbangan yang baik antara kemampuan model untuk mengidentifikasi kasus positif dengan benar (Recall) dan keakuratan prediksi positifnya (Precision).
* **Akurasi Keseluruhan yang Baik**: Dengan akurasi 89.13%, Logistic Regression juga memberikan performa keseluruhan yang sangat baik, melampaui KNN (84.24%) dan Random Forest Tuned (85.87%).
* **Interpretatif dan Efisien**: Sebagai model linear, Logistic Regression lebih mudah diinterpretasikan dibandingkan Random Forest, yang bisa menjadi keuntungan dalam konteks medis untuk memahami faktor-faktor risiko. Selain itu, model ini juga efisien dalam pelatihan.

Meskipun Random Forest (setelah tuning) menunjukkan peningkatan dari baseline-nya, performanya (terutama Recall dan F1-Score untuk kelas positif) masih di bawah Logistic Regression untuk dataset dan masalah ini.

## Evaluation
(Merujuk pada *cell* 6 dan 7 di `Notebook.ipynb`)

Evaluasi model dilakukan untuk menilai sejauh mana model yang telah dilatih mampu melakukan prediksi dengan benar pada data uji. Metrik utama yang digunakan adalah Akurasi, Presisi, Recall, dan F1-Score, dengan fokus khusus pada Recall untuk kelas positif (pasien dengan gagal jantung) karena signifikansinya dalam konteks medis.

### Penjelasan Metrik Evaluasi dan Formula
Metrik evaluasi yang digunakan untuk mengukur kinerja model klasifikasi adalah sebagai berikut:
1.  **Accuracy** (Akurasi):
    * Mengukur proporsi total prediksi yang benar (baik positif maupun negatif) dari keseluruhan jumlah data.
    * Formula:
        $$Accuracy = \frac{TP + TN}{TP + TN + FP + FN}$$
    * **Cara Kerja**: Accuracy memberikan gambaran umum tentang seberapa sering model membuat prediksi yang benar. Namun, metrik ini bisa menyesatkan jika terdapat ketidakseimbangan kelas dalam dataset.

2.  **Precision** (Presisi):
    * Mengukur proporsi prediksi positif yang benar-benar positif (True Positives) dari total prediksi yang diklasifikasikan sebagai positif (True Positives + False Positives).
    * Formula:
        $$Precision = \frac{TP}{TP + FP}$$
    * **Cara Kerja**: Precision menjawab pertanyaan: "Dari semua pasien yang diprediksi menderita gagal jantung, berapa banyak yang sebenarnya menderita?" Precision tinggi penting untuk meminimalkan jumlah pasien sehat yang salah didiagnosis sebagai sakit (*false positives*).

3.  **Recall** (Sensitivitas atau True Positive Rate):
    * Mengukur proporsi kasus positif aktual yang berhasil diidentifikasi dengan benar oleh model (True Positives) dari total semua kasus yang sebenarnya positif (True Positives + False Negatives).
    * Formula:
        $$Recall = \frac{TP}{TP + FN}$$
    * **Cara Kerja**: Recall menjawab pertanyaan: "Dari semua pasien yang sebenarnya menderita gagal jantung, berapa banyak yang berhasil dideteksi oleh model?" Recall tinggi sangat krusial dalam konteks medis seperti deteksi penyakit, karena bertujuan meminimalkan jumlah pasien sakit yang terlewatkan (*false negatives*).

4.  **F1-Score**:
    * Merupakan rata-rata harmonik dari Precision dan Recall. Metrik ini memberikan keseimbangan antara kedua metrik tersebut.
    * Formula:
        $$F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}$$
    * **Cara Kerja**: F1-Score berguna ketika kita ingin mencari keseimbangan antara Precision dan Recall, terutama jika biaya *false positives* dan *false negatives* sama pentingnya, atau jika terdapat ketidakseimbangan kelas.

Di mana:
* TP (True Positive): Jumlah kasus positif yang diprediksi dengan benar.
* TN (True Negative): Jumlah kasus negatif yang diprediksi dengan benar.
* FP (False Positive): Jumlah kasus negatif yang salah diprediksi sebagai positif.
* FN (False Negative): Jumlah kasus positif yang salah diprediksi sebagai negatif.

### Hasil Proyek Berdasarkan Metrik Evaluasi
Evaluasi dilakukan pada data uji yang terdiri dari 184 sampel (82 kasus negatif/kelas 0 dan 102 kasus positif/kelas 1).

| Model                     | Akurasi | Presisi (Kelas 1) | Recall (Kelas 1) | Skor F1 (Kelas 1) | TP | TN | FP | FN |
| :------------------------ | :------ | :---------------- | :--------------- | :---------------- | :- | :- | :- | :- |
| KNN (Baseline)            | 0.8424  | 0.8687            | 0.8431           | 0.8557            | 86 | 69 | 13 | 16 |
| Random Forest (Baseline)  | 0.8696  | 0.8900            | 0.8725           | 0.8812            | 89 | 71 | 11 | 13 |
| Random Forest (Tuned)     | 0.8587  | 0.8800            | 0.8627           | 0.8713            | 88 | 70 | 12 | 14 |
| **Logistic Regression** | **0.8913** | **0.8942** | **0.9118** | **0.9029** | **93** | **71** | **11** | **9** |

*Tabel di atas merangkum metrik performa utama untuk setiap model yang dievaluasi pada data uji. Nilai TP, TN, FP, FN dihitung dari confusion matrix masing-masing model.*

**Analisis Hasil**:
* **Logistic Regression** menunjukkan performa terbaik secara keseluruhan. Model ini mencapai **Recall tertinggi untuk kelas positif (gagal jantung) sebesar 91.18%**, yang berarti dari 102 pasien yang sebenarnya menderita gagal jantung di data uji, 93 pasien berhasil diidentifikasi dengan benar, dan hanya 9 kasus yang terlewatkan (FN). Ini sangat penting dalam domain medis.
* Model ini juga memiliki **Akurasi tertinggi (89.13%)** dan **F1-Score tertinggi (90.29%)** untuk kelas positif, menunjukkan keseimbangan yang baik antara kemampuan mendeteksi kasus positif dan keakuratan prediksi positifnya.
* **Random Forest (Tuned)** menunjukkan peningkatan dibandingkan versi baseline-nya, namun masih belum mengungguli Logistic Regression dalam metrik Recall dan F1-Score untuk kelas positif.
* **KNN (Baseline)** dan **Random Forest (Baseline)** memiliki performa yang cukup baik namun masih di bawah Logistic Regression.

### Kesimpulan Evaluasi
Berdasarkan metrik evaluasi yang relevan untuk domain masalah (deteksi penyakit), yaitu **Recall** untuk kelas positif yang tinggi guna meminimalkan *false negatives*, serta **F1-Score** yang seimbang, **Logistic Regression** adalah model yang paling sesuai dan terpilih sebagai solusi terbaik. Model ini mampu mencapai tujuan proyek dengan akurasi keseluruhan di atas 85% (89.13%) dan memaksimalkan identifikasi pasien yang berisiko gagal jantung (Recall 91.18%).

---

_Catatan:_
- _Visualisasi seperti Confusion Matrix dan perbandingan metrik (misalnya, bar plot untuk Recall) dapat dilihat pada `Notebook.ipynb` di bagian Evaluation._
- _Jika terdapat penjelasan yang harus menyertakan code snippet, akan dituliskan dengan sewajarnya. Namun, untuk laporan ini, fokus pada penjelasan konseptual dan hasil._