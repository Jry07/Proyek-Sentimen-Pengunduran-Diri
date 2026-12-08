# 🗳️ Analisis Sentimen Tweet: Isu Mundurnya Gibran (BiLSTM)

Proyek klasifikasi sentimen komentar/tweet berbahasa Indonesia dari platform X (Twitter) ke dalam 3 kelas: **Positif**, **Netral**, dan **Negatif**. Model dibangun dari nol menggunakan **Bidirectional LSTM (BiLSTM)** dengan TensorFlow/Keras, lalu dibuat demo web interaktif menggunakan **Gradio**.

## Link Akses Model (Google Collab)
https://colab.research.google.com/drive/16LEpfldhpG3eJR2qdf3qxAEC6pc0BTft
---

## 📌 Fitur Utama

- Preprocessing teks Indonesia: lowercase, hapus URL, mention, hashtag, emoji, angka & simbol, normalisasi huruf berulang, dan normalisasi kata gaul (slang).
- Tokenisasi + padding sequence (`MAX_WORDS = 5000`, `MAX_LEN = 50`).
- Arsitektur BiLSTM dengan Embedding, SpatialDropout, dan Dropout untuk mengurangi overfitting.
- Early stopping berdasarkan `val_loss`.
- Evaluasi: akurasi, classification report, confusion matrix, grafik akurasi & loss.
- Fungsi prediksi kalimat baru.
- Demo web Gradio dengan pendekatan **hybrid** (model AI + aturan kata kunci untuk koreksi prediksi Netral).

---

## 📂 Dataset

File: `dataset_sentimen_X.csv` (600 baris, seimbang)

| Kolom       | Deskripsi                                   |
|-------------|---------------------------------------------|
| `id`        | ID data                                     |
| `username`  | Username pengunggah                         |
| `tweet`     | Teks tweet/komentar                         |
| `sentiment` | Label: `Positif`, `Netral`, `Negatif`       |

Distribusi label: Positif = 200, Netral = 200, Negatif = 200.

> Dataset tidak disertakan di repository. Letakkan file CSV sendiri di Google Drive (atau folder proyek jika dijalankan lokal).

---

## 🧠 Arsitektur Model

```
Embedding (5000, 64, input_length=50)
   ↓
SpatialDropout1D (0.2)
   ↓
Bidirectional(LSTM 64, dropout=0.2, recurrent_dropout=0.2)
   ↓
Dense (64, ReLU)
   ↓
Dropout (0.5)
   ↓
Dense (3, Softmax)
```

- Loss: `sparse_categorical_crossentropy`
- Optimizer: `adam`
- Epoch maksimal: 20, batch size 32, EarlyStopping (patience = 5)
- Split data: 80% latih, 20% uji (stratified, `random_state=42`)

---

## 🛠️ Teknologi

- Python 3.10+
- TensorFlow / Keras
- scikit-learn
- pandas, numpy
- emoji
- matplotlib, seaborn
- Gradio

---

## 🚀 Cara Menjalankan

### Opsi 1: Google Colab (Direkomendasikan)

1. Upload file `Projek_Analisis_Sentimen.ipynb` ke Google Colab.
2. Upload `dataset_sentimen_X.csv` ke Google Drive kamu, di folder **My Drive**:
   ```
   /content/drive/MyDrive/dataset_sentimen_X.csv
   ```
3. Jalankan sel **secara berurutan dari atas ke bawah**:
   1. Mount Google Drive
   2. Baca dataset
   3. Preprocessing teks
   4. Training model BiLSTM + evaluasi
   5. Grafik loss
   6. Uji coba prediksi kalimat baru
   7. Simpan model & tokenizer
   8. Install & jalankan Gradio
4. Setelah sel Gradio berjalan, buka link publik `https://xxxx.gradio.live` yang muncul untuk mencoba demo.

> ⚠️ **Penting:** Sel Gradio memakai fungsi `bersihkan_teks` (dari sel preprocessing) dan variabel `tokenizer` serta `model` (dari sel training). Jalankan sel-sel tersebut terlebih dahulu agar tidak terjadi error `NameError`.

### Opsi 2: Jalankan Lokal

1. Clone repository:
   ```bash
   git clone https://github.com/username/analisis-sentimen-gibran.git
   cd analisis-sentimen-gibran
   ```

2. Buat virtual environment (opsional tapi disarankan):
   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux/Mac
   venv\Scripts\activate           # Windows
   ```

3. Install dependensi:
   ```bash
   pip install pandas numpy emoji scikit-learn tensorflow matplotlib seaborn gradio jupyter
   ```

4. Ubah path pada notebook agar sesuai lokasi lokal, misalnya:
   ```python
   path_file = 'dataset_sentimen_X.csv'
   ```
   Hapus atau lewati sel `drive.mount(...)`, lalu ganti path penyimpanan model:
   ```python
   model.save('model_sentimen_gibran.h5')
   ```

5. Jalankan notebook:
   ```bash
   jupyter notebook Projek_Analisis_Sentimen.ipynb
   ```

---

## 💬 Contoh Penggunaan (Prediksi Kalimat Baru)

```python
label, keyakinan = prediksi_sentimen("Gibran memang pemimpin muda terbaik, 2029 kita dukung lagi!")
print(label, f"{keyakinan:.2f}%")
# Positif 79.86%
```

Contoh hasil uji coba:

| Komentar | Prediksi |
|----------|----------|
| Gibran memang pemimpin muda terbaik, 2029 kita dukung lagi! | Positif |
| Dasar goblok, dari awal memang cuma modal bapaknya | Negatif |
| Kira-kira siapa ya yang bakal gantiin kursi wapres? | Netral |

---

## 💾 Menggunakan Kembali Model yang Sudah Disimpan

```python
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model('model_sentimen_gibran.h5')

with open('tokenizer.pickle', 'rb') as f:
    tokenizer = pickle.load(f)
with open('label_encoder.pickle', 'rb') as f:
    le = pickle.load(f)

# Gunakan fungsi clean_text() yang sama seperti di notebook
teks = clean_text("Gibran keren banget, saya dukung penuh")
seq = tokenizer.texts_to_sequences([teks])
pad = pad_sequences(seq, maxlen=50, padding='post', truncating='post')
prob = model.predict(pad, verbose=0)
print(le.classes_[np.argmax(prob)])
```

---

## 📁 Struktur Proyek

```
├── Projek_Analisis_Sentimen.ipynb   # Notebook utama
├── dataset_sentimen_X.csv           # Dataset (tidak disertakan)
├── model_sentimen_gibran.h5         # Model hasil training
├── tokenizer.pickle                 # Tokenizer
├── label_encoder.pickle             # Label encoder
└── README.md
```

---

## 📊 Hasil Evaluasi

Isi dengan hasil dari notebook kamu setelah training:

| Metrik | Nilai |
|--------|-------|
| Akurasi | XX.XX% |
| Precision (macro) | XX.XX% |
| Recall (macro) | XX.XX% |
| F1-Score (macro) | XX.XX% |

---

## ⚠️ Keterbatasan

- Dataset kecil (600 data), sehingga model belum tentu generalisasi dengan baik pada data baru.
- Kamus slang masih terbatas dan dapat ditambah.
- Sarkasme dan konteks politik yang kompleks masih sulit dideteksi.
- Demo Gradio memakai aturan kata kunci tambahan (hybrid), jadi hasilnya bisa berbeda dari prediksi model murni.

---

## 🔮 Pengembangan Selanjutnya

- Menambah jumlah data dan variasi topik.
- Mencoba pre-trained embedding / model berbasis transformer (misalnya IndoBERT).
- Menambah tahap stopword removal dan stemming.
- Deploy permanen ke Hugging Face Spaces.

---

## 📄 Lisensi

Proyek ini dibuat untuk keperluan pembelajaran/akademik.
