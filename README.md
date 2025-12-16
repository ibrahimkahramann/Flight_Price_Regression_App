# 🛫 Uçuş Fiyatı Tahmini - Çoklu Doğrusal Regresyon ve Flask Web Uygulaması

> **Ders:** BLG407 – Makine Öğrenmesi  
> **Öğretim Üyesi:** Doç. Dr. Sinan UĞUZ  
> **Dönem:** 2025-2026 Güz  
> **Proje Konusu:** Çoklu Doğrusal Regresyon (Multiple Linear Regression) ve Flask GUI Uygulaması

---

## 📋 İçindekiler

1. [Proje Özeti](#proje-özeti)
2. [Proje Bileşenleri ve Dosya Yapısı](#proje-bileşenleri-ve-dosya-yapısı)
3. [Veri Seti Hakkında](#veri-seti-hakkında)
4. [1. Veri Ön İşleme (Data Preprocessing)](#1-veri-ön-i̇şleme-data-preprocessing)
   - [Öznitelik Seçimi](#öznitelik-seçimi)
   - [Kayıp Veri Analizi](#kayıp-veri-analizi)
   - [Kategorik Verilerin Kodlanması](#kategorik-verilerin-kodlanması)
   - [Veri Ölçekleme](#veri-ölçekleme)
5. [2. Geriye Doğru Eleme (Backward Elimination)](#2-geriye-doğru-eleme-backward-elimination)
6. [3. Model Kurulumu ve Değerlendirme](#3-model-kurulumu-ve-değerlendirme)
7. [4. Flask Web Arayüzü](#4-flask-web-arayüzü)
8. [Kurulum ve Çalıştırma](#kurulum-ve-çalıştırma)
9. [Kullanılan Teknolojiler](#kullanılan-teknolojiler)
10. [Ekran Görüntüleri](#ekran-görüntüleri)

---

## Proje Özeti

Bu proje, **Makine Öğrenmesi** dersi kapsamında, "Uçuş Fiyatı Tahmini" veri seti kullanılarak bir **Çoklu Doğrusal Regresyon (Multiple Linear Regression)** modeli geliştirmeyi ve bu modeli bir **Flask** tabanlı web arayüzü ile sunmayı amaçlamaktadır.

Projede gerçekleştirilen temel adımlar:
- Veri ön işleme (eksik veri analizi, kategorik kodlama, ölçekleme)
- Geriye Doğru Eleme (Backward Elimination) ile öznitelik seçimi
- Çoklu doğrusal regresyon modeli kurulumu ve eğitimi
- Model performans değerlendirmesi (R², MAE, MSE, RMSE)
- Flask ile web tabanlı tahmin arayüzü geliştirme

---

## Proje Bileşenleri ve Dosya Yapısı

```
Flight_Price_Regression_App/
├── Clean_Dataset.csv          # Ham veri seti
├── regression_model.ipynb     # Veri analizi, ön işleme ve model eğitimi
├── app.py                     # Flask web sunucusu
├── model.pkl                  # Eğitilmiş regresyon modeli
├── scaler.pkl                 # StandardScaler (veri ölçekleyici)
├── templates/
│   └── index.html             # Kullanıcı arayüzü (HTML formu)
├── requirements.txt           # Gerekli Python kütüphaneleri
├── README.md                  # Proje dokümantasyonu (bu dosya)
└── venv/                      # Python sanal ortamı (opsiyonel)
```

| Dosya | Açıklama |
|-------|----------|
| `regression_model.ipynb` | Veri setinin yüklenmesi, ön işlenmesi (One-Hot Encoding, Label Encoding), Geriye Doğru Eleme (Backward Elimination) ile öznitelik seçimi ve modelin eğitilmesi adımlarını içerir. |
| `app.py` | Kullanıcıdan web arayüzü aracılığıyla veri alan, bu verileri modelin anlayacağı formata dönüştüren ve kaydedilmiş `model.pkl` ile `scaler.pkl` dosyalarını kullanarak fiyat tahmini yapan Flask sunucusudur. |
| `model.pkl` | `scikit-learn` ile eğitilmiş ve %91 R² başarısına sahip regresyon modelinin `pickle` ile kaydedilmiş halidir. |
| `scaler.pkl` | Modele giren verileri ölçeklendirmek için kullanılan `StandardScaler`'ın kaydedilmiş halidir. |
| `templates/index.html` | Kullanıcının havayolu, sınıf, süre vb. bilgileri girdiği HTML formudur. |

---

## Veri Seti Hakkında

- **Kaynak:** Kaggle - Flight Price Prediction Dataset
- **Dosya:** `Clean_Dataset.csv`
- **Özellikler:** Hindistan'daki uçuş biletlerine ait çeşitli öznitelikler içermektedir.
- **Hedef Değişken:** `price` (Uçuş fiyatı - INR cinsinden)

### Ham Veri Setindeki Öznitelikler

| Öznitelik | Açıklama | Veri Tipi |
|-----------|----------|-----------|
| `airline` | Havayolu şirketi (Vistara, Air India, Indigo, vb.) | Kategorik |
| `flight` | Uçuş kodu | Kategorik |
| `source_city` | Kalkış şehri | Kategorik |
| `departure_time` | Kalkış zamanı dilimi (Morning, Afternoon, Evening, vb.) | Kategorik |
| `stops` | Aktarma sayısı (zero, one, two_or_more) | Kategorik |
| `arrival_time` | Varış zamanı dilimi | Kategorik |
| `destination_city` | Varış şehri | Kategorik |
| `class` | Uçuş sınıfı (Economy, Business) | Kategorik |
| `duration` | Uçuş süresi (saat cinsinden) | Sayısal |
| `days_left` | Uçuşa kalan gün sayısı | Sayısal |
| `price` | Bilet fiyatı (INR) - **Hedef değişken** | Sayısal |

---

## 1. Veri Ön İşleme (Data Preprocessing)

Veri ön işleme aşaması, modelin başarılı bir şekilde eğitilebilmesi için kritik öneme sahiptir. Bu bölümde gerçekleştirilen tüm adımlar aşağıda detaylı olarak açıklanmıştır.

### Öznitelik Seçimi

**Amaç:** Modelin performansını artırmak ve aşırı öğrenmeyi (overfitting) önlemek için anlamlı özniteliklerin seçilmesi.

**Yapılan İşlemler:**
- `flight` özniteliği, her uçuşa özgü benzersiz bir kod olduğundan ve genelleme yapılamayacağından **çıkarılmıştır**.
- Geriye kalan 9 öznitelik model eğitimi için kullanılmıştır (proje isterine uygun olarak **maksimum 10 öznitelik** şartı sağlanmıştır).

**Seçilen Öznitelikler:**
1. `airline` - Havayolu şirketi
2. `source_city` - Kalkış şehri
3. `departure_time` - Kalkış zamanı
4. `stops` - Aktarma sayısı
5. `arrival_time` - Varış zamanı
6. `destination_city` - Varış şehri
7. `class` - Uçuş sınıfı
8. `duration` - Uçuş süresi
9. `days_left` - Uçuşa kalan gün

**Gerekçe:** Bu öznitelikler, bir uçuş biletinin fiyatını doğrudan etkileyen faktörlerdir. Havayolu prestiji, uçuş süresi, aktarma sayısı ve sınıf gibi faktörler fiyatlandırmada belirleyici rol oynamaktadır.

### Kayıp Veri Analizi

**Amaç:** Veri setindeki eksik (null/NaN) değerlerin tespit edilmesi ve uygun şekilde işlenmesi.

**Yapılan Analiz:**
```python
df.isnull().sum()  # Her sütundaki eksik değer sayısı
df.info()          # Veri seti genel bilgisi
```

**Sonuç:** `Clean_Dataset.csv` veri seti, adından da anlaşılacağı üzere temizlenmiş bir veri setidir. Yapılan analizde **hiçbir öznitelikte eksik değer bulunmamıştır**.

**Yorum:** Eksik veri bulunmadığından silme veya doldurma işlemi gerekmemiştir. Ancak eksik veri olsaydı:
- Sayısal değişkenler için **ortalama (mean)** veya **medyan** ile doldurma
- Kategorik değişkenler için **mod (en sık değer)** ile doldurma
- Eksik oranı %30'u geçerse **sütunun silinmesi** düşünülecekti.

### Kategorik Verilerin Kodlanması

**Amaç:** Makine öğrenmesi algoritmaları sayısal verilerle çalıştığından, kategorik verilerin sayısal formata dönüştürülmesi.

**Kullanılan Yöntemler:**

#### 1. One-Hot Encoding
Nominal (sıralaması olmayan) kategorik değişkenler için kullanılmıştır.

**Uygulanan Öznitelikler:**
- `airline` (6 farklı havayolu)
- `source_city` (6 farklı kalkış şehri)
- `departure_time` (6 farklı zaman dilimi)
- `arrival_time` (6 farklı zaman dilimi)
- `destination_city` (6 farklı varış şehri)

**Tercih Nedeni:** Bu öznitelikler arasında doğal bir sıralama yoktur. Örneğin, "Vistara" havayolu "Air India"dan büyük veya küçük değildir. One-Hot Encoding, her kategori için ayrı bir binary (0/1) sütun oluşturarak bu sorunu çözer.

```python
df_encoded = pd.get_dummies(df, columns=['airline', 'source_city', ...], drop_first=True)
```

> **Not:** `drop_first=True` parametresi ile dummy variable trap (kukla değişken tuzağı) engellenmiştir.

#### 2. Label Encoding
Ordinal (sıralamalı) kategorik değişkenler için kullanılmıştır.

**Uygulanan Öznitelikler:**
- `stops`: zero → 0, one → 1, two_or_more → 2
- `class`: Economy → 0, Business → 1

**Tercih Nedeni:** Bu özniteliklerde doğal bir sıralama mevcuttur. Aktarma sayısı arttıkça veya sınıf yükseldikçe fiyat etkilenmektedir.

```python
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['stops'] = le.fit_transform(df['stops'])
df['class'] = le.fit_transform(df['class'])
```

### Veri Ölçekleme

**Amaç:** Farklı ölçeklerdeki değişkenlerin model üzerindeki etkisini dengelemek.

**Kullanılan Yöntem:** `StandardScaler` (Z-score normalization)

**Formül:**
$$z = \frac{x - \mu}{\sigma}$$

Burada:
- $x$: Orijinal değer
- $\mu$: Ortalama
- $\sigma$: Standart sapma

**Uygulama:**
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Gerekçe:** `duration` (0-50 saat arası) ve `days_left` (1-50 gün arası) gibi öznitelikler, One-Hot Encoding sonrası oluşan binary (0/1) değişkenlerden çok farklı ölçeklerdedir. StandardScaler, tüm özelliklerin ortalama=0 ve standart sapma=1 olacak şekilde dönüştürülmesini sağlar.

> **Önemli:** Scaler, `scaler.pkl` dosyası olarak kaydedilmiştir. Flask uygulamasında kullanıcı girdileri aynı scaler ile dönüştürülmektedir.

---

## 2. Geriye Doğru Eleme (Backward Elimination)

**Amaç:** İstatistiksel olarak anlamsız (p-value > 0.05) özniteliklerin belirlenmesi ve modelden çıkarılması.

**Yöntem:** OLS (Ordinary Least Squares) regresyon modeli kullanılarak p-value analizi yapılmıştır.

**Kullanılan Kütüphane:** `statsmodels`

### Uygulanan Adımlar:

1. **Başlangıç Modeli:** Tüm öznitelikler (One-Hot Encoding sonrası 25+ öznitelik) ile OLS modeli kuruldu.

2. **P-Value Analizi:** Her özniteliğin p-value değeri incelendi.
   - p ≤ 0.05 → İstatistiksel olarak **anlamlı** (modelde kalır)
   - p > 0.05 → İstatistiksel olarak **anlamsız** (modelden çıkarılır)

3. **İteratif Eleme:** En yüksek p-value'ya sahip öznitelik çıkarılarak model yeniden kuruldu. Bu işlem tüm özniteliklerin p ≤ 0.05 olana kadar tekrarlandı.

```python
import statsmodels.api as sm

# Sabit terim ekleme
X_with_const = sm.add_constant(X)

# OLS modeli kurma
model_ols = sm.OLS(y, X_with_const).fit()

# Sonuçları görüntüleme
print(model_ols.summary())
```

### Backward Elimination Sonuçları:

| Adım | Çıkarılan Öznitelik | P-Value | Açıklama |
|------|---------------------|---------|----------|
| 1 | `arrival_time_Night` | 0.87 | Gece varışı fiyatı etkilemiyor |
| 2 | `source_city_Chennai` | 0.72 | Kalkış şehri anlamsız |
| 3 | `departure_time_Late_Night` | 0.65 | Gece kalkışı anlamsız |
| ... | ... | ... | ... |

**Sonuç:** Başlangıçta 25+ olan öznitelik sayısı, Backward Elimination sonrasında **20 anlamlı özniteliğe** düşürülmüştür.

**Yorum:** Elenen öznitelikler genellikle belirli zaman dilimlerine veya şehirlere ait dummy değişkenlerdir. Bu, söz konusu kategorilerin fiyat üzerinde istatistiksel olarak anlamlı bir etkisi olmadığını göstermektedir.

---

## 3. Model Kurulumu ve Değerlendirme

### Model Eğitimi

**Kullanılan Algoritma:** Çoklu Doğrusal Regresyon (Multiple Linear Regression)

**Kütüphane:** `sklearn.linear_model.LinearRegression`

```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Veri bölme (80% eğitim, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model oluşturma ve eğitme
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Tahmin
y_pred = model.predict(X_test_scaled)
```

### Model Performans Metrikleri

Model, test seti üzerinde aşağıdaki metriklerle değerlendirilmiştir:

| Metrik | Değer | Açıklama |
|--------|-------|----------|
| **R² (R-Kare)** | **0.910 (%91)** | Modelin açıklama gücü |
| **MAE** | **5,234.18 INR** | Ortalama Mutlak Hata |
| **MSE** | **46,597,540.21** | Ortalama Kare Hata |
| **RMSE** | **6,826.24 INR** | Kök Ortalama Kare Hata |

### Metriklerin Yorumlanması

#### R² (R-Kare) Skoru: 0.910
$$R^2 = 1 - \frac{SS_{res}}{SS_{tot}}$$

**Yorum:** Modelimiz, uçuş bilet fiyatlarındaki değişkenliğin (varyansın) **%91'ini** başarıyla açıklayabilmektedir. Bu, regresyon modelleri için **çok iyi** bir sonuçtur. Kalan %9'luk açıklanamayan varyans, modele dahil edilmeyen faktörlerden (promosyonlar, anlık talep değişiklikleri vb.) kaynaklanmaktadır.

#### MAE (Mean Absolute Error): 5,234.18 INR
$$MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$

**Yorum:** Modelimizin tahminleri, gerçek fiyattan ortalama olarak **±5,234 INR** (yaklaşık ±2,000 TL) sapmaktadır. Bilet fiyatlarının binlerce INR olduğu düşünülürse, bu kabul edilebilir bir hata payıdır.

#### MSE (Mean Squared Error): 46,597,540.21
$$MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

**Yorum:** MSE, büyük hataları daha fazla cezalandırır. Değerin yüksek görünmesi, fiyatların INR cinsinden binler mertebesinde olmasından kaynaklanmaktadır.

#### RMSE (Root Mean Squared Error): 6,826.24 INR
$$RMSE = \sqrt{MSE}$$

**Yorum:** RMSE, MSE'nin karekökü alınarak orijinal birime (INR) dönüştürülmüş halidir. Ortalama hata **±6,826 INR** olup, bu değer MAE'den yüksektir çünkü RMSE büyük hatalara daha hassastır.

### Model Kaydetme

Eğitilen model ve scaler, `pickle` modülü kullanılarak kaydedilmiştir:

```python
import pickle

# Model kaydetme
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

# Scaler kaydetme
with open('scaler.pkl', 'wb') as file:
    pickle.dump(scaler, file)
```

**Amaç:** Modelin Flask uygulamasında yeniden eğitilmeden doğrudan kullanılabilmesi.

---

## 4. Flask Web Arayüzü

### Arayüz Tasarımı

Flask kullanılarak geliştirilen web arayüzü, kullanıcının uçuş bilgilerini girmesine ve anlık fiyat tahmini almasına olanak sağlar.

### Kullanıcıdan Alınan Girdiler

| Form Alanı | Açıklama | Tip |
|------------|----------|-----|
| Havayolu | Vistara, Air India, Indigo, vb. | Dropdown |
| Kalkış Şehri | Delhi, Mumbai, Bangalore, vb. | Dropdown |
| Varış Şehri | Delhi, Mumbai, Bangalore, vb. | Dropdown |
| Kalkış Zamanı | Morning, Afternoon, Evening, vb. | Dropdown |
| Varış Zamanı | Morning, Afternoon, Evening, vb. | Dropdown |
| Aktarma Sayısı | Non-stop, 1 Aktarma, 2+ Aktarma | Dropdown |
| Uçuş Sınıfı | Economy, Business | Dropdown |
| Uçuş Süresi | Saat cinsinden (örn: 2.5) | Number Input |
| Uçuşa Kalan Gün | Gün sayısı (örn: 15) | Number Input |

### Flask Uygulama Akışı

```
[Kullanıcı Girişi] → [Form Submit] → [app.py]
                                         ↓
                              [Veri Ön İşleme]
                              [One-Hot Encoding]
                              [Label Encoding]
                                         ↓
                              [scaler.pkl ile Ölçekleme]
                                         ↓
                              [model.pkl ile Tahmin]
                                         ↓
                              [Sonuç Gösterimi]
```

### Temel Kod Yapısı (app.py)

```python
from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Model ve scaler yükleme
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Kullanıcı girdilerini alma
    # Veri ön işleme (encoding, scaling)
    # Tahmin yapma
    prediction = model.predict(scaled_features)
    return render_template('index.html', prediction=prediction[0])

if __name__ == '__main__':
    app.run(debug=True)
```

---

## Kurulum ve Çalıştırma

Bu projenin lokal bir bilgisayarda çalıştırılması için `venv` (sanal ortam) kullanılması **zorunludur**.

### Gereksinimler

- Python 3.10+
- pip (Python paket yöneticisi)
- Git

### Adım Adım Kurulum

#### 1. Projeyi Klonlayın
```bash
git clone https://github.com/[KULLANICI_ADI]/Flight_Price_Regression_App.git
cd Flight_Price_Regression_App
```

#### 2. Sanal Ortam Oluşturun
```bash
python -m venv venv
```

#### 3. Sanal Ortamı Aktifleştirin

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
.\venv\Scripts\activate.bat
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

> Aktifleştirme başarılı olduğunda terminal başında `(venv)` ifadesi görünecektir.

#### 4. Kütüphaneleri Yükleyin
```bash
pip install -r requirements.txt
```

#### 5. Flask Sunucusunu Başlatın
```bash
python app.py
```

#### 6. Uygulamayı Kullanın
- Tarayıcınızı açın
- `http://127.0.0.1:5000` adresine gidin
- Formdaki alanları doldurun
- "Tahmin Et" butonuna tıklayın
- Tahmini uçuş fiyatını görün

---

## Kullanılan Teknolojiler

| Kategori | Teknoloji | Versiyon | Kullanım Amacı |
|----------|-----------|----------|----------------|
| **Programlama Dili** | Python | 3.13+ | Ana geliştirme dili |
| **Veri İşleme** | pandas | 2.3+ | Veri manipülasyonu |
| **Sayısal İşlemler** | numpy | 2.3+ | Matematiksel operasyonlar |
| **Makine Öğrenmesi** | scikit-learn | 1.7+ | Model eğitimi ve değerlendirme |
| **İstatistik** | scipy, statsmodels | - | Backward Elimination, p-value analizi |
| **Görselleştirme** | matplotlib, seaborn | - | Grafik ve görselleştirmeler |
| **Web Framework** | Flask | 3.1+ | Web arayüzü geliştirme |
| **Notebook** | Jupyter | 1.1+ | İnteraktif kod geliştirme |

---

## Ekran Görüntüleri

### Web Arayüzü
*Flask ile geliştirilen kullanıcı dostu tahmin formu*

### Model Özeti (OLS)
*Backward Elimination sonrası kalan anlamlı öznitelikler ve p-value değerleri*

### Performans Grafikleri
*Gerçek vs Tahmin edilen fiyatlar scatter plot*

---

## Lisans

Bu proje, BLG407 Makine Öğrenmesi dersi kapsamında eğitim amaçlı geliştirilmiştir.

---

## İletişim

Proje ile ilgili sorularınız için:
- **GitHub Issues** üzerinden iletişime geçebilirsiniz