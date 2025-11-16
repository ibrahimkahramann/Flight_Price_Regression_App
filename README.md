# Proje 3: Uçuş Fiyatı Tahmini (Çoklu Regresyon ve Flask)

Bu proje, Makine Öğrenmesi dersi kapsamında, "Uçuş Fiyatı Tahmini" veri seti kullanılarak bir Çoklu Doğrusal Regresyon (Multiple Linear Regression) modeli geliştirmeyi ve bu modeli bir Flask web arayüzü ile sunmayı amaçlamaktadır.

## Proje Bileşenleri

1.  **`regression_model.ipynb`:** Veri setinin yüklenmesi, ön işlenmesi (One-Hot Encoding, Label Encoding), Geriye Doğru Eleme (Backward Elimination) ile öznitelik seçimi ve modelin eğitilmesi adımlarını içerir.
2.  **`app.py`:** Kullanıcıdan web arayüzü (`index.html`) aracılığıyla veri alan, bu verileri modelin anlayacağı formata dönüştüren ve kaydedilmiş `model.pkl` ile `scaler.pkl` dosyalarını kullanarak fiyat tahmini yapan Flask sunucusudur[cite: 54, 55].
3.  **`model.pkl`:** `scikit-learn` ile eğitilmiş ve %91 R² başarısına sahip regresyon modelinin kaydedilmiş halidir.
4.  **`scaler.pkl`:** Modele giren verileri ölçeklendirmek için kullanılan `StandardScaler`'ın kaydedilmiş halidir.
5.  **`templates/index.html`:** Kullanıcının havayolu, sınıf, süre vb. bilgileri girdiği HTML formudur.

## Model Sonuçları

Model, 20 adet anlamlı öznitelik (`p <= 0.05`) kullanılarak eğitilmiştir. Test seti üzerindeki başarı metrikleri şöyledir:

* **R-Kare (R²):** **0.910 (veya %91)**
    * *Yorum: Modelimiz, bilet fiyatlarındaki değişkenliğin %91'ini başarıyla açıklayabilmektedir.*
* **RMSE (Hata Payı):** **6826.24 INR**
    * *Yorum: Modelimizin tahminleri, gerçek fiyattan ortalama olarak 6826 TL sapmaktadır.*

## Kurulum ve Çalıştırma

Bu projenin lokal bir bilgisayarda çalıştırılması için `venv` (sanal ortam) kullanılması tavsiye edilir.

1.  **Projeyi Klonlayın:**
    ```bash
    git clone [REPO_URLUNUZ]
    cd MLR_Flask_App
    ```

2.  **Sanal Ortam Oluşturun:**
    ```bash
    python -m venv venv
    ```

3.  **Sanal Ortamı Aktifleştirin:**
    * Windows (PowerShell): `.\venv\Scripts\Activate.ps1`
    * Mac/Linux: `source venv/bin/activate`

4.  **Kütüphaneleri Yükleyin:**
    ```bash
    pip install -r requirements.txt
    ```

5.  **Flask Sunucusunu Başlatın:**
    ```bash
    python app.py
    ```

6.  **Kullanın:**
    * Tarayıcınızı açın ve `http://127.0.0.1:5000` adresine gidin.
    * Formdaki özellikleri doldurarak uçuş fiyatı tahmini yapın.