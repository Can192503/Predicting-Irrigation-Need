# 🌾 SULAMA İHTİYACI TAHMİNLEME VE MODEL KARŞILAŞTIRMASI

---

# 📌 VERİ SETİ BİLGİSİ
Bu proje, **Kaggle Playground Series** kapsamında sunulan gerçek dünya veri seti kullanılarak geliştirilmiştir. 

> **Veri Setine Buradan Ulaşabilirsiniz:** [Kaggle - Playground Series S4E5 (Irrigation Prediction)](https://www.kaggle.com/competitions/playground-series-s4e5/data)

---

# 🚀 HUMAN-AI COLLABORATION (İNSAN-YZ İŞ BİRLİĞİ)
Proje geliştirme sürecinde, modern veri bilimi pratiklerine uygun olarak ileri seviye yapay zeka araçlarından stratejik destek alınmıştır:

* **ChatGPT (GPT-4o):** Veri ön işleme stratejileri, hiperparametre optimizasyonu (Fine-tuning) ve kod yapısının mimari kurgusunda ana danışman olarak kullanılmıştır.
* **Gemini:** Algoritmalar arası teorik performans kıyaslamaları, teknik dokümantasyonun yapılandırılması ve Kaggle veri seti analizlerinde katkı sağlamıştır.

---

# 📊 PROJE ÖZETİ VE KAPSAM
Çalışmada; toprak nemi, sıcaklık ve hava nemi gibi değişkenler üzerinden sulama ihtiyacının tahmini için bir **Ensemble Learning** (Topluluk Öğrenme) yaklaşımı benimsenmiştir. Tek bir model yerine, sektör standardı olan üç büyük gradient boosting algoritması eğitilerek karşılaştırmalı bir analiz sunulmuştur.

---

# 🛠️ TEKNİK ALTYAPI VE MODELLER
Projede kullanılan temel teknoloji yığını ve karşılaştırılan algoritmalar şunlardır:

* **Modeller:**
    * `CatBoost`: Kategorik veri yönetimi ve doğal regülarizasyon gücü.
    * `XGBoost`: Esneklik ve yüksek performans (Endüstri Standardı).
    * `LightGBM`: Büyük veri setlerinde hız ve düşük bellek kullanımı.
* **Kütüphaneler:** `Pandas`, `NumPy`, `Scikit-Learn`, `Seaborn`, `Matplotlib`.
* **Geliştirme Ortamı:** `Jupyter Notebook (Anaconda)`.

---

# 📋 VERİ SETİ DEĞİŞKENLERİ
* **Temperature (°C):** Ortam sıcaklığı.
* **Humidity (%):** Hava nem oranı.
* **Soil Moisture:** Toprağın anlık su içeriği.
* **Crop Type:** Mahsul türü (Kategorik).
* **Target (Label):** Sulama İhtiyacı (0: Hayır / 1: Evet).

---



> **Kritik Analiz:** Yapılan incelemeler sonucunda, tüm modellerde **Toprak Nemi** değişkeninin karara etki eden en yüksek ağırlıklı faktör (Feature Importance) olduğu doğrulanmıştır.

---


