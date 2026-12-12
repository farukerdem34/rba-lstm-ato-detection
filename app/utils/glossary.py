"""Centralized, plain-language Turkish glossary for hover tooltips across the app."""

from __future__ import annotations

TERMS: dict[str, str] = {
    "ato": (
        "**ATO (Account Takeover — Hesap Ele Geçirme):** Bir saldırganın sızdırılmış "
        "şifre veya oltalama yoluyla meşru kullanıcının hesabına yetkisiz erişmesidir. "
        "Bu veri setinde yalnızca değerlendirme etiketi olarak kullanılır."
    ),
    "reconstruction_mse": (
        "**Reconstruction MSE (Yeniden Yapılandırma Hatası):** Autoencoder modelinin "
        "girdi olarak aldığı oturum penceresini geri üretirken yaptığı ortalama kare hatasıdır. "
        "Düşük MSE normal davranışı, yüksek MSE ise alışılmadık (anomali) davranışı gösterir."
    ),
    "threshold_sigma": (
        "**Anomali Eşiği (μ + σ·s):** Doğrulama (normal) pencerelerinin hata ortalaması (μ) "
        "ile standart sapmasının (s) σ katının toplamıdır. σ büyüdükçe eşik yükselir "
        "(yanlış alarm azalır ama ATO kaçırılabilir); küçüldükçe eşik düşer (daha hassas olur)."
    ),
    "ato_status": (
        "Gerçek ATO penceresinin yeniden yapılandırma hatası (MSE) belirlenen eşiği "
        "aştıysa **Tespit edildi**, eşiğin altında kaldıysa **Kaçırıldı** olarak işaretlenir."
    ),
    "ato_rank": (
        "**ATO Sıralaması (Rank):** Test setindeki tüm pencereler MSE skoruna göre büyükten "
        "küçüğe sıralandığında gerçek ATO penceresinin kaçıncı sırada olduğudur. "
        "1. sıraya ne kadar yakınsa model anomaliyi o kadar net ayırmıştır."
    ),
    "pr_auc": (
        "**PR-AUC (Precision-Recall Eğrisi Altındaki Alan):** Yüzlerce normal oturum içinde "
        "yalnızca 1–2 ATO olayı gibi aşırı dengesiz veri setlerinde modelin başarı ölçüsüdür. "
        "1.0'a yakın değerler yüksek kesinlik ve duyarlılık anlamına gelir."
    ),
    "roc_auc": (
        "**ROC-AUC:** Modelin rastgele seçilen bir ATO penceresine, rastgele bir normal "
        "pencereden daha yüksek anomali skoru verme olasılığıdır. 0.5 rastgele tahmin, "
        "1.0 mükemmel ayrım demektir."
    ),
    "far": (
        "**Yanlış Alarm Oranı (FAR — False Alarm Rate):** Aslında normal olan pencerelerin "
        "yüzde kaçının eşiği aşarak yanlışlıkla anomali diye işaretlendiğidir. "
        "Düşük olması, güvenlik ekiplerinin gereksiz uyarıyla boğulmaması için kritiktir."
    ),
    "anomaly_timeline": (
        "**Grafiği nasıl okumalı?** Yatay eksen zaman sırasıyla test pencerelerini, dikey "
        "eksen modelin hata skorunu (MSE) gösterir. Kırmızı kesikli çizgi alarm eşiğidir; "
        "çizginin üstündeki noktalar alarm üretir. Kırmızı pin ise gerçek ATO anını işaretler."
    ),
    "error_distribution": (
        "**Hata Dağılımı:** Mavi/yeşil çubuklar normal doğrulama pencerelerinin, diğer çubuklar "
        "test pencerelerinin MSE dağılımını gösterir. Testteki yüksek MSE'li uç değerler "
        "kırmızı eşik çizgisinin sağında kalıyorsa anomali net biçimde ayrışıyor demektir."
    ),
    "sigma_sensitivity": (
        "**Sigma Duyarlılığı:** Farklı σ eşik değerlerinde Yanlış Alarm Oranının (FAR %) ve "
        "ATO tespit durumunun nasıl değiştiğini gösterir. Hem ATO'nun yakalandığı hem de "
        "FAR'ın düşük kaldığı bölge ideal çalışma noktasıdır."
    ),
    "loss_curve": (
        "**Kayıp Eğrisi (Train vs. Validation MSE):** Modelin her eğitim turunda (epoch) "
        "normal oturumları ne kadar iyi öğrendiğini gösterir. İki eğrinin birlikte düşmesi "
        "sağlıklı öğrenmeye, Validation eğrisinin yükselmesi ise ezberlemeye (overfitting) işaret eder."
    ),
    "seq_len": (
        "**Pencere Uzunluğu (seq_len):** Modelin tek seferde incelediği ardışık oturum sayısıdır. "
        "Örneğin 10 seçilirse, her pencere son 10 girişin davranış örüntüsünü özetler."
    ),
    "test_buffer": (
        "**Test Tamponu (test_buffer):** İlk ATO olayından hemen önce Test setine ayrılan normal "
        "oturum sayısıdır. ATO penceresinin bağlamını kaybetmemek için her zaman "
        "`test_buffer ≥ seq_len` olmalıdır."
    ),
    "train_ratio": (
        "**Train Oranı:** ATO öncesi normal verinin yüzde kaçının model eğitimine (Train), "
        "kalanının ise eşik kalibrasyonu ve erken durdurma için doğrulamaya (Validation) "
        "ayrılacağını belirler."
    ),
    "fail_window": (
        "**Başarısız Giriş Penceresi:** Son başarısız giriş oranını hesaplarken geriye dönük "
        "kaç oturuma bakılacağını belirler (yalnızca geçmiş oturumlar kullanılır)."
    ),
    "fast_switch_sec": (
        "**Hızlı Ülke Değişimi Eşiği (saniye):** Kullanıcının önceki girişinden bu süreden "
        "daha kısa zaman içinde farklı bir ülkeden giriş yapması durumunda 'imkânsız seyahat' "
        "sinyali üretilir (ör. 7200 sn = 2 saat)."
    ),
    "causal_features": (
        "**Nedensel (Sızıntısız) Öznitelikler:** Her satır için yalnızca kendisinden önceki "
        "oturumlara bakılarak hesaplanan davranışsal sinyallerdir (ör. yeni IP/ülke, "
        "tarihsel görülme sıklığı, son başarısız giriş oranı). Gelecekten bilgi sızmaz."
    ),
    "chronological_split": (
        "**Kronolojik Bölünme:** Oturumlar rastgele karıştırılmaz, kesinlikle giriş zamanına "
        "göre sıralanır. Train ve Validation yalnızca normal (ATO == 0) oturumları içerir; "
        "ATO olayı yalnızca Test setinde yer alır."
    ),
    "hidden_dim": (
        "**Gizli Boyut (hidden_dim):** LSTM katmanlarının bellek kapasitesidir. Büyük değerler "
        "daha karmaşık örüntüleri öğrenebilir ancak az veride ezberleme (overfitting) riskini artırır."
    ),
    "num_layers": (
        "**LSTM Katman Sayısı:** Encoder ve Decoder bloklarındaki üst üste yığılı LSTM katmanı "
        "sayısıdır. 2 katman genellikle sıralı oturum verilerinde dengeli sonuç verir."
    ),
    "dropout": (
        "**Dropout Oranı:** Eğitim sırasında rastgele kapatılan nöron oranıdır. "
        "Modelin eğitim verisini ezberlemesini önleyerek genelleme gücünü artırır."
    ),
    "batch_size": (
        "**Batch Boyutu:** Her ağırlık güncellemesinde modele aynı anda verilen pencere sayısıdır."
    ),
    "epochs": (
        "**Maksimum Epoch:** Modelin tüm eğitim pencereleri üzerinden en fazla kaç tur geçeceğidir. "
        "Doğrulama hatası iyileşmezse Early Stopping eğitimi daha erken sonlandırır."
    ),
    "lr": (
        "**Öğrenme Oranı (Learning Rate):** Model ağırlıklarının her adımda ne kadar güncelleneceğini "
        "belirler. Çok büyük olursa eğitim kararsızlaşır, çok küçük olursa öğrenme yavaşlar."
    ),
    "patience": (
        "**Early Stopping Sabrı (Patience):** Doğrulama hatası (Val MSE) üst üste bu kadar epoch "
        "boyunca iyileşmezse eğitim otomatik olarak durdurulur ve en iyi ağırlıklar korunur."
    ),
    "seed": (
        "**Rastgelelik Tohumu (Seed):** Eğitimdeki rastgele başlangıç değerlerini sabitleyerek "
        "aynı parametrelerle tekrar çalıştırıldığında aynı sonuçların alınmasını sağlar."
    ),
    "device": (
        "**Çalıştırma Cihazı:** PyTorch eğitiminin yapılacağı donanım. `auto` seçiliyse "
        "sırasıyla CUDA GPU, Apple Silicon (MPS) veya CPU otomatik seçilir."
    ),
    "asn": (
        "**ASN (Autonomous System Number):** Girişin yapıldığı internet servis sağlayıcısını "
        "veya ağ operatörünü tanımlayan benzersiz numaradır."
    ),
    "data_leakage": (
        "**Veri Sızıntısı Önleme:** `Is Account Takeover` yalnızca test değerlendirmesinde "
        "kullanılır; `Is Attack IP` modele verilmez. Ölçekleyici (StandardScaler) ve kategorik "
        "sözlükler yalnızca Train setinde öğrenilir."
    ),
    "synthetic_data": (
        "**Sentetik Kullanıcı Verisi:** 9 GB'lık ham RBA CSV dosyasına ihtiyaç duymadan, "
        "gerçekçi günlük giriş ritmi, sabit cihaz/ASN profili ve seçilen saldırı senaryosuna "
        "uygun bir ATO olayı içeren tekil kullanıcı Parquet dosyası üretir."
    ),
    "ato_scenario": (
        "**ATO Saldırı Senaryosu:** Üretilecek hesap ele geçirme davranışının türünü belirler — "
        "*İmkânsız seyahat* (kısa sürede başka ülke/cihaz), *Credential stuffing* (ardışık başarısız "
        "denemeler sonrası giriş), *Gece yeni cihaz* (olağandışı saatte yabancı cihaz/ASN), "
        "*Bot/otomasyon ele geçirme* (headless/script UA + hızlı IP denemeleri) veya "
        "*Oturum kaçırma* (farklı ASN/tarayıcı ile gizli geçiş)."
    ),
    "sdv_synthesizer": (
        "**SDV Üretici Modeli:** Synthetic Data Vault (SDV 2.2) sentetik veri üreticisidir. "
        "**GaussianCopula** hızlı ve yüksek istatistiksel doğruluk sunar; **CTGAN** ve **TVAE** derin üretici "
        "ağlarla karmaşık korelasyonları öğrenir; **PAR** ardışık (sequential) oturum dinamiklerini modeller. "
        "Tüm SDV modelleri coğrafya/ASN ve cihaz/UA tutarlılığı için `FixedCombinations` (CAG) kısıtlarını uygular."
    ),
    "sdv_reference": (
        "**Referans Kullanıcı Verisi:** Seçilirse SDV yalnızca bu kullanıcının normal (`ATO == 0`) oturumlarından "
        "öğrenir ve hedef ATO olayını yeni sentetik zaman çizelgesine enjekte eder. Boş bırakılırsa çok-modlu "
        "gerçekçi kişi profili üzerinde eğitilir."
    ),
    "sdv_quality_report": (
        "**SDV Kalite & Tanısal Raporu:** SDV'nin resmi `evaluate_quality` (Sütun Şekilleri + Sütun Çifti Trendleri) "
        "ve `run_diagnostic` (Veri Geçerliliği + Yapı) metrikleridir. Tanısal geçerliliğin %100 olması beklenir."
    ),
    "noise_level": (
        "**Doğal Değişkenlik (Gürültü):** Normal oturumlar sırasında kullanıcının ikincil şehir "
        "veya mobil operatör ASN'inden giriş yapma olasılığıdır. Veriyi gerçekçi kılar."
    ),
    "auto_preprocess": (
        "**Otomatik Ön İşleme Önerisi:** Seçili kullanıcının ATO öncesi normal oturum sayısına ve "
        "yalnızca Train bölümündeki zaman/hata istatistiklerine bakarak (veri sızıntısı olmadan) "
        "belirlediğiniz sınırlar içinde en dengeli `seq_len`, `test_buffer`, `train_ratio`, "
        "`fail_window` ve `fast_switch_sec` değerlerini önerir."
    ),
    "auto_train": (
        "**Otomatik Hiperparametre Arama:** Belirlediğiniz arama sınırları ve deneme bütçesi "
        "içinde farklı LSTM mimarilerini eğitir ve **yalnızca Doğrulama (Validation) MSE** skorunu "
        "en düşük yapan kombinasyonu seçer. Test seti bu aramada kesinlikle kullanılmaz."
    ),
    "auto_sigma": (
        "**Otomatik Eşik (σ) Bulma:** İki yöntem destekler: *Doğrulama yüzdeliği* yalnızca normal "
        "doğrulama hatalarını kullanarak sızıntısız eşik hesaplar; *Test duyarlılık* ise belirlediğiniz "
        "σ sınırları ve hedef FAR altında ATO'yu yakalayan en yüksek σ değerini bulur."
    ),
    "scoring_mode": (
        "**Anomali Skorlama Modu:** *MSE* tüm pencere üzerinden skaler ortalama kare hatasını ölçer. "
        "*Mahalanobis* ise yalnızca doğrulama setinden Ledoit-Wolf regülarizasyonuyla öğrenilen "
        "çok değişkenli hata kovaryansını kullanarak özellikler arası korelasyonu ve ölçek farkını dikkate alır."
    ),
    "rnn_type": (
        "**RNN Omurgası (LSTM / GRU):** *LSTM* uzun vadeli bellek hücresi kullanır; *GRU* yaklaşık %25 "
        "daha az parametreye sahip olduğundan az oturumlu tekil kullanıcı veri setlerinde aşırı öğrenmeyi azaltabilir."
    ),
    "grad_clip": (
        "**Gradyan Kırpma (`clip_grad_norm_`):** Geri yayılım sırasında gradyan normunu üst sınırda tutarak "
        "çok katmanlı RNN eğitiminde gradyan patlamasını önler (0 ise kapalı)."
    ),
    "noise_std": (
        "**Denoising Gürültü (`noise_std`):** Yalnızca eğitim (Train) sırasında sürekli sayısal girdilere "
        "eklenen Gauss gürültüsünün standart sapmasıdır; modelin kimlik fonksiyonunu ezberlemesini önler. "
        "Doğrulama ve test setleri temiz kalır."
    ),
    "anomaly_percentile": (
        "**Ampirik Anomali Yüzdeliği:** Test penceresinin skorunun, yalnızca normal doğrulama hataları "
        "dağılımındaki yüzdelik sırasını (`%0–%100`) gösterir. Farklı kullanıcı ve modeller arasında doğrudan kıyaslanabilir."
    ),
    "f_beta": (
        "**F2 / F0.5 Skoru:** Aşırı dengesiz veri setlerinde hatırlama/kesinlik dengesini özetler. "
        "**F2** ATO kaçırmayı daha ağır cezalandırırken, **F0.5** yanlış alarmları daha ağır cezalandırır."
    ),
    "rba_decision": (
        "**4 Kademeli RBA Karar Motoru:** ML anomali skorunu `ALLOW`, `MFA`, `ALERT` ve `BLOCK` "
        "aksiyonlarına ayırır. Kural eskalasyonu açıksa deterministik güvenlik sinyalleri (ör. imkânsız seyahat + yeni ASN) "
        "karar kademesini yalnızca yukarı çekebilir (max-koruyucu); kurallar eğitim etiketi olarak asla kullanılmaz."
    ),
    "explainability": (
        "**Özellik Bazlı Açıklanabilirlik:** Pencerenin son adımındaki özellik bazlı kare yeniden yapılandırma "
        "hatalarını sıralayarak anomali skorunu en çok yükselten ilk 3 özelliği ve Türkçe açıklamasını gösterir."
    ),
    "sweep_sampling": (
        "**Eşik Tarama Ölçeği:** *Doğrusal* mod σ değerlerini eşit adımlarla tarar; *Logaritmik* mod ise "
        "sağa çarpık (ağır kuyruklu) hata dağılımlarında yüksek anomali bölgesini daha hassas örnekler."
    ),
}
