# 🛡️ Violence Guard: Termal + RGB Sensör Füzyonu ile Şiddet Tespiti

**TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projesi** (Mayıs – Aralık 2025)
*Yapay Zeka ve Sensör Teknolojileri Kullanılarak Kadın ve Çocuklara Yönelik Şiddetin Önlenmesi ve Caydırıcılığın Artırılması*

Violence Guard, NVIDIA Jetson üzerinde gerçek zamanlı çalışan bir erken tehdit tespit sistemidir. RGB kamerada YOLO tabanlı kavga tespitini, MLX90640 termal kameradan gelen vücut sıcaklığı analiziyle birleştirir ve olası bir şiddet anında kanıt görüntüleriyle birlikte Telegram'a anlık uyarı gönderir.

![Termal kamera (solda) ve RGB kamera (sağda) ile eş zamanlı tespit](docs/termal-rgb-tespit-bulanik.jpg)

## Sonuçlar

| Metrik (doğrulama seti) | Değer |
|---|---|
| mAP@50 | **≈ %99** |
| Precision | **≈ %98** |
| Recall | **≈ %96** |

Model, Roboflow üzerinde hazırlanan özel bir veri setiyle eğitilen YOLO tabanlı bir nesne algılama modelidir.

## Nasıl çalışır?

```
USB kamera ──► YOLO kavga tespiti ──────────┐
                                             ├──► Karar: ikisi birden ──► Tehdit skoru ──► Telegram uyarısı
MLX90640 ───► Termal analiz (sıcaklık artışı)┘          (yanlış alarmı azaltır)      + kanıt görüntüleri
```

- **İki koşullu karar:** Yalnızca termal risk ya da yalnızca görsel algılama alarm üretmez. İki koşul aynı anda sağlandığında "gerçek tehdit" kabul edilir. Bu, yanlış pozitif alarmları belirgin biçimde azaltır.
- **Termal analiz:** Termal kare ortam sıcaklığına göre normalize edilir, kişi bazında ani sıcaklık artışları izlenir. Düşük ışıkta ve gece de çalışır. Sensör sıcaklık sapması için kalibrasyon dosyası desteklenir.
- **Tehdit skoru (0–100):** Model güveni, hareket seviyesi ve termal veriler birleştirilerek hesaplanır.
- **Çok iş parçacıklı mimari:** Termal veri toplama, RGB görüntü işleme ve yapay zekâ çıkarımı ayrı thread'lerde çalışır; gerçek zamanlı performans korunur.
- **Kanıt toplama:** Olay anında ekran görüntüleri kaydedilir (son 40 kare tutulur) ve uyarıyla birlikte gönderilir.

| Telegram uyarısı | Terminal çıktısı |
|---|---|
| <img src="docs/telegram-uyari-bulanik.jpg" width="300"/> | ![Uyarı](docs/03-terminal-uyari.jpg)<br><br>![Başlangıç](docs/04-terminal-baslangic.jpg) |

## Donanım

- **İşlemci:** NVIDIA Jetson Nano (dizüstü bilgisayarda da çalışır)
- **Termal sensör:** MLX90640 (I2C, 32×24)
- **Kamera:** USB webcam

## Kurulum

```bash
pip install opencv-python numpy inference-sdk python-dotenv
# Jetson / Raspberry Pi üzerinde termal sensör için:
pip install adafruit-blinka adafruit-circuitpython-mlx90640
```

`.env` dosyası:

```
ROBOFLOW_API_KEY=...
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
```

Çalıştırma:

```bash
python violence_guard.py      # ESC: çıkış, K: termal kalibrasyon
```

## Ekip

- **Arda Can Tunç** (proje yürütücüsü)
- Nurettin Ünal, Erkan Ersoy, Cumali Üsgel (araştırmacılar)
- **Danışman:** Doç. Dr. Murat Taşyürek, Kayseri Üniversitesi
