# Veri Bilimine Giriş – NGSIM

## Başlangıç

1. `JupyterBaslat.bat` dosyasına çift tıklayın.
2. JupyterLab açıldığında `01_veri_temizleme.ipynb` dosyasını seçin.
3. Hücreleri sırayla `Shift + Enter` ile çalıştırın.

## Dosyalar

- `01_veri_temizleme.ipynb` – veri inceleme ve temizleme hazırlığı
- `data/raw/i80_onizleme.csv` – kaynak CSV'nin son 20.000 I-80 kaydı
- `data/processed/` – temizleme çıktıları
- `requirements.txt` – proje ortamındaki gerekli kütüphaneler

Tam NGSIM verisi `data/original_data/export.csv` yolundadır. Notebook bu dosyanın yolunu kullanır. Önizleme bir çalışma örneğidir.

Proje hedefi, farklı veri örnekleme sıklıklarında şerit değiştirme tahmin başarısını karşılaştırmaktır.

## Tam veri temizleme

- `02_tam_veri_temizleme.ipynb` – adım adım açıklanan ve çalıştırılmış temizleme Notebook'u
- `data/raw/i80_ham.csv` – I-80 otoyolunun 4.566.387 ham kaydı
- `data/processed/i80_temiz.csv` – temizlenmiş 4.411.990 kayıt, 26 sütun
- `data/processed/i80_temizleme_ozeti.csv` – temizleme kararlarının sayısal özeti

Çalışma için JupyterLab'da ikinci Notebook'u açın. Kaydedilen hücre çıktıları işlemlerin sonucunu gösterir. Notebook, özgün CSV'den I-80 alt kümesini tekrar oluşturma seçeneğini de içerir.


## Depoyu yeniden çalıştırma

Depoyu klonladıktan sonra proje klasöründe PowerShell açın ve şu komutları çalıştırın.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Ardından `JupyterBaslat.bat` dosyasını çalıştırın. `01_veri_temizleme.ipynb`, depodaki 20.000 satırlık I-80 örneğiyle açılabilir.

Tam NGSIM veri setini [resmi veri portalından](https://catalog.data.gov/dataset/next-generation-simulation-ngsim-vehicle-trajectories-and-supporting-data) CSV olarak indirin. CSV dosyasını `data/original_data/export.csv` yoluna koyun. İkinci Notebook, I-80 ham alt kümesini ve temizlenmiş veriyi oluşturur.

Tam ve işlenmiş büyük CSV dosyaları ile Python sanal ortamı yerel olarak saklanır. Örnek veri ve temizleme istatistikleri depoda bulunur.

## Keşifçi veri analizi

- `03_kesifci_veri_analizi.ipynb` – açıklamalı ve çalıştırılmış EDA Notebook'u
- `figures/eda/` – yedi grafik
- `data/processed/i80_eda_ozeti.csv` – EDA bulgularının sayısal özeti

EDA Notebook'unu çalıştırmak için önce `02_tam_veri_temizleme.ipynb` ile temiz CSV dosyasını oluşturun.

## Tam NGSIM ve otonom sürüş testi

Projeye I-80, US-101, Lankershim ve Peachtree bölgeleri dahil edilmiştir. 11.850.526 ham ölçümden 704.000 birebir tekrar çıkarılmış ve 11.146.526 ölçüm elde edilmiştir. Araç hareketi tahminleri, tamamen geçmişteki üç saniyelik ölçümlerden bir saniye sonraki davranışa yönelik oluşturulur. Eğitim, doğrulama ve test ayrımı yörünge kimliğine göre yapılır.

### Jupyter çalışmaları

- `04_tam_ngsim_eda.ipynb` – dört bölgenin temizlenmesi, EDA ve hedef örnekleri
- `05_modelleme_ve_degerlendirme.ipynb` – KNN, karar ağacı, doğrusal regresyon, öznitelik seçimi, PCA ve karışıklık matrisleri
- `06_carla_canli_test.ipynb` – canlı CARLA kavşak ve otoyol testlerinin görüntüleri ve ölçümleri
- `results/` – ölçülen model ve veri sonuçları
- `figures/full/` – tam veri ve model değerlendirme grafikleri

Tam veriyi ve modelleri yeniden oluşturmak için proje klasöründe çalıştırın.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe autonomy\split_source.py
.\.venv\Scripts\python.exe autonomy\data_pipeline.py
.\.venv\Scripts\python.exe autonomy\build_datasets.py
.\.venv\Scripts\python.exe autonomy\train_models.py
```

Özellikler ve modeller `models/` ile `data/cache/learning/` klasörlerinde yerel olarak oluşturulur. Tüm konumlardaki veriler temizlenir ve etiketlenir. Hem 10/5/2 Hz karşılaştırmalarında hem de KNN maliyetini yönetmek için eğitim/test grupları ayrıldıktan sonra konum ve sınıf bazlı örneklem sınırı uygulanır.

### Test panelini açma

`PaneliBaslat.bat` dosyasına çift tıklayın. Panel `http://127.0.0.1:8765` adresinde çalışır.

Panel doğrudan CARLA 0.9.16 için hazırlanmıştır. Sunucu adresini ve portu girin. CARLA sunucusunu başlat düğmesi, ağ bağlantısı ve gerçek CARLA istemcisinin hazır olmasını kontrol ederek otomatik bağlanır. Yanıt vermeyen doğrulanmış yerel CARLA süreci gerektiğinde yeniden başlatılır. Ardından senaryoyu çalıştırın. CARLA kendi 3D penceresinde ego aracını otomatik olarak takip eder. Panelde arkadan takip, kaput ve üstten görüş açıları seçilebilir. Hava, trafik yoğunluğu, ışık durumu, örnekleme sıklığı, model ve ego rotası panelden seçilir. Gaz, fren ve direksiyon çıkışları ile karar gerekçeleri anlık görünür.

Duraklat komutu sahneyi korur. Durdur komutu test araçlarını temizler ve CARLA bağlantısını açık tutar. Başlat ile yeni bir sahne kurulabilir. Panel ayrı süreçte çalışır ve CARLA istemcisi kesildiğinde yeniden bağlanmaya izin verir. Panelin çalışma günlüğü logs/panel.log dosyasındadır.

### CARLA ortamı

Python 3.12 ile `requirements-carla.txt` paketlerini ayrı bir `.venv-carla` ortamına kurun. Bu bilgisayarda ortam ve CARLA 0.9.16 Python istemcisi kurulmuştur.

```powershell
uv venv --python 3.12 .venv-carla
uv pip install --python .venv-carla\Scripts\python.exe -r requirements-carla.txt
```

[CARLA 0.9.16 resmî Windows paketini](https://github.com/carla-simulator/carla/releases/tag/0.9.16) yasal ve yetkili erişiminizle edindiğinizde paketi `simulator/CARLA_0.9.16/` klasörüne çıkarın veya `CARLA_ROOT` ortam değişkenini paketin yoluna ayarlayın. `CARLABaslat.bat` sunucuyu düşük grafik ayarında çalıştırır. Port 2000'de bağlantı kurulur.

Bu bilgisayardaki mevcut CARLA kurulumu `%USERPROFILE%/CARLA/0.9.16/CarlaUE4.exe` yolunda bulundu. Canlı testlerde Town03_Opt haritasında kırmızı ışıkta durma, yeşilde hareket etme ve yağmur ayarı; Town04_Opt haritasında hedef aracın sola şerit değiştirmesi, 10 Hz ve 2 Hz tahminleri ile canlı RGB kamera görüntüleri doğrulandı. Test ayrıntıları `results/carla_urban_live_test.json`, `results/carla_highway_live_test.json` ve `06_carla_canli_test.ipynb` dosyalarındadır.

Bu proje gerçek araçların sürüş kontrolü için değildir. NGSIM yörünge verileri trafik sinyal fazlarını doğrudan içermez; model hareket tahminleri ve CARLA'nın simülasyon sinyalleri birlikte kullanılır. Sonuçlar ders projesinin deney koşullarına aittir.

