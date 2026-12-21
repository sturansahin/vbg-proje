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

Tam NGSIM verisi `C:\Users\Turan\Downloads\export.csv` yolundadır. Notebook bu dosyanın yolunu kullanır. Önizleme bir çalışma örneğidir.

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

Tam NGSIM veri setini [resmi veri portalından](https://catalog.data.gov/dataset/next-generation-simulation-ngsim-vehicle-trajectories-and-supporting-data) CSV olarak indirin. İndirdiğiniz dosyanın yolunu `01_veri_temizleme.ipynb` içindeki `RAW_CSV` ve `02_tam_veri_temizleme.ipynb` içindeki `SOURCE_CSV` değişkenlerine yazın. İkinci Notebook, I-80 ham alt kümesini ve temizlenmiş veriyi oluşturur.

Tam ve işlenmiş büyük CSV dosyaları ile Python sanal ortamı yerel olarak saklanır. Örnek veri ve temizleme istatistikleri depoda bulunur.
