# CE491 | Damage AI — GitHub için küçük kod paketi

**Bu ZIP yalnızca uygulama kodlarını içerir. Yaklaşık 168 MB olan eğitilmiş model ayrı tutulur.**

Önce [KURULUM.md](KURULUM.md) dosyasındaki adımları uygula. Temel ayrım:

| Dosya | GitHub'da yeri |
| --- | --- |
| Bu ZIP'ten çıkartılan app.py ve diğer küçük kaynak dosyaları | Deponun normal **Add file → Upload files** alanı |
| CE491_Yol1_Egitilmis_Model.zip — yaklaşık 168 MB | Aynı deponun **Releases** bölümündeki dosya ekleme alanı |

**GitHub ZIP dosyasını otomatik açmaz. Kod ZIP'ini bilgisayarında çıkartıp içindeki dosyaları yükle.** Büyük eğitilmiş model ZIP'ini ise açmadan Release'e ekle.

Uygulama ana ekranda **İşlem seç** başlığıyla açılır:

1. **Tekil fotoğraf analizi:** Fotoğraf + opsiyonel çatlak genişliği → Fotoğrafı analiz et.
2. **Model performans testi:** Fotoğraflar + gerçek sınıflar → doğruluk, F1 ve karışıklık matrisi.

Kurulumu yapan kişi model bağlantısını bir kez tanımlar. Uygulamayı kullananlar model dosyası yüklemez. Yeni fotoğraf için sayfa yenilemek gerekmez.

## Tekil fotoğraf analizi

JPG, JPEG, PNG, WEBP, BMP ve TIFF okunur. Genişlik `0,3` veya `0.3` biçiminde yazılır; ölçülmediyse boş bırakılır. Aynı dosya adıyla başka görüntü yüklenmesi veya ölçümün değişmesi durumunda eski sonuç yeni sonuç gibi gösterilmez.

Genişlik boşsa fotoğraf modelinin tahmini gösterilir. Genişlik yazılırsa **fotoğraf modelinin tahmini** ile **genişlik destekli sonuç** ayrı görünür. Eğitilmiş model `image_only` türündedir; genişlik modelin öğrendiği bir girdi değildir.

| Beton çatlağı genişliği | Ayrı destek kuralı |
| --- | --- |
| Boş | Fotoğraf tahmini korunur. |
| 0 mm | Diğer hasarları dışlamaz; fotoğraf tahmini korunur. |
| 0 < w ≤ 0,5 mm | Genişlikten gelen alt sınır A. |
| 0,5 < w ≤ 3,0 mm | Genişlikten gelen alt sınır B. |
| w > 3,0 mm | Genişlikten gelen alt sınır C. |

Daha ağır fotoğraf sınıfı düşürülmez. Örneğin ham tahmin A, ölçüm 6 mm ise destekli sonuç C; ham tahmin D ise D olur. Genişlik tek başına D üretmez. Sıva/değerlendirme dışı veya çelişkili hasar tipi tahminlerinde genişlikle sınıf değiştirilmez. Bu, daha önce paylaşılan Tablo 2.1 eşiklerini kullanan proje destek kuralıdır; yönetmeliğin bütün basınç hasarı veya bina değerlendirme ölçütleri değildir.

Hasar tipleri yardımcı tahminlerdir. Model üyelerinin oy oranı doğruluk olasılığı değildir. Analiz sonucunu JSON olarak indirebilir veya bağımsız gerçek sınıfını seçerek tek tek doğruluk listesine ekleyebilirsin.

## Model performans testi

Varsayılan olarak **Yeni test yap** açılır. Şablon CSV'yi doldur veya Excel dosyanı kullan:

- Zorunlu sütunlar: `foto_id`, `hasar_sinifi`.
- İsteğe bağlı sütun: `catlak_genisligi_mm`.
- Sınıflar: O, A, B, C, D, SIVA_CATLAGI. `0` O harfi olarak okunur.
- Dosya adı ve uzantısı fotoğrafla eşleşmeli; `.jpg` ve `.jpeg` farklı dosya adlarıdır.
- Fotoğraflar birlikte seçilir; fotoğraf ZIP'i gerekmez. Bir seferde en fazla 200 fotoğraf ve toplam 400 MB.

Ham model doğruluğu, genişlik destekli akışın doğruluğu, Macro-F1, sınıf bazında sonuçlar, karışıklık matrisi ve CSV indirme bulunur. Eksik/bozuk dosyalar ayrıca raporlanır; başarı hesabına alınmadıkları belirtilir. Her yeni toplu test önceki toplu listenin yerini alır. Tek tek eklenen fotoğraflar ayrı listede tutulur.

Önceki veri setinde aynı piksel içeriği bulunan fotoğraflar varsayılan yeni görüntüler hesabına dahil edilmez. Farklı adlı kopyalar analiz edilir ve ek ağırlıklı oran gösterilir. Kırpılmış, yeniden sıkıştırılmış görüntüler veya aynı binanın farklı açıları kesin olarak ayırt edilemez. Bağımsız test için mümkünse farklı binalardan fotoğraflar kullan.

**Kayıtlı test raporu** yeni test çalıştırmaz; paketteki sonuçları yeniden hesaplar:

- 76 fotoğrafta 62 doğru: **%81,58** (sıva/değerlendirme dışı sınıfı dahil).
- Macro-F1: **0,765**.
- Yalnız gerçek etiketi O–A–B–C–D olan 63 fotoğrafta 49 doğru: **%77,78**.
- Kopyalara toplam 1 ağırlık verildiğinde **%82,64**; farklı görüntü içeriği 72.
- Veri havuzu: 360 eğitim, 76 doğrulama, 76 test; 512 kayıt ve 476 farklı görüntü içeriği.

Bu sonuçlar yeni bina/fotoğraflardaki başarı garantisi değildir. O sınıfının test grubunda yalnız 3 örnek vardır. Aynı görüntüye farklı sınıflar verilen 9 grup raporlanmıştır. Kabuk dökülmesi yardımcı modeli, eğitim grubunda yalnız 1 olumlu örnek olduğu için eğitilmemiştir. Bu bilgiler model ayrıntılarında da bulunur.

## Model ve geliştirme

Ağırlıklar ve özgün tahmin yöntemi değişmedi; yeniden eğitim yapılmadı. Model SHA-256:

`d93e961480fa67ba9246a8ba170db4656e19c79eb916c617d3db2ee3c46313dc`

Sunucu `MODEL_URL` adresinden dosyayı diske akıtarak indirir, boyutunu ve SHA-256 özetini doğrular; ardından modeli hazırlar. Yarım/yanlış indirme model olarak yüklenmez ve geçici ZIP silinir. Hazır model aynı sunucuda yeniden indirilmez. Sunucu geçici dosyaları silinerek yeniden başlatılırsa model yeniden alınır.

MODEL_URL, doğrudan indirilebilir HTTPS adresi olmalıdır. Bu sürüm şifresiz erişilebilen Release dosyalarını destekler; özel GitHub deposuna erişmek için token göndermez. Doğrudan erişilebilen süreli bir HTTPS dosya adresi de kullanılabilir; süresi dolarsa yenilenmelidir. MODEL_URL ve MODEL_PATH sırasıyla ortam değişkenlerinden veya Streamlit Secrets'tan okunur. Öncelik URL'dedir.

Yerelde özgün eğitilmiş model ZIP'ini `app.py` yanına koymak yeterlidir. Eski kurulumda `model/weights.part...` dosyaları zaten varsa geriye uyumluluk korunur; bu yeni kaynak paketinde model parçaları yoktur ve bunları yeniden yüklemek gerekmez.

Python 3.12 / Linux:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Testler (gerçek model dosyan app.py yanında değilse CE491_TEST_MODEL_ZIP ortam değişkenine yolunu ver):

```bash
python -m unittest discover -s tests -v
```

Gerçek modelle 26 kontrol geçti. Bunlara model indirme/önbellek, hasarlı indirmeyi reddetme, orijinal tahminlerle uyum, ikinci fotoğraf, sıfırlama, iki işlem seçeneği ve doğruluk hesabı dahildir. Ağ aktarımı kontrollü yerel HTTP sunucusunda test edildi; testte üretim HTTPS açıcı bu adrese yönlendirildi. Streamlit dosya yükleme değerleri AppTest ile verildi. Canlı GitHub Release indirmesi, gerçek tarayıcı yüklemesi ve Streamlit Cloud yayını yapılmadı. Ayrıntılar VALIDATION.json içinde.

Bağımlılıklar kayıtlı modele uyumludur; özellikle scikit-learn 1.6.1 korunur. Uygulama taşıyıcı eleman araştırma prototipidir; tek başına bina kullanım güvenliği kararı vermez.
