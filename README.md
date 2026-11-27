# CE491 — Streamlit fotoğraf analizi ve doğruluk testi

Bu uygulama, gönderdiğin **CE491_Yol1_Egitilmis_Model.zip** paketi için hazırlanmıştır. Model ZIP'i yaklaşık **167,7 MB**. Fotoğrafları, `feature_cache`, `pretrained_backbones`, `on_kontrol`, `run_...` klasörlerini veya `son_egitim.json` dosyasını ayrıca taşıman gerekmez. ZIP içinde gereken model ağırlıkları, sınıflandırıcı ve test raporları zaten vardır.

## Son gönderilen sonuç arşivi

`CE491_Yol1_Sonuclar-20261127T122032Z-1-001.zip` dosyası yaklaşık 513 MB büyüklüğünde bir **sonuç klasörü arşividir**. İçindeki 167,7 MB model ZIP'inin SHA-256 özeti önceki gönderdiğin model ZIP'iyle aynıdır; ayrıca açılmış `model_package` içindeki 39 dosya da model ZIP'indeki karşılıklarıyla eşleşmiştir. Bu arşiv daha yüksek doğruluklu başka bir model içermemektedir. Test sonucu yine 62/76 = %81,58'dir.

Streamlit'te yüklenecek dosyaya ulaşmak için büyük arşivi bilgisayarında çıkart ve şu yolu aç:

`CE491_Yol1_Sonuclar/run_20261127_121127_d5861f/CE491_Yol1_Egitilmis_Model.zip`

Bu **iç ZIP'i açmadan** uygulamaya yükle. 513 MB dış arşivi veya tek tek klasörleri yükleme. Uygulamanın model ve genişlik değerlendirme davranışı aynen korunmuştur; bu güncelleme doğru dosyayı seçme açıklamalarını ekler.

## GitHub ve Streamlit kurulumu

1. Bu kod paketini bilgisayarında bir klasöre çıkart.
2. GitHub'da yeni bir depo oluştur. **Add file → Upload files** ile çıkarılan klasörün içindeki dosyaları yükle. `app.py` ve `requirements.txt` deponun ana dizininde yan yana olmalı. Kod ZIP'ini tek dosya halinde yükleme.
3. `app.py`, `model_service.py`, `evaluation.py`, `ce491_yol1.py`, `trusted_models.json` ve `requirements.txt` zorunludur. `.streamlit/config.toml` klasörünü de yükle. GitHub yükleme ekranında gizli klasör görünmezse **Add file → Create new file** ile `.streamlit/config.toml` adlı dosyayı oluşturup içeriğini kopyalayabilirsin.
4. [Streamlit Community Cloud](https://share.streamlit.io/) üzerinden **Create app** seç. Repository: yeni depon; Branch: `main`; Main file path: **`app.py`**.
5. **Advanced settings → Python version: 3.12** seç. Bu paket Python 3.12 ile test edildi. Secrets, Supabase veya API anahtarı gerekmez.
6. Uygulama açılınca soldaki **Eğitilmiş model ZIP’i** alanına, Colab'dan indirdiğin **CE491_Yol1_Egitilmis_Model.zip** dosyasını yükle. Model ZIP'ini GitHub'a koyman gerekmez.

Model yükleme sınırı 250 MB, fotoğraf başına sınır 30 MB olarak ayarlandı. Uygulama açık oturumda modelini hatırlar. Tam sayfa yenilemesi, bağlantının kopması veya sunucunun yeniden başlaması sonrasında model dosyasını tekrar yüklemen gerekebilir; bu bir yeniden eğitim işlemi değildir.

Kurulum kaynakları: [Streamlit dağıtım](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [bağımlılıklar](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [dosya yükleme](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader).

## 1 · Fotoğraf analizi

Fotoğrafı seç. Çatlak genişliğini biliyorsan mm cinsinden yaz (`0,3` ve `0.3` kabul edilir); bilmiyorsan boş bırak. **Fotoğrafı analiz et** düğmesine bas. Başka bir fotoğrafı seçip aynı düğmeye tekrar basabilirsin; sayfayı yenilemek gerekmez.

İki ayrı sonuç vardır:

- **Fotoğraf modelinin tahmini:** Eğitilmiş modelin değiştirilmemiş O–A–B–C–D veya değerlendirme dışı tahmini.
- **Genişlik destekli sonuç:** Paylaştığın Tablo 2.1'deki genişlik eşiklerini kullanan ayrı prototip kuralı. Model yeniden eğitilmez ve genişlik, yalnızca fotoğrafla eğitilmiş sınıflandırıcının girdisiymiş gibi sunulmaz.

| Girilen beton çatlağı genişliği | Destek kuralı |
| --- | --- |
| Boş | Fotoğraf tahmini korunur. |
| 0 mm | Diğer hasarları dışlamaz; fotoğraf tahmini korunur. |
| 0 < w ≤ 0,5 mm | Genişlikten gelen alt sınır A. |
| 0,5 < w ≤ 3,0 mm | Genişlikten gelen alt sınır B. |
| w > 3,0 mm | Genişlikten gelen alt sınır C. |

Fotoğraf modelinin daha ağır sınıfı düşürülmez. Örneğin ham tahmin A, ölçüm 6 mm ise destekli sonuç C olur; ham tahmin D ise D korunur. Genişlik tek başına D üretmez. Sıva/değerlendirme dışı veya çelişkili hasar tipi tahminlerinde genişlikle sınıf değiştirilmez. Bu bir proje destek kuralıdır; yönetmeliğin bütün basınç hasarı ölçütlerini veya bina değerlendirmesini uygulamaz.

Hasar tipleri yardımcı modelin tahminleridir. Üye modellerin oy oranı bir doğruluk/güven olasılığı değildir. Özgün modelin inceleme önerisi varsa gösterilir; ham sınıf tahmini de görünür kalır.

İstersen **Bu fotoğrafı doğruluk testine ekle** bölümünden gerçek sınıfını seçip test listesine ekleyebilirsin. Gerçek sınıfı modelin sonucuna bakarak belirleme; mühendis etiketini kullan.

## 2 · Doğruluk testi

### Paketin hazır test raporu

Yeni fotoğraf veya Excel yüklemeden, model ZIP'indeki ayrılmış test grubunu gösterir. Tahmin CSV'si üzerinden oranlar yeniden hesaplanır:

- **76 test fotoğrafı, 62 doğru tahmin: %81,58 ham model doğruluğu.**
- Macro-F1: **0,765**. Testte O, A, B, C, D ve değerlendirme dışı sınıfları birlikte vardır.
- Yalnız gerçek etiketi O–A–B–C–D olan 63 fotoğrafta 49 doğru: **%77,78**.
- Aynı görüntü kopyalarına toplam 1 ağırlık verildiğinde: **%82,64**; farklı görüntü içeriği 72.
- Özgün paketin sonuç vermeme filtresi uygulanınca 61 kayda sınıf verilmiş; bu 61 kayıt içindeki doğruluk **%80,33**. Bu koşullu oran, bütün fotoğraflar için doğruluk değildir.

Bunlar belirli test grubunun sonuçlarıdır. O sınıfında yalnızca 3 test örneği vardır. Bina kimlikleri bulunmadığından farklı binalardaki başarı doğrulanmış değildir.

Paketin veri havuzunda 512 etiketli kayıt vardır: 360 eğitim, 76 doğrulama ve 76 test. Toplam 476 farklı görüntü içeriği vardır. Aynı görüntüye farklı sınıflar verilen 9 grup raporlanmıştır. Yardımcı **kabuk dökülmesi** modeli, eğitim grubunda yalnızca 1 olumlu örnek bulunduğu için eğitilmemiştir; bu bilgi arayüzde de gösterilir.

### Yeni test yap

1. Sayfadaki CSV şablonunu indir; Excel ile açıp doldurabilir, `.xlsx` olarak da kaydedebilirsin.
2. Zorunlu sütunlar: `foto_id`, `hasar_sinifi`. İsteğe bağlı: `catlak_genisligi_mm`.
3. Sınıflar: `O` (harf), `A`, `B`, `C`, `D`, `SIVA_CATLAGI`. `0` yazılmışsa O olarak okunur.
4. Fotoğraf adını uzantısıyla birebir yaz. `.jpg` ve `.jpeg` farklı dosya adlarıdır. Sınıfı boş kayıtlar test edilmez. Sayısal genişliği bilinmeyen alanı boş bırak.
5. Excel/CSV ve fotoğrafları ayrı alanlara yükle. Fotoğraflar birlikte seçilir; ZIP gerekmez. Bir seferde en fazla 200 fotoğraf ve toplam 400 MB.
6. **Yeni testi çalıştır** düğmesine bas. Başarı oranları, sınıf bazında sonuçlar, karışıklık matrisi ve indirilebilir CSV oluşur.

Her yeni toplu test önceki toplu test listesinin yerini alır. Önceki sonucu saklamak için CSV'yi indir. Tek tek eklediğin testler ayrı listede tutulur.

Yeni testte varsayılan başarı hesabı, modelin eski veri setinde aynı görüntü içeriği bulunmayan kayıtları kullanır. Yeniden adlandırılmış aynı fotoğraf da tanınır. Farklı adlı kopyalar analiz edilir ve listede tutulur; ek ağırlıklı oran kopyaların sayısal etkisini gösterir. Eşleşmeyen/bozuk dosyalar ayrıca listelenir ve başarı hesabına alınmaz.

Bu kontrol benzer fotoğrafları veya aynı binanın farklı çekimlerini kesin olarak ayıramaz. Bağımsız test için eğitim/model seçimi sırasında kullanılmayan, mümkünse farklı binalara ait fotoğrafları seç.

## Yerel çalıştırma ve geliştirme

Linux, Python 3.12 ve CPU için:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Sürümler modelin kaydedildiği bağımlılıklarla eşleştirilmiştir; özellikle scikit-learn 1.6.1 korunmalıdır. [scikit-learn model saklama belgesi](https://scikit-learn.org/stable/model_persistence.html).

```bash
python -m unittest discover -s tests -v
```

Gerçek modelle entegrasyon testlerini de çalıştırmak için `CE491_TEST_MODEL_ZIP` ortam değişkenine kendi model ZIP'inin tam yolunu ver. Model ağırlıkları kod deposuna dahil değildir.

Uygulama yüklenen ZIP içindeki Python dosyasını çalıştırmaz; depodaki incelenmiş `ce491_yol1.py` dosyasını kullanır. Pickle/joblib yüklemeden önce paket özeti `trusted_models.json` ile eşleşir. Başka bir eğitim paketine geçilecekse yalnız deponun sahibi, kendi güvendiği paketin SHA-256 özetini bu listeye eklemeli ve format/sürüm uyumunu doğrulamalıdır. Bu sürüm `1.2.0/image_only` içindir.

Bu uygulama taşıyıcı eleman araştırma prototipidir; resmi bina hasar sınıflandırması veya kullanım güvenliği kararı vermez. Gerçek Streamlit Community Cloud dağıtımı bu çalışma sırasında yapılmamıştır; kontrol sonuçları `VALIDATION.json` dosyasındadır.
