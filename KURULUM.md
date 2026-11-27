# Baştan sona kurulum

Bu sürümün kurulumu iki dosya türünü ayrı yerlere yükleyerek yapılır. Kodlar küçük; model yaklaşık 168 MB. Eğitilmiş model değiştirilmedi.

## 1. Küçük uygulama kodlarını GitHub'a yükle

1. İndirdiğin **CE491_Streamlit_Test.zip** dosyasına Windows'ta sağ tıkla → **Tümünü ayıkla**.
2. Açılan klasörde `app.py` dosyasını gördüğün yere gir.
3. GitHub'da uygulama deponu aç. **Add file → Upload files** seç.
4. Ayıkladığın klasörün **içindekileri** sürükle. ZIP'in kendisini yükleme. `.streamlit` ve `tests` klasörlerini de içerikleriyle yükle.
5. **Commit changes** ile kaydet.
6. GitHub dosya listesinde `app.py`, `requirements.txt`, `model_service.py`, `evaluation.py`, `ce491_yol1.py` ve `trusted_models.json` görünmeli. `.streamlit/config.toml` kendi alt klasöründe bulunmalı.

Mevcut uygulamayı güncelliyorsan yalnız app.py'yi değiştirme; küçük paketteki dosyaları birlikte güncelle. Eski büyük model dosyalarını bu adımda yeniden yükleme. Eski deponda başka uygulamalar varsa onları silmen gerekmez; Streamlit'in hangi app.py'yi açtığını 4. adımda doğru seç.

## 2. Eğitilmiş modeli Releases bölümüne bir kez yükle

Burada kullanılacak dosya **CE491_Yol1_Egitilmis_Model.zip**. Yaklaşık 168 MB olan özgün modeldir. `CE491_Yol1_Sonuclar...zip` sonuç arşivi veya küçük uygulama kodu ZIP'i değildir.

1. GitHub deponun ana sayfasında sağdaki **Releases** bölümünü aç. Görünmüyorsa deponun adresinin sonuna `/releases` ekleyerek git.
2. **Create a new release** veya **Draft a new release** seç.
3. **Choose a tag** alanına `model-v1` yaz; yeni etiket oluştur seçeneğini seç. Target: `main` (kullandığın ana dal).
4. **Release title** alanına `CE491 egitilmis model` yaz.
5. Dosya ekleme alanına **CE491_Yol1_Egitilmis_Model.zip** dosyasını sürükle. ZIP'i açma; parçalara ayırma.
6. Dosya yüklenmesinin tamamlanmasını bekle ve **Publish release** seç. Taslak olarak kalırsa uygulama erişemez.
7. Açılan Release sayfasındaki **Assets** altında kendi yüklediğin `CE491_Yol1_Egitilmis_Model.zip` dosyasını bul. Ona sağ tıkla → **Bağlantı adresini kopyala**.

**Source code (zip)** veya **Source code (tar.gz)** bağlantılarını kopyalama; bunlar eğitilmiş model değildir.

Bu yöntemde model bağlantısı giriş yapmadan indirilebilir olmalıdır. Herkese açık bir depodaki Release dosyası başkaları tarafından da indirilebilir. Özel depo dosyaları için bu sürüm GitHub token'ı kullanmaz; deponun görünürlüğünü habersiz değiştirme. Alternatif olarak erişimi uygun, doğrudan bir HTTPS indirme adresi kullanabilirsin.

## 3. Streamlit'e model bağlantısını tanıt

Yeni uygulama oluştururken **Advanced settings → Secrets** alanını aç. Mevcut uygulamada **Manage app → Settings → Secrets** üzerinden aynı ayarı düzenle.

Aşağıdaki satırı ekle. Tırnakların arasına 2. adımda kopyaladığın **gerçek dosya bağlantısını** yapıştır:

```toml
MODEL_URL = "BURAYA_KOPYALADIGIN_MODEL_BAGLANTISI"
```

Bir GitHub Release dosyasının adres yapısı aşağıdaki gibi olur; BU SADECE ÖRNEKTİR:

```text
https://github.com/KULLANICI/DEPO/releases/download/model-v1/CE491_Yol1_Egitilmis_Model.zip
```

Kullanıcı adı, depo adı ve tag kopyaladığın gerçek adreste zaten bulunur. Örnek bağlantıyı aynen kullanma. **Save** ile kaydet. Secrets bilgisini GitHub kaynak dosyalarına koyman gerekmez; `.streamlit/secrets.toml.example` yalnızca örnektir.

## 4. Streamlit'i başlat

- Repository: dosyaları yüklediğin depo.
- Branch: `main` veya kullandığın dal.
- Main file path: dosyaları ana dizine koyduysan **app.py**. Alt klasöre koyduysan o klasörün gerçek app.py yolunu seç.
- Advanced settings → Python: **3.12**.
- Deploy seç. Mevcut uygulamayı güncelliyorsan kodun alınmasını bekle; gerekirse Manage app üzerinden yeniden başlat.

İlk açılışta model indirilir ve doğrulanır. Bu aşama tamamlanınca solda **Eğitilmiş model hazır** görünür. Fotoğraf yükle, istersen genişliği yaz, analiz düğmesine bas. Sonraki fotoğraf için sayfayı yenileme; **Yeni fotoğraf / analizi temizle** kullan.

Ana ekrandaki ikinci seçenek **Model performans testi**. Burada gerçek sınıfları içeren Excel/CSV ve fotoğraflarla yeni test yapabilir veya modelin kayıtlı test raporunu açabilirsin.

## Sorun olursa

| Görünen durum | Kontrol |
| --- | --- |
| GitHub büyük dosyayı almıyor | Büyük model ZIP'i normal Upload files alanına değil Releases'e gider. Küçük kod ZIP'i ayıklanarak yüklenir. |
| Streamlit app.py bulamıyor | GitHub'da gerçek app.py var mı? Yalnız ZIP yüklediysen içindeki kodları ayıklayıp yükle. |
| Model bağlantısı henüz ayarlanmamış | Secrets içine MODEL_URL satırını ekle ve kaydet. |
| HTTP 404 veya 403 | Release yayınlanmış mı? Model dosyası Assets altında mı? Bağlantı giriş yapmadan indiriliyor mu? |
| ZIP yerine web/giriş sayfası | Depo veya Release sayfasını değil model dosyasının bağlantısını kopyala. |
| Dosya boyutu / SHA-256 eşleşmiyor | Özgün CE491_Yol1_Egitilmis_Model.zip dosyasını seç. Model ZIP'ini açıp yeniden ZIP'leme. |
| Model indirmesi yarıda kaldı | Bağlantıyı kontrol edip uygulamayı yeniden çalıştır. Yarım indirme model olarak kullanılmaz. |

## Yerelde çalıştırma

İstersen özgün **CE491_Yol1_Egitilmis_Model.zip** dosyasını `app.py` yanına koy. MODEL_URL ayarlanmamışsa uygulama yerel dosyayı otomatik açar. Python 3.12 ile:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Başka klasördeki yerel model için MODEL_PATH ortam değişkeni veya Streamlit Secrets ayarı kullanılabilir.

## Kaynaklar

- [GitHub dosya boyutu ve Releases açıklaması](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
- [GitHub Release oluşturma](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)
- [Streamlit Secrets ayarları](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
