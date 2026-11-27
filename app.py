from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from model_service import (ModelEngine, TYPE_NAMES, display_grade, input_fingerprint,
                           load_application_model, json_ready_result, parse_optional_width, read_reports)
from evaluation import (batch_evaluate, csv_bytes, manifest_lookup, match_photos,
                        metrics_table, read_labels, record_with_truth)
import ce491_yol1 as core

st.set_page_config(page_title='CE491 | Damage AI', page_icon='🏗️', layout='centered',
                   initial_sidebar_state='expanded')
st.markdown('''<style>
.block-container {max-width: 850px; padding-top: 3rem;}
div[data-testid="stMetric"] {background: var(--secondary-background-color); padding: 14px 18px; border-radius: 10px;}
</style>''', unsafe_allow_html=True)


@st.cache_resource(max_entries=1, show_spinner=False)
def get_engine(model_root):
    return ModelEngine(model_root)


@st.cache_data(max_entries=2, show_spinner=False)
def get_reports(model_root):
    return read_reports(model_root)


@st.cache_resource(max_entries=1, show_spinner=False)
def automatic_model(model_url='', model_path=''):
    root,digest=load_application_model(model_url=model_url, model_path=model_path)
    return {'root':str(root),'digest':digest}


def server_setting(name):
    value = os.environ.get(name, '').strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, '')).strip()
    except (StreamlitSecretNotFoundError, FileNotFoundError):
        return ''


def sidebar(active):
    with st.sidebar:
        st.subheader('CE491 · Yol 1')
        if active:
            st.success('Eğitilmiş model hazır')
        st.write('Fotoğrafını yükle, ölçtüysen çatlak genişliğini ekle ve analiz et.')
        st.write('Doğruluğu ölçmek için ana ekrandan Model performans testi seçeneğine geç.')
        st.divider()
        st.caption('Genişlik girilirse ek destek kuralı uygulanır. Fotoğraf modelinin ham tahmini ayrıca gösterilir.')
        st.caption('Araştırma prototipi; bina kullanım güvenliği kararı üretmez.')


def metric_block(frame, prefix=''):
    result = metrics_table(frame)
    if result is None:
        st.info('Bu grupta ölçülebilecek etiketli sonuç yok.')
        return
    c1, c2, c3 = st.columns(3)
    c1.metric('Ham model doğruluğu', f"%{result['accuracy']*100:.2f}")
    c2.metric('Doğru / değerlendirilen', f"{result['correct']} / {result['count']}")
    c3.metric('Macro-F1', f"{result['macro_f1']:.3f}")
    st.caption('Doğruluk = doğru tahmin / sınıfı bilinen değerlendirilen fotoğraf. '
               'Macro-F1 bu grupta görülen gerçek/tahmin sınıfları üzerinden hesaplanır.')
    if 'genislik_destekli_tahmin' in frame:
        width_result = metrics_table(frame, 'genislik_destekli_tahmin')
        measured = int(frame.catlak_genisligi_mm.notna().sum())
        st.write(f"**Genişlik destekli akış:** %{width_result['accuracy']*100:.2f} "
                 f"({width_result['correct']}/{width_result['count']}). Genişlik girilmiş kayıt: {measured}.")
        st.caption('Genişlik boşsa veya kural uygulanamıyorsa fotoğraf tahmini korunur. '
                   'Bu oran, ana fotoğraf modelinin doğruluğundan ayrı bir sonuçtur.')
    if 'unique_images' in result:
        st.write(f"Farklı görüntü içeriği: **{result['unique_images']}** · "
                 f"Kopyalara toplam 1 ağırlık verildiğinde doğruluk: **%{result['unique_weighted_accuracy']*100:.2f}**")
        if result['conflicting_label_groups']:
            st.warning(f"{result['conflicting_label_groups']} aynı görüntü grubunda farklı gerçek sınıflar var; etiketleri kontrol et.")
    structural = frame[frame.gercek.ne(core.REJECT)]
    if len(structural) and len(structural) != len(frame):
        score = metrics_table(structural)
        st.caption(f"Yalnız O–A–B–C–D gerçek etiketli fotoğraflar: {score['correct']}/{len(structural)} "
                   f"doğru, %{100*score['accuracy']:.2f}. Sıva/değerlendirme dışı örnekler bu alt oranda yoktur.")
    with st.expander('Sınıf bazında sonuçlar ve karışıklık matrisi', expanded=True):
        st.dataframe(result['per_class'].rename(columns={'precision':'Kesinlik', 'recall':'Duyarlılık',
                                                       'f1-score':'F1', 'support':'Gerçek örnek sayısı'}), width='stretch')
        st.caption('Satırlar gerçek sınıf, sütunlar model tahmini. Köşegendeki sayılar doğru tahminlerdir.')
        st.dataframe(result['confusion_matrix'].style.background_gradient(cmap='Blues', axis=None), width='stretch')
        st.download_button('Karışıklık matrisini indir',
                           csv_bytes(result['confusion_matrix'].rename_axis('gercek').reset_index()),
                           file_name='karisiklik_matrisi.csv', mime='text/csv', key=prefix+'matrix_download')


def show_analysis(result, reports):
    c1, c2 = st.columns([1, 1])
    with c1:
        st.image(result['preview'], caption=result['foto_id'], width='stretch')
    with c2:
        st.metric('Fotoğraf modelinin tahmini', display_grade(result['ham_tahmin']))
        if result['genislik_kurali_acik'] and result['catlak_genisligi_mm'] is not None:
            st.metric('Genişlik destekli sonuç', display_grade(result['genislik_destekli_tahmin']))
            st.caption(result['genislik_aciklamasi'])
        else:
            st.caption('Genişlik ile ek değerlendirme yapılmadı.')
        types = [TYPE_NAMES.get(x, x) for x in result['hasar_tipleri']]
        st.write('**Tahmin edilen hasar tipleri:** ' + (', '.join(types) if types else 'Belirgin bir tip seçilemedi.'))
        if result['orijinal_uygulama_durumu'] == 'muhendis_incelemesi_gerekli':
            st.warning('Hasar tipi tahminleri uygunluk/çelişki kontrolü gerektiriyor. Ham sınıf tahmini yukarıda korunmuştur.')
        elif result['ham_tahmin'] == core.REJECT:
            st.info('Model bu fotoğrafı O–A–B–C–D dışında değerlendirdi. Bu sonuç malzeme türünün kesin teşhisi değildir.')
        st.download_button('Bu analiz sonucunu indir',
                           json.dumps(json_ready_result(result), ensure_ascii=False, indent=2),
                           file_name='CE491_analiz.json', mime='application/json', key='analysis_download')
    with st.expander('Modelin teknik çıktısı'):
        st.write(f"Üye modellerin oy birliği: %{100*result['uye_oy_orani']:.1f}. Bu değer doğruluk olasılığı değildir.")
        st.json(json_ready_result(result))
    with st.expander('Bu fotoğrafı doğruluk testine ekle'):
        st.caption('Gerçek sınıfı senin/mühendisin bağımsız etiketlemesi gerekir. Model tahmini gerçek etiket yerine kullanılmaz.')
        truth = st.selectbox('Gerçek hasar sınıfı', core.GRADES+[core.REJECT], index=None,
                            placeholder='Gerçek sınıfı seç', format_func=display_grade, key='manual_truth')
        if st.button('Test listesine ekle', disabled=truth is None, key='add_to_test'):
            record = record_with_truth(result, truth, manifest_lookup(reports['data_manifest']))
            records = st.session_state.setdefault('manual_records', [])
            # Same named image is updated on repeated clicks; different filenames are retained.
            records[:] = [r for r in records if not (r['foto_id']==record['foto_id'] and r['image_hash']==record['image_hash'])]
            records.append(record)
            st.success('İkinci sayfadaki Yeni test sonuçları listesine eklendi.')


def analysis_page(active, reports):
    st.button('Yeni fotoğraf / analizi temizle',key='reset_analysis',on_click=reset_analysis)
    generation=st.session_state.get('photo_generation',0)
    photo = st.file_uploader('Eleman fotoğrafı', type=['jpg','jpeg','png','webp','bmp','tif','tiff'],
                             key=f'analysis_photo_{generation}', max_upload_size=30)
    st.subheader('Çatlak genişliği (opsiyonel)')
    width_text = st.text_input('Çatlak genişliği (mm)', placeholder='Ölçtüysen yaz: örneğin 0,3',key='width_text')
    st.caption('Ölçmediysen boş bırak. Beton çatlağının genişliğini mm cinsinden gir; sıva çatlağı için kullanma.')
    use_width=True
    width, valid = None, True
    try:
        width = parse_optional_width(width_text)
    except ValueError as exc:
        st.error(str(exc)); valid = False
    data = photo.getvalue() if photo is not None else None
    fingerprint = input_fingerprint(active['digest'], data, width, use_width, photo.name) if active and data and valid else None
    if st.button('Fotoğrafı analiz et', type='primary', disabled=not active or not data or not valid,
                 key='analyze',width='stretch'):
        try:
            with st.spinner('Fotoğraf analiz ediliyor…'):
                engine = get_engine(active['root'])
                result = engine.predict_bytes(data, photo.name, width, use_width)
            st.session_state['last_analysis'] = {'fingerprint': fingerprint, 'result': result}
            st.session_state.pop('manual_truth', None)
        except Exception as exc:
            st.session_state.pop('last_analysis', None)
            st.error('Fotoğraf analiz edilemedi: '+str(exc))
    previous = st.session_state.get('last_analysis', {})
    if fingerprint and previous.get('fingerprint') == fingerprint:
        show_analysis(previous['result'], reports)
    elif data:
        st.caption('Seçili fotoğraf ve ölçüm için Fotoğrafı analiz et düğmesine bas.')


def reset_analysis():
    st.session_state['photo_generation']=st.session_state.get('photo_generation',0)+1
    for key in ('last_analysis','width_text','manual_truth'):
        st.session_state.pop(key,None)


def stored_report(reports):
    st.subheader('Eğitim paketinin ayrılmış test grubu')
    predictions = reports['test_predictions'].copy()
    if predictions.empty:
        st.info('Pakette test tahminleri bulunamadı. Aşağıdan yeni test yapabilirsin.'); return
    manifest = reports['data_manifest']
    if not manifest.empty:
        predictions = predictions.merge(manifest[['foto_id','image_hash']], on='foto_id', how='left', validate='one_to_one')
    metric_block(predictions, 'stored_')
    st.caption('Bu sonuç pakette kayıtlı testten yeniden hesaplandı; yeni bir test çalıştırılmadı. '
               'Bina kimlikleri bulunmadığından farklı binalardaki başarı kanıtlanmış değildir.')
    original = reports.get('test_deployment_metrics', {})
    if original:
        with st.expander('Paketteki özgün sonuç verme filtresi'):
            st.write(f"{original['count']} kaydın {original['graded_count']} tanesine O–A–B–C–D verilmiş; "
                     f"{original['abstained_count']} kayıtta sınıf verilmemiş. "
                     f"Sınıf verilenler içindeki doğruluk %{100*original['accuracy_among_graded']:.2f}.")
            st.caption('Bu koşullu oran, yukarıdaki tüm fotoğrafları içeren ham model doğruluğuyla aynı ölçüt değildir. '
                       'Uygulama fotoğraf analizinde ham tahmini ayrıca gösterir.')
    with st.expander('Model ve veri bilgileri'):
        st.dataframe(reports['class_counts'], hide_index=True, width='stretch')
        info = reports.get('type_training', {})
        st.write('Öğrenilmiş hasar tipleri: '+', '.join(TYPE_NAMES.get(x,x) for x in info.get('trained_labels', [])))
        for name, reason in info.get('skipped', {}).items():
            st.warning(f"{TYPE_NAMES.get(name,name)} için yardımcı model eğitilmemiş: "
                       f"eğitim grubunda {reason['positive']} olumlu, {reason['negative']} olumsuz örnek.")
        for note in reports.get('data_audit', {}).get('warnings', []):
            st.write('• '+note)
    st.download_button('Paketin test tahminlerini indir', csv_bytes(predictions), 'modelin_test_tahminleri.csv',
                       'text/csv', key='stored_predictions_download')


def upload_new_test(active, reports):
    st.subheader('Yeni fotoğraflarla doğruluğu ölç')
    st.write('Sınıfları bilinen fotoğrafları ve dosya adlarıyla eşleşen Excel/CSV tablosunu yükle. '
             'Fotoğrafları birlikte seçebilirsin; fotoğraf ZIP’i gerekmez.')
    template = pd.DataFrame({'foto_id':['foto_001.jpg','foto_002.jpeg','foto_003.jpg'],
                             'hasar_sinifi':['A','D','SIVA_CATLAGI'], 'catlak_genisligi_mm':['0,3','','']})
    st.download_button('Test tablosu şablonunu indir', csv_bytes(template), 'CE491_test_sablonu.csv', 'text/csv', key='template')
    c1,c2=st.columns(2)
    with c1:
        table = st.file_uploader('Gerçek sınıfları içeren Excel / CSV', type=['xlsx','csv'], key='test_table', max_upload_size=10)
    with c2:
        photos = st.file_uploader('Test fotoğrafları (birden fazla seçilebilir)',
                                  type=['jpg','jpeg','png','webp','bmp','tif','tiff'],
                                  accept_multiple_files=True, key='test_photos', max_upload_size=30)
    use_width = st.checkbox('Tablodaki genişliklerle desteklenen sonucu da ölç', value=True, key='test_width')
    st.caption('Zorunlu sütunlar: foto_id, hasar_sinifi. İsteğe bağlı: catlak_genisligi_mm. '
               'Boş genişlikler doldurulmaz. Fotoğraf adındaki .jpg/.jpeg uzantısı gerçek dosyayla eşleşmeli.')
    if st.button('Yeni testi çalıştır', type='primary', disabled=not active or table is None or not photos, key='run_batch'):
        try:
            if len(photos)>200 or sum(x.size for x in photos)>400*1024**2:
                raise ValueError('Bir seferde en fazla 200 fotoğraf ve toplam 400 MB yükle. Küçük, bağımsız bir test grubu seç.')
            labels, label_errors = read_labels(table.getvalue(), table.name)
            if not label_errors.empty:
                st.error('Tablodaki bu kayıtları düzelt; test henüz başlatılmadı.')
                st.dataframe(label_errors, hide_index=True, width='stretch')
                return
            matched, match_errors = match_photos(labels, photos)
            if not matched:
                st.error('Etiketlerle eşleşen fotoğraf yok. Dosya adlarını kontrol et.')
                st.dataframe(match_errors, hide_index=True); return
            progress = st.progress(0.0, text='Test fotoğrafları analiz ediliyor…')
            with st.spinner('Model hazırlanıyor ve test yürütülüyor…'):
                engine = get_engine(active['root'])
                results, errors = batch_evaluate(engine, matched, manifest_lookup(reports['data_manifest']),
                                                  use_width, progress.progress)
            st.session_state['batch_records'] = results.to_dict('records')
            st.session_state['batch_errors'] = pd.concat([match_errors, errors], ignore_index=True).to_dict('records')
            st.session_state['batch_requested'] = len(labels)
            st.success(f'Test tamamlandı: {len(results)} fotoğraf analiz edildi.')
        except Exception as exc:
            st.error('Test başlatılamadı: '+str(exc))


def new_results():
    manual = st.session_state.get('manual_records', [])
    batch = st.session_state.get('batch_records', [])
    errors = pd.DataFrame(st.session_state.get('batch_errors', []))
    if not manual and not batch and errors.empty:
        return
    st.subheader('Yeni test sonuçları')
    source = st.radio('Sonuç listesi', ['Toplu test', 'Tek tek eklediklerim'],
                      index=0 if batch else 1, horizontal=True, key='result_source')
    frame = pd.DataFrame(batch if source == 'Toplu test' else manual)
    if source == 'Toplu test' and not errors.empty:
        st.warning(f'{len(errors)} kayıt eşleşmedi veya analiz edilemedi. Başarı oranının paydasına alınmadı; aşağıda listelendi.')
        st.dataframe(errors, hide_index=True, width='stretch')
        st.download_button('Hatalı / eksik kayıtları indir', csv_bytes(errors), 'test_hatalari.csv', 'text/csv', key='test_errors')
    if frame.empty:
        st.info('Bu listede henüz analiz edilmiş kayıt yok.'); return
    st.write(f'Bu listede **{len(frame)}** kayıt var.')
    counts = frame.onceki_veri_grubu.value_counts().rename_axis('Önceki veri grubu').reset_index(name='Fotoğraf sayısı')
    st.dataframe(counts, hide_index=True)
    scope = st.radio('Başarı hesabına alınacak fotoğraflar',
                     ['Yalnız önceki veri setinde bulunmayan görüntüler', 'Tüm kayıtlar (bağımsız test olmayabilir)'], key='evaluation_scope')
    chosen = frame[frame.onceki_veri_grubu.eq('yeni')] if scope.startswith('Yalnız') else frame
    if not scope.startswith('Yalnız'):
        st.warning('Eğitim veya model seçimi sırasında görülmüş fotoğraflar varsa bu oran bağımsız doğruluk değildir.')
    st.caption('Kontrol aynı RGB piksellerini tanır. Kırpılmış, yeniden sıkıştırılmış veya aynı binanın farklı açıdan '
               'çekilmiş görüntülerini kesin olarak ayıramaz. Yeni testi mümkünse farklı binalardan oluştur.')
    metric_block(chosen, 'new_')
    st.dataframe(frame.drop(columns=['hasar_tipleri'], errors='ignore'), hide_index=True, width='stretch')
    st.download_button('Bütün test sonuçlarını indir', csv_bytes(frame), 'CE491_test_sonuclari.csv', 'text/csv', key='new_predictions')
    if st.button('Bu test listesini temizle', key='clear_results'):
        if source == 'Toplu test':
            st.session_state.pop('batch_records', None); st.session_state.pop('batch_errors', None)
        else:
            st.session_state.pop('manual_records', None)
        st.rerun()


def main():
    st.title('CE491 | Damage AI')
    st.caption('Eğitilmiş model ile fotoğraf analizi ve doğruluk ölçümü')
    page=st.radio('İşlem seç',['Tekil fotoğraf analizi','Model performans testi'],horizontal=True,key='operation')
    active,error=None,None
    try:
        with st.spinner('Eğitilmiş model hazırlanıyor… İlk açılışta model indirilir.'):
            active=automatic_model(server_setting('MODEL_URL'), server_setting('MODEL_PATH'))
    except Exception as exc:
        error=str(exc)
    sidebar(active)
    if error:
        st.error(error)
        with st.expander('Kurulumu yapan kişi için model bağlantısı ayarı'):
            st.write('GitHub → Releases → Create a new release bölümüne özgün eğitilmiş model ZIP’ini '
                     'ekle ve release’i yayınla. Assets altındaki model dosyasına sağ tıklayıp '
                     'bağlantıyı kopyala. Streamlit uygulama ayarlarındaki Secrets alanına aşağıdaki '
                     'satırı, kopyaladığın bağlantıyla ekle.')
            st.code('MODEL_URL = "BURAYA_MODEL_DOSYASININ_INDIRME_BAGLANTISI"', language='toml')
            st.caption('Normal repo dosya yükleme alanına büyük model ZIP’ini yükleme. '
                       'Bağlantı ayarını yalnızca kurulumu yapan kişi bir kez yapar.')
    reports=get_reports(active['root']) if active else {}
    if page=='Tekil fotoğraf analizi':
        analysis_page(active, reports)
    else:
        section=st.radio('Test türü',['Yeni test yap','Kayıtlı test raporu'],horizontal=True,key='test_section')
        if section=='Kayıtlı test raporu':
            if active:
                stored_report(reports)
            else:
                st.info('Kayıtlı test raporu, model bağlantısı tamamlandığında burada açılır.')
        else:
            upload_new_test(active,reports)
            new_results()
    st.divider()
    st.caption('CE491 araştırma prototipi · Taşıyıcı eleman tahmini üretir; tek başına bina hasar sınıfı veya kullanım güvenliği kararı vermez.')


if __name__ == '__main__':
    main()
