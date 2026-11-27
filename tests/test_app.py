from pathlib import Path
import hashlib
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ce491_yol1 as core
from model_service import (ModelEngine, input_fingerprint, install_model, parse_optional_width,
                           read_reports, width_supported_grade, load_bundled_model,
                           load_application_model, load_remote_model, MODEL_SHA256)
from evaluation import (batch_evaluate, csv_bytes, manifest_lookup, match_photos, metrics_table,
                        read_labels, record_with_truth)


class Upload(io.BytesIO):
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name
        self.size = len(data)


def image_bytes(seed=1):
    image = Image.fromarray(np.random.default_rng(seed).integers(0, 256, (80, 120, 3), dtype=np.uint8))
    buffer = io.BytesIO(); image.save(buffer, format='JPEG')
    return buffer.getvalue()


class LogicTests(unittest.TestCase):
    def test_width_thresholds_and_no_downgrade(self):
        normal = {'types':['beton_catlagi'], 'status':'tahmin'}
        for width, expected in [(None,'O'), (0,'O'), (.3,'A'), (.5,'A'), (.5001,'B'), (3,'B'), (3.0001,'C'), (6,'C')]:
            self.assertEqual(width_supported_grade('O', width, normal)[0], expected)
        self.assertEqual(width_supported_grade('D', .3, normal)[0], 'D')
        self.assertEqual(width_supported_grade('A', 6, normal, False)[0], 'A')

    def test_width_does_not_override_plaster_or_conflicting_types(self):
        self.assertEqual(width_supported_grade(core.REJECT, 6, {})[0], core.REJECT)
        self.assertEqual(width_supported_grade('A', 6, {'types':['siva_catlagi']})[0], 'A')
        self.assertEqual(width_supported_grade('A', 6, {'status':'celiskili_tip_tahmini'})[0], 'A')

    def test_optional_width_is_not_zero_imputation(self):
        self.assertIsNone(parse_optional_width(''))
        self.assertIsNone(parse_optional_width(np.nan))
        self.assertEqual(parse_optional_width('0,3 mm'), .3)
        self.assertEqual(parse_optional_width('0'), 0)
        for text in ('-1', 'inf', 'nan', '<0,5', 'iki'):
            with self.assertRaises(ValueError): parse_optional_width(text)

    def test_filename_width_and_bytes_change_analysis_fingerprint(self):
        a=input_fingerprint('m', b'photo', None, True, '1.jpg')
        cases=[('m',b'other',None,True,'1.jpg'), ('m',b'photo',.3,True,'1.jpg'),
               ('m',b'photo',None,True,'2.jpg'), ('m',b'photo',None,False,'1.jpg')]
        for args in cases: self.assertNotEqual(a,input_fingerprint(*args))

    def test_csv_labels_and_matching_keep_duplicate_content(self):
        table='foto_id;hasar_sinifi;catlak_genisligi_mm\na.jpg;A;0,3\nb.jpeg;SIVA_CATLAGI;\nc.jpg;;\n'
        rows,errors=read_labels(table.encode(),'test.csv')
        self.assertTrue(errors.empty); self.assertEqual(len(rows),2)
        self.assertEqual(rows.iloc[0].catlak_genisligi_mm,.3)
        self.assertEqual(rows.iloc[1].gercek,core.REJECT)
        matched,errors=match_photos(rows,[Upload('a.jpg',b'same'),Upload('b.jpeg',b'same')])
        self.assertEqual(len(matched),2); self.assertTrue(errors.empty)

    def test_missing_and_ambiguous_images_are_reported(self):
        rows=pd.DataFrame([{'foto_id':'a.jpg'},{'foto_id':'c.jpg'}])
        matched,errors=match_photos(rows,[Upload('sub/a.jpg',b'a'),Upload('other/a.jpg',b'b')])
        self.assertFalse(matched); self.assertEqual(len(errors),2)

    def test_invalid_labels_and_duplicate_names_do_not_disappear(self):
        table='foto_id,hasar_sinifi\na.jpg,A\na.jpg,B\nb.jpg,Q\n'
        rows,errors=read_labels(table.encode(),'test.csv')
        self.assertEqual(len(errors),2)

    def test_accuracy_and_unique_weights(self):
        frame=pd.DataFrame({'gercek':['A','A','D'], 'ham_tahmin':['A','A','C'], 'image_hash':['a','a','b']})
        stats=metrics_table(frame)
        self.assertEqual(stats['correct'],2)
        self.assertAlmostEqual(stats['accuracy'],2/3)
        self.assertEqual(stats['unique_weighted_accuracy'],.5)
        self.assertEqual(stats['confusion_matrix'].loc['D','C'],1)

    def test_exact_seen_photo_identified_even_with_new_filename(self):
        manifest=pd.DataFrame({'image_hash':['hash'], 'split':['train']})
        record=record_with_truth({'foto_id':'renamed.jpg','image_hash':'hash','ham_tahmin':'A'},'A',manifest_lookup(manifest))
        self.assertEqual(record['onceki_veri_grubu'],'train')

    def test_unknown_pickle_zip_rejected_before_opening(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,'eşleşmiyor'):
                install_model(io.BytesIO(b'not even a zip'), registry={}, cache_dir=td)

    def test_csv_export_neutralizes_formula_filename(self):
        data=csv_bytes(pd.DataFrame({'foto_id':['=1+1.jpg'], 'accuracy':[.5]})).decode('utf-8-sig')
        self.assertIn("'=1+1.jpg",data)


class DownloadFailureTests(unittest.TestCase):
    def test_configuration_missing_is_actionable(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(FileNotFoundError, 'MODEL_URL'):
                load_application_model(app_root=td, cache_dir=td)

    def test_bad_urls_rejected_before_network(self):
        for url in ('http://example.com/model.zip', 'file:///model.zip',
                    'https://github.com/user/repo/releases/tag/v1',
                    'https://user:password@example.com/model.zip', ''):
            with patch('model_service.urllib.request.urlopen') as fetch:
                with self.assertRaises(ValueError): load_remote_model(url)
                fetch.assert_not_called()

    def test_http_failure_has_clear_message_without_url_secrets(self):
        with tempfile.TemporaryDirectory() as td:
            error=urllib.error.HTTPError('https://example.com/model.zip?token=secret',404,'not found',{},None)
            with patch('model_service.urllib.request.urlopen', side_effect=error):
                with self.assertRaisesRegex(RuntimeError,'HTTP 404') as caught:
                    load_remote_model('https://example.com/model.zip?token=secret',cache_dir=td)
                self.assertNotIn('secret',str(caught.exception))
            self.assertFalse(list(Path(td).glob('download_*.zip')))

    def test_timeout_does_not_leave_partial_archive(self):
        with tempfile.TemporaryDirectory() as td:
            with patch('model_service.urllib.request.urlopen', side_effect=TimeoutError):
                with self.assertRaisesRegex(RuntimeError,'ulaşılamadı'):
                    load_remote_model('https://example.com/model.zip',cache_dir=td)
            self.assertFalse(list(Path(td).glob('download_*.zip')))

    def test_html_wrong_size_and_incomplete_download_are_not_deserialized(self):
        cases=[({'Content-Type':'text/html'},'web/giriş'),
               ({'Content-Length':'3'},'boyutu'),
               ({},'yarıda')]
        for headers, message in cases:
            with self.subTest(headers=headers), tempfile.TemporaryDirectory() as td:
                response=io.BytesIO(b'bad');response.headers=headers
                with patch('model_service.urllib.request.urlopen',return_value=response), \
                     patch('model_service.install_model') as install:
                    with self.assertRaisesRegex(ValueError,message):
                        load_remote_model('https://example.com/model.zip',cache_dir=td)
                    install.assert_not_called()
                self.assertFalse(list(Path(td).glob('download_*.zip')))

    def test_missing_model_does_not_hide_photo_or_test_forms(self):
        from streamlit.testing.v1 import AppTest
        import streamlit as st
        st.cache_resource.clear()
        app=Path(__file__).resolve().parents[1]/'app.py'
        with patch.dict(os.environ,{'MODEL_PATH':'','MODEL_URL':''}), \
             patch('model_service.load_application_model',side_effect=FileNotFoundError('MODEL_URL eksik')):
            at=AppTest.from_file(str(app),default_timeout=45).run()
            self.assertFalse(at.exception)
            self.assertEqual(at.get('file_uploader')[0].proto.label,'Eleman fotoğrafı')
            self.assertTrue(at.button(key='analyze').disabled)
            self.assertEqual(at.text_input(key='width_text').value,'')
            at.radio(key='operation').set_value('Model performans testi').run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.get('file_uploader')),2)
            self.assertTrue(at.button(key='run_batch').disabled)
        st.cache_resource.clear()


MODEL_ARCHIVE = Path(os.environ.get('CE491_TEST_MODEL_ZIP',
    str(Path(__file__).resolve().parents[1]/'CE491_Yol1_Egitilmis_Model.zip')))


@unittest.skipUnless(MODEL_ARCHIVE.is_file(), 'Set CE491_TEST_MODEL_ZIP for real-model integration')
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.environment=patch.dict(os.environ,{'MODEL_PATH':str(MODEL_ARCHIVE),'MODEL_URL':''})
        cls.environment.start()
        cls.root,cls.digest=load_application_model(model_path=MODEL_ARCHIVE,cache_dir=cls.temp.name)
        cls.reports=read_reports(cls.root)
        cls.engine=ModelEngine(cls.root)

    @classmethod
    def tearDownClass(cls):
        del cls.engine
        cls.temp.cleanup()
        cls.environment.stop()

    def test_actual_report_recalculation(self):
        frame=self.reports['test_predictions'].merge(self.reports['data_manifest'][['foto_id','image_hash']],on='foto_id')
        score=metrics_table(frame)
        self.assertEqual(score['correct'],62); self.assertEqual(score['count'],76)
        self.assertAlmostEqual(score['accuracy'],self.reports['test_metrics']['accuracy'])
        self.assertAlmostEqual(score['unique_weighted_accuracy'],self.reports['test_unique_image_weighted_metrics']['accuracy'])

    def test_local_model_and_cache_match_original(self):
        self.assertEqual(self.digest,'d93e961480fa67ba9246a8ba170db4656e19c79eb916c617d3db2ee3c46313dc')
        root,digest=load_application_model(model_path=MODEL_ARCHIVE,cache_dir=self.temp.name)
        self.assertEqual(root,self.root);self.assertEqual(digest,self.digest)
        self.assertFalse(list(Path(self.temp.name).glob('bundled_*.zip')))

    def test_real_network_download_hash_verification_and_cache(self):
        """Use real HTTP streaming locally; production HTTPS opener is redirected only in this test."""
        calls=[]
        corrupt=[False]
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_GET(self):
                calls.append(self.path)
                self.send_response(200)
                self.send_header('Content-Type','application/zip')
                self.send_header('Content-Length',str(MODEL_ARCHIVE.stat().st_size))
                self.end_headers()
                with MODEL_ARCHIVE.open('rb') as source:
                    first=True
                    while block:=source.read(1024**2):
                        if corrupt[0] and first:
                            block=bytes([block[0]^1])+block[1:]
                        first=False
                        self.wfile.write(block)
        server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        original_open=urllib.request.urlopen
        local_url=f'http://127.0.0.1:{server.server_port}/model.zip'
        try:
            with tempfile.TemporaryDirectory() as td, \
                 patch('model_service.urllib.request.urlopen',side_effect=lambda *a,**kw:original_open(local_url,timeout=20)):
                root,digest=load_remote_model('https://example.com/model.zip',cache_dir=td)
                self.assertEqual(digest,MODEL_SHA256)
                self.assertTrue((root/'classifier.joblib').exists())
                again=load_remote_model('https://example.com/model.zip',cache_dir=td)
                self.assertEqual(again,(root,digest));self.assertEqual(len(calls),1)
                self.assertFalse(list(Path(td).glob('download_*.zip')))
            corrupt[0]=True
            with tempfile.TemporaryDirectory() as td, \
                 patch('model_service.urllib.request.urlopen',side_effect=lambda *a,**kw:original_open(local_url,timeout=20)), \
                 patch('model_service.install_model') as install:
                with self.assertRaisesRegex(ValueError,'doğrulaması başarısız'):
                    load_remote_model('https://example.com/model.zip',cache_dir=td)
                install.assert_not_called()
                self.assertFalse(list(Path(td).glob('download_*.zip')))
        finally:
            server.shutdown();worker.join(timeout=5);server.server_close()

    def test_missing_bundled_part_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as td:
            parts=Path(td)/'model';parts.mkdir()
            manifest={'sha256':self.digest,'size_bytes':10,
                      'parts':[{'name':'weights.part001','size_bytes':10,'sha256':'x'}]}
            (parts/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(FileNotFoundError,'weights.part001'):
                load_bundled_model(parts_dir=parts,cache_dir=Path(td)/'cache')

    def test_corrupt_bundled_part_rejected_before_pickle_loading(self):
        with tempfile.TemporaryDirectory() as td:
            parts=Path(td)/'model';parts.mkdir()
            (parts/'weights.part001').write_bytes(b'bad')
            manifest={'sha256':self.digest,'size_bytes':3,
                      'parts':[{'name':'weights.part001','size_bytes':3,'sha256':'wrong'}]}
            (parts/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'doğrulanamadı'):
                load_bundled_model(parts_dir=parts,cache_dir=Path(td)/'cache')
            self.assertFalse(list((Path(td)/'cache').glob('bundled_*.zip')))

    def test_actual_model_inference_matches_original_and_accepts_second_image(self):
        data=image_bytes(1)
        answer=self.engine.predict_bytes(data,'first.jpg',6,True)
        original=self.engine.predictor.predict(io.BytesIO(data))
        self.assertEqual(answer['orijinal_uygulama_sinifi'],original['hasar_sinifi'])
        self.assertEqual(answer['hasar_tipleri'],original['hasar_tipleri'])
        no_width=self.engine.predict_bytes(data,'copy.jpeg',None,False)
        self.assertEqual(no_width['ham_tahmin'],answer['ham_tahmin'])
        self.assertEqual(no_width['image_hash'],answer['image_hash'])
        second=self.engine.predict_bytes(image_bytes(2),'first.jpg')
        self.assertNotEqual(second['image_hash'],answer['image_hash'])
        self.assertIn(second['ham_tahmin'],core.GRADES+[core.REJECT])

    def test_actual_batch_keeps_duplicate_files_and_reports_corruption(self):
        uploads=[Upload('a.jpg',image_bytes()),Upload('b.jpeg',image_bytes()),Upload('broken.jpg',b'bad')]
        labels=pd.DataFrame({'foto_id':[x.name for x in uploads],'gercek':['A','A','A'],
                             'catlak_genisligi_mm':[.3,None,None]})
        matched,errors=match_photos(labels,uploads)
        results,errors=batch_evaluate(self.engine,matched,{},True)
        self.assertEqual(len(results),2); self.assertEqual(len(errors),1)
        self.assertEqual(results.image_hash.nunique(),1)

    def test_streamlit_pages_and_new_test_widgets(self):
        from streamlit.testing.v1 import AppTest
        app=Path(__file__).resolve().parents[1]/'app.py'
        at=AppTest.from_file(str(app),default_timeout=45).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.radio(key='operation').label,'İşlem seç')
        self.assertTrue(at.radio(key='operation').proto.horizontal)
        self.assertFalse(at.sidebar.radio)
        self.assertEqual(len(at.get('file_uploader')),1)
        self.assertEqual(at.get('file_uploader')[0].proto.label,'Eleman fotoğrafı')
        self.assertNotIn('zip',list(at.get('file_uploader')[0].proto.type))
        self.assertEqual(at.text_input(key='width_text').value,'')
        at.radio(key='operation').set_value('Model performans testi').run()
        self.assertFalse(at.exception)
        self.assertEqual(at.radio(key='test_section').value,'Yeni test yap')
        self.assertEqual(len(at.get('file_uploader')),2)
        at.radio(key='test_section').set_value('Kayıtlı test raporu').run()
        self.assertEqual(at.metric[0].value,'%81.58')
        at.radio(key='test_section').set_value('Yeni test yap').run()
        self.assertFalse(at.exception)
        at.radio(key='operation').set_value('Tekil fotoğraf analizi').run()
        at.text_input(key='width_text').set_value('0,3').run()
        self.assertFalse(at.exception)

    def test_streamlit_upload_analysis_repeat_and_accuracy_flow(self):
        """Real app and model; upload widget values supplied by an in-process harness."""
        from streamlit.testing.v1 import AppTest
        app=Path(__file__).resolve().parents[1]/'app.py'
        uploads={'analysis_photo_0':Upload('same_name.jpg',image_bytes(10))}
        def uploader(*args,**kwargs):
            self.assertNotIn('zip',kwargs.get('type',[]))
            return uploads.get(kwargs['key'], [] if kwargs.get('accept_multiple_files') else None)
        with patch('streamlit.file_uploader',side_effect=uploader):
            at=AppTest.from_file(str(app),default_timeout=60).run()
            self.assertFalse(at.exception)
            at.button(key='analyze').click().run()
            self.assertFalse(at.exception)
            first=at.session_state['last_analysis']['result']['image_hash']
            uploads['analysis_photo_0']=Upload('same_name.jpg',image_bytes(11))
            at.run()
            self.assertFalse(at.metric)  # Previous photo must not appear as this photo's result.
            at.button(key='analyze').click().run()
            self.assertFalse(at.exception)
            second=at.session_state['last_analysis']['result']
            self.assertNotEqual(first,second['image_hash'])
            at.text_input(key='width_text').set_value('6').run()
            self.assertFalse(at.metric)
            at.button(key='analyze').click().run()
            self.assertFalse(at.exception)
            self.assertEqual(second['ham_tahmin'],at.session_state['last_analysis']['result']['ham_tahmin'])
            at.selectbox(key='manual_truth').set_value('A').run()
            at.button(key='add_to_test').click().run()
            self.assertEqual(len(at.session_state['manual_records']),1)
            at.radio(key='operation').set_value('Model performans testi').run()
            uploads['test_table']=Upload('labels.csv',b'foto_id,hasar_sinifi\none.jpg,A\ntwo.jpeg,D\n')
            data=image_bytes(12)
            uploads['test_photos']=[Upload('one.jpg',data),Upload('two.jpeg',data)]
            at.run(); at.button(key='run_batch').click().run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state['batch_records']),2)
            self.assertEqual(at.session_state['batch_records'][0]['image_hash'],at.session_state['batch_records'][1]['image_hash'])
            at.radio(key='operation').set_value('Tekil fotoğraf analizi').run()
            at.button(key='reset_analysis').click().run()
            self.assertEqual(at.text_input(key='width_text').value,'')
            self.assertTrue(at.button(key='analyze').disabled)
            self.assertFalse(at.metric)
            self.assertEqual(at.session_state['photo_generation'],1)
            uploads['analysis_photo_1']=Upload('new.jpg',image_bytes(13))
            at.run();at.button(key='analyze').click().run()
            self.assertEqual(at.session_state['last_analysis']['result']['foto_id'],'new.jpg')
            self.assertFalse(at.exception)


if __name__=='__main__':
    unittest.main(verbosity=2)
