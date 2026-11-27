from pathlib import Path
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ce491_yol1 as core
from model_service import (ModelEngine, input_fingerprint, install_model, parse_optional_width,
                           read_reports, width_supported_grade)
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


@unittest.skipUnless(os.environ.get('CE491_TEST_MODEL_ZIP'),'Supplied model path needed for integration')
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        with open(os.environ['CE491_TEST_MODEL_ZIP'],'rb') as f:
            cls.root,cls.digest=install_model(f,cache_dir=cls.temp.name)
        cls.reports=read_reports(cls.root)
        cls.engine=ModelEngine(cls.root)

    @classmethod
    def tearDownClass(cls):
        del cls.engine
        cls.temp.cleanup()

    def test_actual_report_recalculation(self):
        frame=self.reports['test_predictions'].merge(self.reports['data_manifest'][['foto_id','image_hash']],on='foto_id')
        score=metrics_table(frame)
        self.assertEqual(score['correct'],62); self.assertEqual(score['count'],76)
        self.assertAlmostEqual(score['accuracy'],self.reports['test_metrics']['accuracy'])
        self.assertAlmostEqual(score['unique_weighted_accuracy'],self.reports['test_unique_image_weighted_metrics']['accuracy'])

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
        at.session_state['active_model']={'root':str(self.root),'digest':self.digest}
        at.run(); self.assertFalse(at.exception)
        at.sidebar.radio(key='page').set_value('2 · Doğruluk testi').run()
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value,'%81.58')
        at.radio(key='test_section').set_value('Yeni test yap').run()
        self.assertFalse(at.exception)
        at.sidebar.radio(key='page').set_value('1 · Fotoğraf analizi').run()
        at.text_input(key='width_text').set_value('0,3').run()
        self.assertFalse(at.exception)

    def test_streamlit_upload_analysis_repeat_and_accuracy_flow(self):
        """Real app and model; upload widget values supplied by an in-process harness."""
        from streamlit.testing.v1 import AppTest
        app=Path(__file__).resolve().parents[1]/'app.py'
        package=Upload('CE491_Yol1_Egitilmis_Model.zip',Path(os.environ['CE491_TEST_MODEL_ZIP']).read_bytes())
        package.file_id='model-package'
        uploads={'model_upload':package,'analysis_photo':Upload('same_name.jpg',image_bytes(10))}
        def uploader(*args,**kwargs):
            return uploads.get(kwargs['key'], [] if kwargs.get('accept_multiple_files') else None)
        with patch('streamlit.file_uploader',side_effect=uploader):
            at=AppTest.from_file(str(app),default_timeout=60).run()
            self.assertFalse(at.exception)
            self.assertTrue(at.session_state['active_model']['root'])
            at.button(key='analyze').click().run()
            self.assertFalse(at.exception)
            first=at.session_state['last_analysis']['result']['image_hash']
            uploads['analysis_photo']=Upload('same_name.jpg',image_bytes(11))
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
            at.sidebar.radio(key='page').set_value('2 · Doğruluk testi').run()
            at.radio(key='test_section').set_value('Yeni test yap').run()
            uploads['test_table']=Upload('labels.csv',b'foto_id,hasar_sinifi\none.jpg,A\ntwo.jpeg,D\n')
            data=image_bytes(12)
            uploads['test_photos']=[Upload('one.jpg',data),Upload('two.jpeg',data)]
            at.run(); at.button(key='run_batch').click().run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state['batch_records']),2)
            self.assertEqual(at.session_state['batch_records'][0]['image_hash'],at.session_state['batch_records'][1]['image_hash'])
            at.sidebar.radio(key='page').set_value('1 · Fotoğraf analizi').run()
            self.assertFalse(at.exception)


if __name__=='__main__':
    unittest.main(verbosity=2)
