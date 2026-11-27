"""Load the supplied model without executing Python from an uploaded archive."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import ce491_yol1 as core

ROOT = Path(__file__).resolve().parent
CACHE = Path(tempfile.gettempdir()) / 'ce491_streamlit_models'
INSTALL_LOCK = threading.Lock()
BUNDLE_LOCK = threading.Lock()
DOWNLOAD_LOCK = threading.Lock()
MODEL_SHA256 = 'd93e961480fa67ba9246a8ba170db4656e19c79eb916c617d3db2ee3c46313dc'
MODEL_FILENAME = 'CE491_Yol1_Egitilmis_Model.zip'
LABELS = core.GRADES + [core.REJECT]
IMAGE_SUFFIXES = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff')
TYPE_NAMES = {
    'beton_catlagi': 'Beton çatlağı', 'siva_catlagi': 'Sıva çatlağı',
    'kabuk_dokulmesi': 'Kabuk dökülmesi', 'kabuk_ezilmesi': 'Kabuk ezilmesi',
    'donati_burkulmasi': 'Donatı burkulması', 'donati_kopmasi': 'Donatı kopması',
    'hafif_donati_burkulmasi': 'Hafif donatı burkulması',
    'cekirdek_ezilmesi': 'Çekirdek betonunda ezilme', 'sehim_bulgusu': 'Sehim bulgusu',
    'hasar_yok': 'Hasar yok', 'donati_gorunmesi': 'Donatı görünmesi',
}


def display_grade(value):
    return 'Değerlendirme dışı / sıva' if value == core.REJECT else (value or 'İnceleme gerekli')


def parse_optional_width(value):
    if value is None or pd.isna(value) or str(value).strip() in ('', '-', '—'):
        return None
    text = re.sub(r'\s*mm\s*$', '', str(value).strip(), flags=re.I).replace(',', '.')
    try:
        width = float(text)
    except ValueError as exc:
        raise ValueError('Genişliği mm olarak sayı ile yaz: örneğin 0,3. Bilinmiyorsa boş bırak.') from exc
    if not math.isfinite(width) or width < 0:
        raise ValueError('Çatlak genişliği sıfır veya pozitif, sonlu bir sayı olmalı.')
    return width


def inspect_image(data):
    if len(data) > 30 * 1024**2:
        raise ValueError('Tek fotoğraf en fazla 30 MB olmalı.')
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > 40_000_000:
            raise ValueError('Fotoğraf 40 megapikselden büyük. Boyutunu küçültüp yeniden yükle.')
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        rgb.thumbnail((1000, 750))
        preview = io.BytesIO()
        rgb.save(preview, format='JPEG', quality=88)
    return pixel_hash, preview.getvalue()


def input_fingerprint(model_id, image_bytes, width, use_width, filename=''):
    h = hashlib.sha256(image_bytes).hexdigest()
    return hashlib.sha256(json.dumps([model_id, h, width, bool(use_width), filename]).encode()).hexdigest()


def install_model(file_like, registry=None, cache_dir=None):
    registry = registry if registry is not None else json.loads((ROOT/'trusted_models.json').read_text())
    file_like.seek(0)
    digest = hashlib.file_digest(file_like, 'sha256').hexdigest()
    file_like.seek(0)
    # joblib is pickle-based. Only this developer-registered exact package may deserialize.
    if digest not in registry:
        raise ValueError('Bu model paketi bu uygulama sürümüyle eşleşmiyor. Gönderdiğin '
                         'CE491_Yol1_Egitilmis_Model.zip dosyasını değiştirmeden seç.')
    cache_dir = Path(cache_dir) if cache_dir else CACHE
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir/digest
    with INSTALL_LOCK:
        if (destination/'READY.json').is_file():
            return destination, digest
        stage = Path(tempfile.mkdtemp(prefix='unpack_', dir=cache_dir))
        try:
            with zipfile.ZipFile(file_like) as archive:
                members = archive.infolist()
                if len(members) > 500 or sum(x.file_size for x in members) > 1024**3:
                    raise ValueError('Model paketinin boyutu veya dosya sayısı uygun değil.')
                for member in members:
                    name = PurePosixPath(member.filename)
                    mode = member.external_attr >> 16
                    if name.is_absolute() or '..' in name.parts or '\\' in member.filename or (mode & 0o170000) == 0o120000:
                        raise ValueError('Model paketinde geçersiz dosya yolu var.')
                    if not member.is_dir():
                        target = stage.joinpath(*name.parts)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(member) as src, target.open('wb') as dst:
                            shutil.copyfileobj(src, dst)
            metadata = json.loads((stage/'metadata.json').read_text())
            if metadata.get('version') != '1.2.0' or metadata['config']['primary_mode'] != 'image_only':
                raise ValueError('Bu uygulama Yol 1 sürüm 1.2.0 fotoğraf modeli için hazırlanmıştır.')
            for name, expected in metadata['backbone_sha256'].items():
                with (stage/'backbones'/f'{name}.pt').open('rb') as f:
                    if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                        raise ValueError(f'{name} ağırlık dosyası doğrulanamadı.')
            if not (stage/'classifier.joblib').is_file():
                raise ValueError('Eğitilmiş sınıflandırıcı pakette bulunamadı.')
            (stage/'READY.json').write_text(json.dumps({'sha256': digest}))
            if destination.exists():
                shutil.rmtree(destination)
            stage.rename(destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return destination, digest


def load_bundled_model(parts_dir=None, cache_dir=None):
    """Assemble the model shipped with the app; no upload or network request needed."""
    parts_dir = Path(parts_dir) if parts_dir is not None else ROOT/'model'
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE
    manifest_path = parts_dir/'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError('Model klasörü eksik. Yeni paketteki model klasörünü de '
                                'app.py ile aynı seviyede GitHub depona yükle.')
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    digest = manifest['sha256']
    registry = json.loads((ROOT/'trusted_models.json').read_text())
    if digest not in registry:
        raise ValueError('Uygulamaya eklenmiş model bu sürümle eşleşmiyor.')
    parts = manifest['parts']
    if not parts or len(parts)>100:
        raise ValueError('Model parça listesi geçersiz.')
    names = [item['name'] for item in parts]
    if len(names)!=len(set(names)) or any(not re.fullmatch(r'weights\.part\d{3}', name) for name in names):
        raise ValueError('Model parça adları geçersiz.')
    if sum(item['size_bytes'] for item in parts)!=manifest['size_bytes']:
        raise ValueError('Model parça boyutları eşleşmiyor.')
    for item in parts:
        path = parts_dir/item['name']
        if not path.is_file() or path.stat().st_size!=item['size_bytes']:
            raise FileNotFoundError(f"Model dosyası eksik veya tamamlanmamış: model/{item['name']}. "
                                    'Paketin model klasörünün tamamını yükle.')
    cache_dir.mkdir(parents=True,exist_ok=True)
    destination = cache_dir/digest
    with BUNDLE_LOCK:
        if (destination/'READY.json').is_file():
            return destination,digest
        archive_path = cache_dir/('bundled_'+uuid.uuid4().hex+'.zip')
        try:
            complete_hash = hashlib.sha256()
            with archive_path.open('wb') as target:
                for item in parts:
                    part_hash = hashlib.sha256()
                    with (parts_dir/item['name']).open('rb') as src:
                        while block:=src.read(1024**2):
                            target.write(block);part_hash.update(block);complete_hash.update(block)
                    if part_hash.hexdigest()!=item['sha256']:
                        raise ValueError(f"Model dosyası doğrulanamadı: {item['name']}")
            if complete_hash.hexdigest()!=digest:
                raise ValueError('Birleştirilen model dosyası doğrulanamadı.')
            with archive_path.open('rb') as archive:
                return install_model(archive,registry=registry,cache_dir=cache_dir)
        finally:
            archive_path.unlink(missing_ok=True)


def load_remote_model(model_url, cache_dir=None):
    """Download only the registered model, streaming to disk before safe installation."""
    parsed = urllib.parse.urlsplit(str(model_url).strip())
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
            or any(character.isspace() for character in str(model_url))):
        raise ValueError('MODEL_URL, https:// ile başlayan doğrudan model ZIP indirme bağlantısı olmalı.')
    if parsed.hostname == 'github.com' and '/releases/download/' not in parsed.path:
        raise ValueError('GitHub sayfa bağlantısı yerine Releases altındaki model ZIP dosyasının '
                         'bağlantısını kopyala; adreste /releases/download/ bulunmalı.')
    registry = json.loads((ROOT/'trusted_models.json').read_text())
    expected_size = registry[MODEL_SHA256]['size_bytes']
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE
    destination = cache_dir/MODEL_SHA256
    cache_dir.mkdir(parents=True, exist_ok=True)
    with DOWNLOAD_LOCK:
        if (destination/'READY.json').is_file():
            return destination, MODEL_SHA256
        archive_path = cache_dir/('download_'+uuid.uuid4().hex+'.zip')
        try:
            request = urllib.request.Request(str(model_url).strip(), headers={
                'User-Agent':'CE491-DamageAI/1.0', 'Accept':'application/octet-stream'})
            with urllib.request.urlopen(request, timeout=45) as response:
                content_type = response.headers.get('Content-Type', '').lower()
                if 'text/html' in content_type:
                    raise ValueError('Model bağlantısı ZIP yerine bir web/giriş sayfası döndürdü. '
                                     'Releases bölümündeki gerçek model dosyasının bağlantısını kullan.')
                size_header = response.headers.get('Content-Length')
                if size_header and int(size_header) != expected_size:
                    raise ValueError('İndirilen dosyanın boyutu eğitilmiş modelle eşleşmiyor. '
                                     'Source code ZIP veya sonuç klasörü yerine özgün model ZIP’ini seç.')
                digest, received = hashlib.sha256(), 0
                with archive_path.open('wb') as target:
                    while block := response.read(1024**2):
                        received += len(block)
                        if received > expected_size:
                            raise ValueError('Model dosyası beklenen boyutu aşıyor; indirme durduruldu.')
                        digest.update(block)
                        target.write(block)
            if received != expected_size:
                raise ValueError('Model indirmesi yarıda kaldı. Bağlantıyı kontrol edip tekrar dene.')
            if digest.hexdigest() != MODEL_SHA256:
                raise ValueError('Model dosyasının doğrulaması başarısız. Özgün '
                                 'CE491_Yol1_Egitilmis_Model.zip dosyasını değiştirmeden yükle.')
            with archive_path.open('rb') as archive:
                return install_model(archive, registry=registry, cache_dir=cache_dir)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f'Model indirilemedi (HTTP {exc.code}). Release yayınlanmış ve dosya '
                               'giriş yapmadan indirilebilir olmalı. MODEL_URL adresini kontrol et.') from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError('Model indirme bağlantısına ulaşılamadı. İnternet bağlantısını ve '
                               'MODEL_URL ayarını kontrol edip tekrar dene.') from exc
        finally:
            archive_path.unlink(missing_ok=True)


def load_application_model(model_url='', model_path='', app_root=None, cache_dir=None):
    """Cloud: MODEL_URL. Local: original ZIP. Existing split installations remain usable."""
    app_root = Path(app_root) if app_root is not None else ROOT
    if str(model_url).strip():
        return load_remote_model(model_url, cache_dir=cache_dir)
    if str(model_path).strip():
        local = Path(model_path).expanduser()
        if not local.is_file():
            raise FileNotFoundError('MODEL_PATH ile belirtilen model ZIP dosyası sunucuda bulunamadı.')
    else:
        local = app_root/MODEL_FILENAME
    if local.is_file():
        with local.open('rb') as archive:
            return install_model(archive, cache_dir=cache_dir)
    if (app_root/'model/manifest.json').is_file():
        return load_bundled_model(parts_dir=app_root/'model', cache_dir=cache_dir)
    raise FileNotFoundError('Model bağlantısı henüz ayarlanmamış. Eğitilmiş model ZIP’ini GitHub '
                            'Releases bölümüne yükle; dosya bağlantısını Streamlit Secrets içinde '
                            'MODEL_URL olarak kaydet. Adımlar KURULUM.md dosyasında.')


def read_reports(root):
    root = Path(root)
    result = {'metadata': json.loads((root/'metadata.json').read_text())}
    for name in ('test_metrics', 'test_deployment_metrics', 'test_unique_image_weighted_metrics',
                 'type_training', 'data_audit', 'selected_model'):
        path = root/'reports'/f'{name}.json'
        result[name] = json.loads(path.read_text()) if path.exists() else {}
    for name in ('test_predictions', 'test_confusion_matrix', 'class_counts', 'data_manifest', 'duplicate_images'):
        path = root/'reports'/f'{name}.csv'
        result[name] = pd.read_csv(path, encoding='utf-8-sig') if path.exists() else pd.DataFrame()
    return result


def width_supported_grade(raw_grade, width, type_result, enabled=True):
    """Separate prototype rule using the user's table thresholds; never retrains/overwrites raw ML."""
    if not enabled or width is None:
        return raw_grade, 'Genişlik kuralı uygulanmadı.'
    if raw_grade == core.REJECT or type_result.get('types') == ['siva_catlagi']:
        return raw_grade, 'Sıva/değerlendirme dışı tahmininde beton çatlağı genişlik kuralı uygulanmadı.'
    if type_result.get('status') == 'celiskili_tip_tahmini':
        return raw_grade, 'Hasar tipi tahminleri çelişkili; genişlikle sınıf değiştirilmedi.'
    if width == 0:
        return raw_grade, '0 mm bilgisi diğer hasarları dışlamaz; fotoğraf sınıfı korundu.'
    minimum = 'A' if width <= .5 else 'B' if width <= 3 else 'C'
    supported = core.GRADES[max(core.GRADES.index(raw_grade), core.GRADES.index(minimum))]
    note = (f'{width:g} mm için genişlikten gelen alt sınır {minimum}. '
            'Fotoğraf modelinin daha yüksek sınıfı düşürülmez; genişlik tek başına D üretmez.')
    return supported, note


class ModelEngine:
    def __init__(self, model_root):
        import sklearn
        import torch
        self.root = Path(model_root)
        self.metadata = json.loads((self.root/'metadata.json').read_text())
        expected = self.metadata['versions']['scikit-learn']
        if sklearn.__version__ != expected:
            raise RuntimeError(f'Model scikit-learn {expected} ile eğitildi. requirements.txt dosyasını kullan.')
        torch.set_num_threads(min(2, os.cpu_count() or 1))
        self.predictor = core.Predictor(self.root, device='cpu')
        self.lock = threading.Lock()

    def predict_bytes(self, data, filename, width=None, use_width=True):
        import torch
        width = parse_optional_width(width)
        pixel_hash, preview = inspect_image(data)
        with self.lock, torch.inference_mode():
            tensor = core.image_tensor(io.BytesIO(data), self.predictor.cfg['image_size']).unsqueeze(0)
            features = {name: model(tensor).cpu().numpy() for name, model in self.predictor.networks.items()}
            pred, agreement = core.predict_features(self.predictor.payload, features)
            raw = self.predictor.payload['labels'][int(pred[0])]
            types = core.predict_types(self.predictor.payload['types'], features)[0]
        original_grade, original_status = core.decision(raw, types)
        supported, note = width_supported_grade(raw, width, types, use_width)
        return {'foto_id': filename, 'image_hash': pixel_hash, 'ham_tahmin': raw,
                'genislik_destekli_tahmin': supported, 'catlak_genisligi_mm': width,
                'genislik_kurali_acik': bool(use_width), 'genislik_aciklamasi': note,
                'orijinal_uygulama_sinifi': original_grade, 'orijinal_uygulama_durumu': original_status,
                'hasar_tipleri': types['types'], 'hasar_tipi_durumu': types['status'],
                'uye_oy_orani': float(agreement[0]), 'preview': preview}


def json_ready_result(result):
    return {key: value for key, value in result.items() if key != 'preview'}
