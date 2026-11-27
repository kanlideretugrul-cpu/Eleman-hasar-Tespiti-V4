"""Transparent metrics and labelled image matching, independent of Streamlit."""
from __future__ import annotations

import io
from pathlib import PurePosixPath
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import ce491_yol1 as core
from model_service import LABELS, parse_optional_width, json_ready_result


def filename_key(name):
    return unicodedata.normalize('NFC', str(name).replace('\\', '/')).casefold()


def normalize_grade(value):
    if value is None or pd.isna(value) or not str(value).strip():
        return None
    n = core.norm(value)
    if n in {'siva', 'siva_catlagi', 'degerlendirilemez', 'degerlendirme_disi', 'uygun_degil'}:
        return core.REJECT
    if str(value).strip() in {'0', '0.0'}:
        return 'O'
    grade = str(value).strip().upper()
    if grade not in core.GRADES:
        raise ValueError(f'Bilinmeyen sınıf: {value}. O, A, B, C, D veya SIVA_CATLAGI yaz.')
    return grade


def read_labels(data, name):
    buffer = io.BytesIO(data)
    if name.lower().endswith('.xlsx'):
        book = pd.ExcelFile(buffer)
        sheet = 'Veriler' if 'Veriler' in book.sheet_names else book.sheet_names[0]
        raw = pd.read_excel(book, sheet_name=sheet, dtype=object)
    elif name.lower().endswith('.csv'):
        raw = pd.read_csv(buffer, sep=None, engine='python', encoding='utf-8-sig', dtype=object)
    else:
        raise ValueError('Etiket dosyası .xlsx veya UTF-8 .csv olmalı.')
    aliases = {'foto_adi': 'foto_id', 'fotograf_adi': 'foto_id', 'filename': 'foto_id',
               'fotograf': 'foto_id', 'image': 'foto_id', 'hasar_sinifi': 'gercek',
               'sinif': 'gercek', 'damage_class': 'gercek', 'class': 'gercek',
               'catlak_genisligi': 'catlak_genisligi_mm', 'crack_width_mm': 'catlak_genisligi_mm'}
    raw.columns = [aliases.get(core.norm(c), core.norm(c)) for c in raw.columns]
    if raw.columns.duplicated().any() or not {'foto_id', 'gercek'} <= set(raw.columns):
        raise ValueError('Tek bir foto_id ve hasar_sinifi sütunu gerekli. Sayfadaki şablonu kullanabilirsin.')
    rows, issues = [], []
    seen = set()
    for i, row in raw.iterrows():
        name = '' if pd.isna(row.foto_id) else str(row.foto_id).strip()
        try:
            grade = normalize_grade(row.gercek)
            if grade is None:
                continue
            if not name:
                raise ValueError('Fotoğraf adı boş.')
            key = filename_key(name)
            if key in seen:
                raise ValueError('Aynı dosya adı Excel’de birden fazla kez yazılmış.')
            seen.add(key)
            width = parse_optional_width(row.get('catlak_genisligi_mm'))
            rows.append({'foto_id': name, 'gercek': grade, 'catlak_genisligi_mm': width})
        except ValueError as exc:
            issues.append({'excel_satiri': i+2, 'foto_id': name, 'hata': str(exc)})
    if not rows and not issues:
        raise ValueError('Excel/CSV içinde sınıfı bilinen kayıt bulunamadı.')
    return pd.DataFrame(rows, columns=['foto_id', 'gercek', 'catlak_genisligi_mm']), pd.DataFrame(issues)


def match_photos(labels, uploads):
    exact, base = {}, {}
    for item in uploads:
        key = filename_key(item.name)
        exact.setdefault(key, []).append(item)
        base.setdefault(PurePosixPath(key).name, []).append(item)
    matched, issues = [], []
    for row in labels.to_dict('records'):
        key = filename_key(row['foto_id'])
        candidates = exact.get(key, [])
        if not candidates:
            candidates = base.get(PurePosixPath(key).name, [])
        if len(candidates) != 1:
            issues.append({'foto_id': row['foto_id'], 'hata': 'Dosya bulunamadı' if not candidates else 'Dosya adı belirsiz; birden fazla eşleşme'})
            continue
        matched.append((row, candidates[0]))
    return matched, pd.DataFrame(issues, columns=['foto_id', 'hata'])


def manifest_lookup(manifest):
    if manifest.empty:
        return {}
    return manifest.groupby('image_hash')['split'].apply(lambda s: ','.join(sorted(set(s)))).to_dict()


def record_with_truth(result, truth, lookup):
    record = json_ready_result(result)
    record['gercek'] = normalize_grade(truth)
    record['onceki_veri_grubu'] = lookup.get(result['image_hash'], 'yeni')
    return record


def metrics_table(frame, prediction='ham_tahmin'):
    if frame.empty:
        return None
    truth = frame.gercek.to_numpy()
    predicted = frame[prediction].to_numpy()
    correct = int(np.sum(truth == predicted))
    cm = pd.DataFrame(confusion_matrix(truth, predicted, labels=LABELS), index=LABELS, columns=LABELS)
    per_class = pd.DataFrame(classification_report(truth, predicted, labels=LABELS,
                                                  output_dict=True, zero_division=0)).T.loc[LABELS]
    present = [x for x in LABELS if x in set(truth) | set(predicted)]
    report = {'count': len(frame), 'correct': correct, 'accuracy': correct/len(frame),
              'macro_f1': float(f1_score(truth, predicted, labels=present, average='macro', zero_division=0)),
              'per_class': per_class, 'confusion_matrix': cm}
    if 'image_hash' in frame and frame.image_hash.notna().all():
        weight = 1/frame.image_hash.map(frame.image_hash.value_counts())
        report['unique_images'] = int(frame.image_hash.nunique())
        report['unique_weighted_accuracy'] = float(accuracy_score(truth, predicted, sample_weight=weight))
        report['conflicting_label_groups'] = int((frame.groupby('image_hash').gercek.nunique() > 1).sum())
    return report


def batch_evaluate(engine, matched, lookup, use_width=True, progress=None):
    results, errors = [], []
    for i, (label, upload) in enumerate(matched):
        try:
            result = engine.predict_bytes(upload.getvalue(), label['foto_id'],
                                          label['catlak_genisligi_mm'], use_width)
            results.append(record_with_truth(result, label['gercek'], lookup))
        except Exception as exc:
            errors.append({'foto_id': label['foto_id'], 'hata': str(exc)})
        if progress:
            progress((i+1)/len(matched))
    return pd.DataFrame(results), pd.DataFrame(errors, columns=['foto_id', 'hata'])


def csv_bytes(frame):
    # Spreadsheet-safe exports, including user-controlled filenames.
    safe = frame.copy()
    for col in safe.select_dtypes(include=['object', 'string']).columns:
        safe[col] = safe[col].map(lambda v: "'"+v if isinstance(v, str) and v.startswith(('=', '+', '-', '@')) else v)
    return safe.to_csv(index=False).encode('utf-8-sig')
