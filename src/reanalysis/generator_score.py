"""Generator-image control scoring. No model fitting or method selection.

Only complete frozen prediction registries may be scored. The perturbed
condition has its own Base, including every rejected CARES query.
"""
from __future__ import annotations

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_k] = '1'

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import platform
import statistics
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCORE_EVENT_ROOT = HERE / 'score_event_r1'
LIB = HERE / 'lib/revision_20261103'
if not LIB.is_dir():
    LIB = HERE.parent
CPU_SHA = '34334b89626cb38794dfe851812e1d43d5ea11c4145f46b01a70e23159819b0b'
SCORER_SHA = '55f28ba0d3ccdb20b76e7fc478c32e95d65d9f9588c8eccd25c37558794163f4'
for _p, _h in ((LIB / 'cpu_revision.py', CPU_SHA),
               (LIB.parent / 'jbhi_xalign_confirm_20260719/analysis/xalign_metrics.py', SCORER_SHA)):
    if hashlib.sha256(_p.read_bytes()).hexdigest() != _h:
        raise ValueError('canonical library changed: ' + str(_p))
sys.path.insert(0, str(LIB))
import cpu_revision as cr

PROTOCOL = {
    'name': 'B2 fixed-exemplar generator-image control r1',
    'datasets': ['vqarad', 'slake', 'pathvqa'],
    'systems': ['Base', 'CARES'],
    'conditions': ['original', 'shuffled'],
    'bootstrap_replicates': 20000,
    'seed': 20261103,
    'holm_family_size': 18,
    'comparisons': 'original-minus-shuffled EM/Recall for Base and CARES, plus difference of CARES-minus-Base advantages; 6 per dataset',
    'estimand': 'equal OPEN QID weights after endpoint-wise averaging of three CARES heads',
    'condition_specific_baseline': 'each condition uses its own Base for fallback and strict transitions',
    'cluster': 'original query image-content SHA256',
    'uncertainty_scope': 'conditional on the fixed donor mapping and frozen models; marginal image-cluster intervals, not variability across reshuffles or modality-matched controls',
    'limitations': 'one within-dataset different-content derangement, no verified modality matching; global image sensitivity is not lesion localization or clinical validation',
    'no_selection': 'all 3 datasets and both systems retained regardless of result',
}
HEADS = ('0', '1', '2')
_NO_EXPECTED_HASH = object()
PACKAGE_SHA = 'ebf8c33c37b5b6b7bee8880b29d31542ec7ebf7262fd9238465bd58d3a2eb919'
ORIGINAL_COMPLETE_SHA = 'ff444c33982ed82992f93a95cdaaeeb008b45110375304bb42cebd4a588c9a63'
ORIGINAL_CSV_SHA = 'd84a1331ae7721dd9eeac39b7dc41fbadf18d232dccaaa6e6ed55224527ed137'
RESUME_MANIFEST_SHA = '97a113ba9a38d946b5307b1ff62bc10608528641a47fe5149dd55ccd15feb833'
PARTIAL_SHA = '85ee55d0ec7279ec1690c902ee944468993ea3aeb7c86633f0fbbb21c0ac4de5'
PARTIAL_STARTED_SHA = '46f9c62a23659eed43b87c06a284333c8f76294611135e1247d0be026bc928e9'
PARTIAL_FAILED_SHA = 'cd4b42995bcb68f5cba7798ed22ee9357c0454dcd19db48a61fa2aac2fd67bb5'
RESUME_BUILD_SHA = '4fbc216ab47dba24763013deb6576bfba11c7b099b09aca0992019acccb0995b'
PARTIAL_ROWS = 67
EXPECTED_DATASETS = {
    'vqarad': dict(n_open_qids=200, n_image_content_clusters=120,
                   logical_predictions=800, physical_shuffle_calls=333),
    'slake': dict(n_open_qids=645, n_image_content_clusters=96,
                  logical_predictions=2580, physical_shuffle_calls=1604),
    'pathvqa': dict(n_open_qids=3357, n_image_content_clusters=849,
                    logical_predictions=13428, physical_shuffle_calls=8134),
}


def validate_completion(marker, started, predictions, task_ids, job, manifest_sha, prediction_sha):
    expected = {'job': job, 'rows': len(task_ids),
                'package_manifest_sha256': manifest_sha, 'predictions_sha256': prediction_sha}
    if any(marker.get(k) != v for k, v in expected.items()):
        raise ValueError('completion job/rows/package/prediction hash mismatch')
    if started.get('job') != job or started.get('package_manifest_sha256') != manifest_sha:
        raise ValueError('started job/package mismatch')
    if len(set(task_ids)) != len(task_ids) or set(predictions) != set(task_ids):
        raise ValueError('physical prediction completion population mismatch')


def _boolean(value):
    if value is True or value == 'True':
        return True
    if value is False or value == 'False':
        return False
    raise ValueError('gate must be a Boolean')


def reconstruct(original_rows, assignments, predictions, *, dataset, expected_qids):
    """Validate joins without computing correctness; preserve every OPEN query."""
    old = {}
    for row in original_rows:
        if row.get('dataset') != dataset or row.get('system') not in {'Base', 'CARES'}:
            continue
        key = (row['qid'], row['system'], str(row['head']))
        if key in old:
            raise ValueError('duplicate original prediction identity')
        old[key] = row
    qids = {q for q, s, h in old if s == 'Base' and h == 'single'}
    required = {(q, 'Base', 'single') for q in qids} | {(q, 'CARES', h) for q in qids for h in HEADS}
    if len(qids) != expected_qids or set(old) != required:
        raise ValueError('original head/QID identity mismatch')
    gold, images, plain, original, gates = {}, {}, {}, {h: {} for h in HEADS}, {h: {} for h in HEADS}
    for q in sorted(qids):
        b = old[q, 'Base', 'single']
        if _boolean(b['gate']) or b['pred'] != b['base_pred']:
            raise ValueError('original Base reference invalid')
        gold[q] = {'qid': q, 'answer': b['answer'], 'atype': 'OPEN'}
        images[q], plain[q] = b['image_sha256'], b['pred']
        for h in HEADS:
            row = old[q, 'CARES', h]
            if row['answer'] != b['answer'] or row['base_pred'] != b['pred']:
                raise ValueError('reference answer/Base mismatch across heads')
            if row['image_sha256'] != images[q]:
                raise ValueError('original image mismatch across heads')
            original[h][q], gates[h][q] = row['pred'], _boolean(row['gate'])
    for h in HEADS:
        cr.validate_gate_fallback(plain, original[h], gates[h], 'exemplar_injector')
    assigned = {}
    donor_for_q = {}
    for row in assignments:
        q, system, h = row['qid'], row['system'], str(row['fold'])
        if q not in qids or system not in {'Base', 'CARES'} or h not in HEADS or (system == 'Base' and h != '0'):
            raise ValueError('unregistered assignment identity')
        key = (q, system, h)
        if key in assigned:
            raise ValueError('duplicate assignment identity')
        assigned[key] = row
        if type(row['injected']) is not bool or row['injected'] != (False if system == 'Base' else gates[h][q]):
            raise ValueError('fixed gate changed')
        if row['original_image_sha256'] != images[q] or row['image_sha256'] == images[q]:
            raise ValueError('original or donor image mismatch')
        donor = row['donor_qid']
        if donor not in images or row['image_sha256'] != images[donor]:
            raise ValueError('donor image/QID mismatch')
        pair = (donor, row['image_sha256'])
        if q in donor_for_q and donor_for_q[q] != pair:
            raise ValueError('donor inconsistent across systems')
        donor_for_q[q] = pair
    required_assign = {(q, 'Base', '0') for q in qids} | {(q, 'CARES', h) for q in qids for h in HEADS}
    if set(assigned) != required_assign:
        raise ValueError('assignment head/QID identity mismatch')
    physical = {r['task_id'] for r in assignments}
    if set(predictions) != physical:
        raise ValueError('physical prediction IDs incomplete or extra')
    if any(r.get('task_id') != k or type(r.get('pred')) is not str for k, r in predictions.items()):
        raise ValueError('physical prediction schema invalid')
    shuffled_base = {q: predictions[assigned[q, 'Base', '0']['task_id']]['pred'] for q in qids}
    shuffled = {h: {q: predictions[assigned[q, 'CARES', h]['task_id']]['pred'] for q in qids} for h in HEADS}
    for h in HEADS:
        for q in qids:
            if not gates[h][q] and assigned[q, 'CARES', h]['task_id'] != assigned[q, 'Base', '0']['task_id']:
                raise ValueError('rejected assignment must share perturbed Base task')
        cr.validate_gate_fallback(shuffled_base, shuffled[h], gates[h], 'exemplar_injector')
    return {'gold': gold, 'images': images, 'gates': gates, 'donors': donor_for_q,
            'original': {'base': plain, 'predictions': original},
            'shuffled': {'base': shuffled_base, 'predictions': shuffled}}


def compute(data, *, replicates=20000):
    summaries, items, raw = {}, {}, []
    gold, images, gates = data['gold'], data['images'], data['gates']
    for condition in ('original', 'shuffled'):
        base, predictions = data[condition]['base'], data[condition]['predictions']
        summaries[condition], items[condition] = {}, {}
        for system in ('Base', 'CARES'):
            pp = {'0': base} if system == 'Base' else predictions
            zz = {'0': {q: False for q in base}} if system == 'Base' else gates
            rr, qq, ss = cr.score_system(gold, base, pp, zz, images,
                                         'reference' if system == 'Base' else 'exemplar_injector')
            for r in rr:
                raw.append(dict(r, condition=condition, system=system))
            summaries[condition][system], items[condition][system] = ss, qq
    columns = [(s, e) for s in ('Base', 'CARES', 'CARES_advantage_over_Base')
               for e in ('open_em', 'open_recall')]
    matrix, clusters = [], []
    for q in sorted(gold):
        vector = []
        for s, e in columns:
            def value(c):
                if s == 'CARES_advantage_over_Base':
                    return items[c]['CARES'][q][e] - items[c]['Base'][q][e]
                return items[c][s][q][e]
            vector.append(value('original') - value('shuffled'))
        matrix.append(vector)
        clusters.append(images[q])
    paired = cr.cluster_inference(matrix, clusters, replicates=replicates, seed=PROTOCOL['seed'])
    paired = [dict(r, system=s, endpoint=e, direction='original minus shuffled')
              for (s, e), r in zip(columns, paired)]
    changes = {}
    for s in ('Base', 'CARES'):
        raw_change, normalized_change = [], []
        for q in sorted(gold):
            heads = ('0',) if s == 'Base' else HEADS
            a = [data['original']['base'][q]] if s == 'Base' else [data['original']['predictions'][h][q] for h in heads]
            b = [data['shuffled']['base'][q]] if s == 'Base' else [data['shuffled']['predictions'][h][q] for h in heads]
            raw_change.append(statistics.fmean(float(x != y) for x, y in zip(a, b)))
            normalized_change.append(statistics.fmean(float(cr.normalize_answer(x) != cr.normalize_answer(y)) for x, y in zip(a, b)))
        changes[s] = {'raw_answer_change_rate': statistics.fmean(raw_change),
                      'normalized_answer_change_rate': statistics.fmean(normalized_change),
                      'interpretation': 'descriptive response sensitivity, not necessarily loss of correctness'}
    return {'summaries': summaries, 'items': items, 'raw': raw, 'paired': paired, 'answer_changes': changes}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(data, label):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON key: ' + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('nonfinite JSON number: ' + value)
    try:
        value = json.loads(data.decode('utf8'), object_pairs_hook=pairs, parse_constant=invalid)
        if not isinstance(value, dict):
            raise ValueError('JSON object required')
        return value
    except (UnicodeError, ValueError) as error:
        raise ValueError(str(label) + ': ' + str(error)) from error


def _jsonl(data, label):
    if not data or not data.endswith(b'\n'):
        raise ValueError(str(label) + ': empty/incomplete JSONL stream')
    result = []
    for number, line in enumerate(data.splitlines(keepends=True), 1):
        if not line.strip():
            raise ValueError(str(label) + ': blank JSONL row')
        result.append((_json(line, f'{label}:{number}'), line))
    return result


def _path(path):
    raw = Path(path).absolute()
    for check in (raw, *raw.parents):
        if check.is_symlink() or getattr(check, 'is_junction', lambda: False)():
            raise ValueError('linked path forbidden: ' + str(check))
    return raw.resolve()


def _relative(name):
    if (not isinstance(name, str) or not name or '\\' in name or ':' in name
            or PurePosixPath(name).is_absolute()
            or any(x in {'', '.', '..'} for x in name.split('/'))):
        raise ValueError('unsafe manifest path')
    return name


def _read(path, role, entries, expected=_NO_EXPECTED_HASH):
    if expected is not _NO_EXPECTED_HASH and (type(expected) is not str or not cr.SHA_RE.fullmatch(expected)):
        raise ValueError('expected source hash must be a lowercase SHA256 string: ' + role)
    path = _path(path)
    data = path.read_bytes()
    sha = _sha(data)
    if expected is not _NO_EXPECTED_HASH and sha != expected:
        raise ValueError('source hash mismatch: ' + role)
    entries[str(path)] = dict(path=str(path), role=role, bytes=len(data), sha256=sha)
    return data


def _predictions(data, expected_ids, label):
    result, raw = {}, {}
    fields = {'task_id', 'pred', 'seconds', 'peak_allocated_mib', 'peak_reserved_mib'}
    for row, line in _jsonl(data, label):
        if set(row) != fields or not cr.SHA_RE.fullmatch(str(row.get('task_id', ''))):
            raise ValueError(label + ': prediction schema/identity mismatch')
        task = row['task_id']
        if task in result:
            raise ValueError(label + ': duplicate prediction task_id')
        if type(row['pred']) is not str:
            raise ValueError(label + ': prediction must be a string')
        for name in fields - {'task_id', 'pred'}:
            if type(row[name]) not in {int, float} or not math.isfinite(row[name]) or row[name] < 0:
                raise ValueError(label + ': invalid generation telemetry')
        result[task], raw[task] = row, line
    if set(result) != set(expected_ids):
        raise ValueError(label + ': exact task population mismatch')
    return result, raw


def _preflight_completion(prediction_runs):
    if set(prediction_runs) != set(PROTOCOL['datasets']):
        raise ValueError('all three registered dataset completions are required')
    for dataset in PROTOCOL['datasets']:
        root = _path(prediction_runs[dataset])
        if (root/'FAILED.json').exists():
            raise ValueError('FAILED run is not a complete scoring input: ' + dataset)
        required = ('PROVENANCE.json', 'OUTPUT_SHA256.json', 'resumed_COMPLETE.json',
                    'resumed_STARTED.json', 'full_assignments.jsonl', 'predictions.jsonl') if dataset == 'pathvqa' else (
                        'COMPLETE.json', 'STARTED.json', 'predictions.jsonl')
        if any(not _path(root/name).is_file() for name in required):
            raise ValueError('complete input files missing: ' + dataset)


def _package_inputs(package, entries):
    package = _path(package)
    manifest = _json(_read(package/'MANIFEST.json', 'original package manifest', entries, PACKAGE_SHA), 'MANIFEST')
    if (manifest.get('protocol') != 'CARES_JBHI_revision_20261103_r1'
            or manifest.get('condition') != 'fixed-exemplar generator-image control'
            or manifest.get('query_gold_exported') is not False
            or manifest.get('modality_matched') is not False
            or manifest.get('test_driven_configuration_selection') is not False
            or set(manifest.get('datasets', {})) != set(PROTOCOL['datasets'])):
        raise ValueError('original package protocol mismatch')
    for name, value in manifest['files'].items():
        _relative(name)
        if not cr.SHA_RE.fullmatch(str(value)):
            raise ValueError('invalid package file hash')
    _read(package/'generator_control.py', 'frozen inference worker', entries,
          manifest['files']['generator_control.py'])
    result = {}
    for dataset, expected in EXPECTED_DATASETS.items():
        if any(manifest['datasets'][dataset].get(k) != v for k, v in expected.items()):
            raise ValueError('frozen dataset population mismatch: ' + dataset)
        job = dataset + '_shuffle'
        spec = manifest['jobs'][job]
        task_name, assignment_name = dataset+'_shuffle_tasks.jsonl', dataset+'_shuffle_assignments.jsonl'
        if (spec != dict(tasks=task_name, expected_tasks=expected['physical_shuffle_calls'],
                         logical_assignments=expected['logical_predictions'], condition='generator_image_shuffled')):
            raise ValueError('registered shuffle job mismatch')
        task_bytes = _read(package/task_name, dataset+':tasks', entries, manifest['files'][task_name])
        assignment_bytes = _read(package/assignment_name, dataset+':assignments', entries, manifest['files'][assignment_name])
        donor_name = dataset+'_donors.json'
        donors = _json(_read(package/donor_name, dataset+':fixed donors', entries, manifest['files'][donor_name]), donor_name)
        tasks = {}
        for row, _ in _jsonl(task_bytes, task_name):
            if set(row) != {'task_id', 'image_sha256', 'image', 'prompt', 'prompt_sha256'}:
                raise ValueError('unregistered task schema')
            if (not all(type(row[k]) is str for k in row)
                    or not cr.SHA_RE.fullmatch(row['image_sha256'])
                    or row['image'] != 'images/'+row['image_sha256']
                    or manifest['files'].get(row['image']) != row['image_sha256']
                    or row['prompt_sha256'] != _sha(row['prompt'].encode('utf8'))
                    or row['task_id'] != _sha((row['image_sha256']+'\n'+row['prompt_sha256']).encode('utf8'))):
                raise ValueError('task prompt/image identity mismatch')
            if row['task_id'] in tasks:
                raise ValueError('duplicate physical task')
            tasks[row['task_id']] = row
        if len(tasks) != expected['physical_shuffle_calls']:
            raise ValueError('physical task cardinality mismatch')
        assignments = [r for r, _ in _jsonl(assignment_bytes, assignment_name)]
        images, assigned = {}, {}
        fields = {'qid', 'system', 'fold', 'injected', 'donor_qid',
                  'original_image_sha256', 'image_sha256', 'task_id'}
        for a in assignments:
            if (set(a) != fields or type(a['qid']) is not str or not a['qid']
                    or a['system'] not in {'Base', 'CARES'} or type(a['fold']) is not int
                    or a['fold'] not in {0, 1, 2} or type(a['injected']) is not bool
                    or a['task_id'] not in tasks
                    or not cr.SHA_RE.fullmatch(str(a['original_image_sha256']))):
                raise ValueError('unregistered assignment schema/identity')
            key = (a['qid'], a['system'], a['fold'])
            if key in assigned:
                raise ValueError('duplicate assignment identity')
            assigned[key] = a
            old = images.setdefault(a['qid'], a['original_image_sha256'])
            if old != a['original_image_sha256']:
                raise ValueError('query image inconsistent across heads')
        qids = set(images)
        required = {(q, 'Base', 0) for q in qids} | {(q, 'CARES', h) for q in qids for h in (0, 1, 2)}
        if (set(assigned) != required or len(qids) != expected['n_open_qids']
                or len(assignments) != expected['logical_predictions']
                or len(set(images.values())) != expected['n_image_content_clusters']
                or set(donors) != qids or {a['task_id'] for a in assignments} != set(tasks)):
            raise ValueError('assignment head/QID/image population mismatch')
        image_mapping = {}
        for a in assignments:
            q = a['qid']
            donor = donors[q]
            if (donor not in images or a['donor_qid'] != donor
                    or a['image_sha256'] != images[donor] or images[donor] == images[q]
                    or tasks[a['task_id']]['image_sha256'] != images[donor]):
                raise ValueError('fixed donor mapping mismatch')
            if image_mapping.setdefault(images[q], images[donor]) != images[donor]:
                raise ValueError('same query image has different donor images')
            if a['system'] == 'Base' and a['injected']:
                raise ValueError('Base cannot be injected')
            if not a['injected'] and a['task_id'] != assigned[q, 'Base', 0]['task_id']:
                raise ValueError('rejected CARES must share shuffled Base task')
        if set(image_mapping) != set(image_mapping.values()):
            raise ValueError('donor mapping is not a permutation of image contents')
        result[dataset] = dict(tasks=tasks, assignments=assignments, assignment_bytes=assignment_bytes,
                               task_bytes=task_bytes, donors=donors, images=images)
    return manifest, result


def _direct_predictions(root, dataset, tasks, entries):
    marker = _json(_read(root/'COMPLETE.json', dataset+':COMPLETE', entries), 'COMPLETE')
    started = _json(_read(root/'STARTED.json', dataset+':STARTED', entries), 'STARTED')
    if type(marker.get('rows')) is not int:
        raise ValueError('completion rows must be an integer')
    data = _read(root/'predictions.jsonl', dataset+':predictions', entries, marker.get('predictions_sha256'))
    predictions, _ = _predictions(data, list(tasks), dataset)
    validate_completion(marker, started, predictions, list(tasks), dataset+'_shuffle', PACKAGE_SHA, _sha(data))
    return predictions


def _union_predictions(root, inputs, manifest, entries):
    inventory = _json(_read(root/'OUTPUT_SHA256.json', 'Path union inventory', entries), 'union inventory')
    names = {'predictions.jsonl', 'full_assignments.jsonl', 'PROVENANCE.json',
             'resumed_STARTED.json', 'resumed_COMPLETE.json'}
    if (set(inventory) != names
            or any(type(v) is not str or not cr.SHA_RE.fullmatch(v) for v in inventory.values())
            or {p.name for p in root.iterdir()} != names | {'OUTPUT_SHA256.json'}):
        raise ValueError('union output inventory mismatch')
    contents = {name: _read(root/name, 'Path union:'+name, entries, inventory[name]) for name in sorted(names)}
    provenance = _json(contents['PROVENANCE.json'], 'union provenance')
    task_ids = list(inputs['tasks'])
    completed, resumed = task_ids[:PARTIAL_ROWS], task_ids[PARTIAL_ROWS:]
    if (provenance.get('schema') != 'CARES_completion_union_r1'
            or provenance.get('job') != 'pathvqa_shuffle'
            or provenance.get('counts') != dict(original=len(task_ids), completed=PARTIAL_ROWS,
                                               resumed=len(resumed), merged=len(task_ids))
            or provenance.get('original_task_ids') != task_ids
            or provenance.get('completed_task_ids') != completed
            or provenance.get('resumed_task_ids') != resumed
            or provenance.get('conservation') != dict(disjoint=True, exact_union=True)
            or provenance.get('task_sources') != {t: 'partial' if t in set(completed) else 'resumed' for t in task_ids}
            or provenance.get('prediction_content_selection') is not False
            or provenance.get('scientifically_scored') is not False):
        raise ValueError('union provenance/conservation/counts mismatch')
    hashes = provenance.get('source_hashes', {})
    expected_hashes = dict(original_manifest_sha256=PACKAGE_SHA,
        original_tasks_sha256=_sha(inputs['task_bytes']),
        original_assignments_sha256=_sha(inputs['assignment_bytes']),
        worker_sha256=manifest['files']['generator_control.py'],
        partial_predictions_sha256=PARTIAL_SHA,
        partial_started_sha256=PARTIAL_STARTED_SHA, partial_failed_sha256=PARTIAL_FAILED_SHA,
        build_receipt_sha256=RESUME_BUILD_SHA,
        resume_manifest_sha256=RESUME_MANIFEST_SHA,
        resumed_started_sha256=_sha(contents['resumed_STARTED.json']),
        resumed_complete_sha256=_sha(contents['resumed_COMPLETE.json']),
        merged_predictions_sha256=_sha(contents['predictions.jsonl']))
    if (set(hashes) != set(expected_hashes) | {'resumed_predictions_sha256'}
            or any(hashes.get(k) != v for k, v in expected_hashes.items())
            or any(type(v) is not str or not cr.SHA_RE.fullmatch(v) for v in hashes.values())
            or contents['full_assignments.jsonl'] != inputs['assignment_bytes']):
        raise ValueError('union source provenance hash mismatch')
    predictions, raw = _predictions(contents['predictions.jsonl'], task_ids, 'union predictions')
    if list(predictions) != task_ids:
        raise ValueError('union predictions not in original task order')
    partial_sha = _sha(b''.join(raw[t] for t in completed))
    resumed_sha = _sha(b''.join(raw[t] for t in resumed))
    if partial_sha != PARTIAL_SHA or resumed_sha != hashes.get('resumed_predictions_sha256'):
        raise ValueError('union partial/resumed byte stream hash mismatch')
    marker = _json(contents['resumed_COMPLETE.json'], 'resumed COMPLETE')
    started = _json(contents['resumed_STARTED.json'], 'resumed STARTED')
    if type(marker.get('rows')) is not int:
        raise ValueError('resumed completion rows must be an integer')
    validate_completion(marker, started, {t: predictions[t] for t in resumed}, resumed,
                        'pathvqa_shuffle', RESUME_MANIFEST_SHA, resumed_sha)
    return predictions


def _prepare(*, package, original_scores, prediction_runs):
    # Check ALL completion presences before opening ANY prediction stream.
    _preflight_completion(prediction_runs)
    entries = {}
    manifest, inputs = _package_inputs(package, entries)
    for dataset in PROTOCOL['datasets']:
        root = _path(prediction_runs[dataset])
        item = inputs[dataset]
        item['predictions'] = (_union_predictions(root, item, manifest, entries)
            if dataset == 'pathvqa' else _direct_predictions(root, dataset, item['tasks'], entries))
    original_scores = _path(original_scores)
    marker = _json(_read(original_scores/'COMPLETE.json', 'archived original COMPLETE', entries,
                         ORIGINAL_COMPLETE_SHA), 'original COMPLETE')
    if (marker.get('status') != 'complete' or marker.get('runner_sha256') != CPU_SHA
            or marker.get('outputs', {}).get('items_by_head.csv') != ORIGINAL_CSV_SHA):
        raise ValueError('archived original scorer/CSV identity mismatch')
    # Binary hashing only here: no decoding/parsing of gold-bearing original CSV.
    original_path = _path(original_scores/'items_by_head.csv')
    original_entry = cr.source_entry(original_path, 'archived original predictions with gold (opaque until score)')
    if original_entry['sha256'] != ORIGINAL_CSV_SHA:
        raise ValueError('archived original CSV hash mismatch')
    entries[str(original_path)] = original_entry
    for path, role in ((Path(__file__), 'generator scoring runner'),
                       (LIB/'cpu_revision.py', 'canonical CPU library'),
                       (cr.CANONICAL_SCORER, 'canonical normalization/recall')):
        entry = cr.source_entry(_path(path), role)
        entries[entry['path']] = entry
    registry = dict(schema='CARES_generator_score_freeze_r1', scoring_performed=False,
        original_csv_parsed=False, protocol=PROTOCOL,
        runner_sha256=cr.sha256_file(__file__),
        paths=dict(package=str(_path(package)), original_scores=str(original_scores),
                   prediction_runs={d: str(_path(p)) for d, p in prediction_runs.items()}),
        datasets={d: dict(task_ids=list(x['tasks']), qids=sorted(x['images']),
                          rows=len(x['predictions']), n_image_clusters=len(set(x['images'].values())),
                          logical_assignments=len(x['assignments']),
                          donor_mapping_sha256=cr.object_sha(x['donors']),
                          image_membership_sha256=cr.object_sha(x['images'])) for d, x in inputs.items()},
        sources=sorted(entries.values(), key=lambda x: x['path']))
    cr.verify_frozen_sources(registry)
    return inputs, registry


def _output(path, inputs=()):
    result = _path(path)
    if not result.is_relative_to(HERE) or result == HERE:
        raise ValueError('output must be inside the isolated generator_score_r1 directory')
    for source in inputs:
        source = _path(source)
        if result == source or result.is_relative_to(source) or source.is_relative_to(result):
            raise ValueError('output/input directories must be disjoint; overlap forbidden')
    return result


def freeze(*, package, original_scores, prediction_runs, output):
    """Validate complete predictions and freeze identities, never decode gold."""
    output = _output(output, [package, original_scores, *prediction_runs.values()])
    if output.exists():
        raise FileExistsError('freeze output already exists: ' + str(output))
    _, registry = _prepare(package=package, original_scores=original_scores,
                           prediction_runs=prediction_runs)
    output.mkdir(parents=True, exist_ok=False)
    registry['created_utc'] = datetime.now(timezone.utc).isoformat()
    cr.write_json(output/'FREEZE.json', registry)
    return output


def score(run_dir, receipt):
    """Consume a review-bound frozen input exactly once; never resume scoring."""
    run_dir = _output(run_dir)
    event_root = _output(SCORE_EVENT_ROOT)
    if event_root.exists():
        raise FileExistsError('exact-once score event already consumed; preserve this attempt')
    if (run_dir/'SCORE_STARTED.json').exists() or (run_dir/'scores').exists():
        raise FileExistsError('exact-once score already started; preserve this attempt')
    freeze_path = run_dir/'FREEZE.json'
    registry = _json(freeze_path.read_bytes(), 'FREEZE')
    review = _json(_path(receipt).read_bytes(), 'independent review')
    if (review.get('status') != 'approved' or not str(review.get('reviewer', '')).strip()
            or review.get('runner_sha256') != cr.sha256_file(__file__)
            or review.get('freeze_sha256') != cr.sha256_file(freeze_path)):
        raise ValueError('independent review must approve exact runner/freeze hashes')
    if registry.get('protocol') != PROTOCOL or registry.get('runner_sha256') != cr.sha256_file(__file__):
        raise ValueError('frozen runner/protocol changed')
    cr.verify_frozen_sources(registry)
    inputs, rebuilt = _prepare(**registry['paths'])
    expected = dict(registry)
    expected.pop('created_utc', None)
    if rebuilt != expected:
        raise ValueError('reconstructed frozen identities differ')
    # An experiment-wide exclusive directory prevents a second freeze path from
    # silently creating another score event. A crash leaves this gate consumed.
    event_root.mkdir(parents=True, exist_ok=False)
    started = dict(status='started', run_dir=str(run_dir),
        freeze_sha256=cr.sha256_file(freeze_path), runner_sha256=cr.sha256_file(__file__),
        review_sha256=cr.sha256_file(receipt), created_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(), numpy=cr.np.__version__,
        protocol=PROTOCOL, retry_policy='terminal even on failure; no automatic retry')
    cr.write_json(event_root/'SCORE_STARTED.json', started)
    cr.write_json(run_dir/'SCORE_STARTED.json', started)
    output = run_dir/'scores'
    try:
        output.mkdir(exist_ok=False)
        cr.write_json(output/'REVIEW_RECEIPT.json', review)
        original_path = Path(registry['paths']['original_scores'])/'items_by_head.csv'
        # First semantic access to benchmark labels occurs only AFTER durable start.
        with original_path.open(encoding='utf8', newline='') as handle:
            reader = csv.DictReader(handle)
            required = {'dataset', 'system', 'qid', 'head', 'image_sha256', 'answer', 'base_pred', 'pred', 'gate'}
            if not required.issubset(reader.fieldnames or ()) or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError('original CSV schema invalid')
            original = [row for row in reader if row['system'] in {'Base', 'CARES'}]
        reconstructed = {}
        for dataset in PROTOCOL['datasets']:
            item = inputs[dataset]
            data = reconstruct(original, item['assignments'], item['predictions'], dataset=dataset,
                               expected_qids=EXPECTED_DATASETS[dataset]['n_open_qids'])
            if sorted(data['gold']) != registry['datasets'][dataset]['qids'] or data['images'] != item['images']:
                raise ValueError('original CSV and frozen OPEN/image membership mismatch')
            reconstructed[dataset] = data
        summaries, comparisons, answer_changes, raw, qid_rows, membership = {}, {}, {}, [], [], []
        for dataset, data in reconstructed.items():
            result = compute(data, replicates=PROTOCOL['bootstrap_replicates'])
            summaries[dataset], answer_changes[dataset] = result['summaries'], result['answer_changes']
            raw.extend(dict(dataset=dataset, **r) for r in result['raw'])
            for condition, systems in result['items'].items():
                for system, rows in systems.items():
                    qid_rows.extend(dict(dataset=dataset, condition=condition, system=system, **r) for r in rows.values())
            for r in result['paired']:
                key = dataset+'|'+r['system']+'|'+r['endpoint']
                comparisons[key] = dict(dataset=dataset, **r)
            membership.extend(dict(dataset=dataset, qid=q, image_sha256=data['images'][q],
                donor_qid=data['donors'][q][0], donor_image_sha256=data['donors'][q][1]) for q in sorted(data['gold']))
        if len(comparisons) != PROTOCOL['holm_family_size']:
            raise ValueError('fixed 18-comparison family incomplete')
        adjusted = cr.holm({k: r['p_value'] for k, r in comparisons.items()})
        for key, row in comparisons.items():
            row.update(p_holm=adjusted[key], holm_family_size=PROTOCOL['holm_family_size'])
        cr.verify_frozen_sources(registry)
        cr.write_csv(output/'items_by_head.csv', raw)
        cr.write_csv(output/'items_by_qid.csv', qid_rows)
        cr.write_csv(output/'image_membership.csv', membership)
        cr.write_json(output/'metrics.json', summaries)
        cr.write_json(output/'paired_comparisons.json', comparisons)
        cr.write_json(output/'answer_changes.json', answer_changes)
        cr.write_json(output/'COMPLETE.json', dict(status='complete',
            freeze_sha256=cr.sha256_file(freeze_path), runner_sha256=cr.sha256_file(__file__),
            score_started_sha256=cr.sha256_file(run_dir/'SCORE_STARTED.json'), protocol=PROTOCOL,
            outputs={p.name: cr.sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()}))
        return output
    except BaseException as error:
        cr.write_json(run_dir/'SCORE_FAILED.json', dict(status='failed', error=type(error).__name__,
            message=str(error), retry_policy='do not retry or overwrite; independent review required'))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('freeze', help='all-complete, label-blind validation; no gold parsing/scoring')
    for name in ('package', 'original-scores', 'vqarad-run', 'slake-run', 'pathvqa-union', 'output'):
        prepare.add_argument('--'+name, type=Path, required=True)
    scoring = commands.add_parser('score', help='exact-once canonical score after independent hash-bound review')
    scoring.add_argument('--run-dir', type=Path, required=True)
    scoring.add_argument('--review-receipt', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'freeze':
        result = freeze(package=args.package, original_scores=args.original_scores,
            prediction_runs=dict(vqarad=args.vqarad_run, slake=args.slake_run, pathvqa=args.pathvqa_union), output=args.output)
    else:
        result = score(args.run_dir, args.review_receipt)
    print(json.dumps(dict(command=args.command, output=str(result), scoring_performed=args.command == 'score')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
