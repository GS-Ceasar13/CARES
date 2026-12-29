#!/usr/bin/env python3
"""Frozen gate diagnostics. No fit, calibration-map fit, or threshold selection.

freeze: provenance/identity checks and portable input construction only.
score: new correctness computations, requiring exact independent approval.
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import sys
import tarfile

HERE = Path(__file__).resolve().parent
LIB = HERE/'lib/revision_20261103'
sys.path.insert(0, str(LIB if LIB.is_dir() else HERE.parent))
import cpu_revision as cr
import numpy as np

DATASETS = ('vqarad', 'slake', 'pathvqa')
HEADS = ('0', '1', '2')
RANKINGS = ('risk_score', 'question_mean', 'joint_similarity')
CI_KEYS = ('accepted_gain', 'accepted_harm', 'rejected_gain', 'rejected_harm', 'cares_minus_always', 'oracle_minus_cares', 'coverage')
B1 = Path('Med_DVI/revision_20261103/runs/20261103T140518Z_407e6556')
CONFIRM = Path('Med_DVI/jbhi_xalign_confirm_20260719')


def strict_labels(answer, plain, injected):
    b = int(cr.normalize_answer(plain) == cr.normalize_answer(answer))
    a = int(cr.normalize_answer(injected) == cr.normalize_answer(answer))
    br, ar = cr.open_recall(plain, answer), cr.open_recall(injected, answer)
    return dict(base_em=b, candidate_em=a, base_recall=br, candidate_recall=ar,
                strict_gain=(1-b)*a, strict_harm=b*(1-a),
                proxy_gain=int(.5*a+.5*ar > .5*b+.5*br+1e-12),
                proxy_harm=int((b or br >= .999) and not (a or ar >= .999)))


def validate_rows(rows):
    if not rows:
        raise ValueError('empty diagnostic rows')
    seen, qheads, images = set(), defaultdict(set), {}
    for r in rows:
        key = (r['qid'], r['head'])
        if key in seen:
            raise ValueError('duplicate QID/head')
        seen.add(key)
        qheads[r['qid']].add(r['head'])
        if r['qid'] in images and images[r['qid']] != r['image_sha256']:
            raise ValueError('inconsistent image identity within QID')
        images[r['qid']] = r['image_sha256']
        if not cr.SHA_RE.fullmatch(str(r['image_sha256'])):
            raise ValueError('invalid image-content identity')
        if type(r['selected']) is not bool or r['base_em'] not in (0, 1) or r['candidate_em'] not in (0, 1):
            raise ValueError('binary outcomes and Boolean selection required')
    if len({len(v) for v in qheads.values()}) != 1:
        raise ValueError('unequal head count per QID')
    return images


def contributions(r):
    b, a, g = r['base_em'], r['candidate_em'], int(r['selected'])
    gain, harm = (1-b)*a, b*(1-a)
    return dict(accepted_gain=g*gain, accepted_harm=g*harm,
                rejected_gain=(1-g)*gain, rejected_harm=(1-g)*harm,
                cares_minus_always=(1-g)*(b-a),
                oracle_minus_cares=g*harm+(1-g)*gain, coverage=g)


def decomposition(rows):
    images = validate_rows(rows)
    n = len(rows)
    out = dict(n_decisions=n, n_qids=len(images), n_images=len(set(images.values())),
               accepted_count=sum(r['selected'] for r in rows))
    out['rejected_count'] = n-out['accepted_count']
    for prefix, gate in [('accepted', True), ('rejected', False)]:
        selected = [r for r in rows if r['selected'] == gate]
        for b, a in ((0, 0), (0, 1), (1, 0), (1, 1)):
            out['%s_t%d%d' % (prefix, b, a)] = sum(r['base_em'] == b and r['candidate_em'] == a for r in selected)
        count = len(selected)
        for event, transition in [('gain', '01'), ('harm', '10')]:
            out['conditional_%s_%s' % (prefix, event)] = out[prefix+'_t'+transition]/count if count else None
    for key in CI_KEYS:
        out[key] = statistics.fmean(contributions(r)[key] for r in rows)
    out['base_em'] = statistics.fmean(r['base_em'] for r in rows)
    out['always_em'] = statistics.fmean(r['candidate_em'] for r in rows)
    out['cares_em'] = out['base_em']+out['accepted_gain']-out['accepted_harm']
    out['oracle_em'] = statistics.fmean(max(r['base_em'], r['candidate_em']) for r in rows)
    by_head = defaultdict(list)
    for r in rows:
        by_head[r['head']].append(r)
    oracle_total = 0
    for subset in by_head.values():
        k = sum(r['selected'] for r in subset)
        gain = sum((1-r['base_em'])*r['candidate_em'] for r in subset)
        harm = sum(r['base_em']*(1-r['candidate_em']) for r in subset)
        oracle_total += sum(r['base_em'] for r in subset)+min(k, gain)-max(0, k-(len(subset)-harm))
    out['oracle_em_at_original_k'] = oracle_total/n
    out['oracle_exact_k_minus_cares'] = out['oracle_em_at_original_k']-out['cares_em']
    if not math.isclose(out['cares_minus_always'], out['cares_em']-out['always_em'], abs_tol=1e-12):
        raise ValueError('rejected transition decomposition identity failed')
    return out


def rank_metrics(labels, scores):
    if not labels or len(labels) != len(scores) or any(y not in (0, 1) for y in labels) or any(not math.isfinite(s) for s in scores):
        raise ValueError('finite paired scores and binary labels required')
    ordered = sorted(zip(scores, labels), reverse=True)
    pos, n = sum(labels), len(labels)
    neg, seen, tp, ap, wins, i = n-pos, 0, 0, 0., 0., 0
    while i < n:
        j = i+1
        while j < n and ordered[j][0] == ordered[i][0]:
            j += 1
        block_pos = sum(y for _, y in ordered[i:j])
        block_neg = j-i-block_pos
        # Current positive beats negatives in later lower-scored blocks.
        wins += block_pos*(neg-(seen-tp)-block_neg+.5*block_neg)
        seen += j-i
        tp += block_pos
        if pos:
            ap += block_pos/pos*(tp/seen)
        i = j
    return dict(n=n, positives=pos, prevalence=pos/n,
                roc_auc=wins/(pos*neg) if pos and neg else None,
                average_precision=ap if pos else None)


def reliability(scores, labels):
    stats = rank_metrics(labels, scores)
    if any(not 0 <= p <= 1 for p in scores):
        raise ValueError('reliability requires raw scores in [0,1]')
    bins, n, ece = [], len(labels), 0.
    for j in range(10):
        indices = [i for i, p in enumerate(scores) if min(9, int(p*10)) == j]
        p = statistics.fmean(scores[i] for i in indices) if indices else None
        y = statistics.fmean(labels[i] for i in indices) if indices else None
        if indices:
            ece += len(indices)/n*abs(p-y)
        bins.append(dict(bin=j, lower=j/10, upper=(j+1)/10, n=len(indices), mean_score=p, event_rate=y))
    prevalence = stats['prevalence']
    stats.update(brier=statistics.fmean((p-y)**2 for p, y in zip(scores, labels)),
                 empirical_constant_brier=prevalence*(1-prevalence), ece10=ece,
                 mean_score=statistics.fmean(scores))
    return stats, bins


def coverage_curve(rows, score_key):
    validate_rows(rows)
    if score_key not in RANKINGS or len({r['head'] for r in rows}) != 1:
        raise ValueError('predeclared input-only ranking and one head required')
    if any(not math.isfinite(r[score_key]) for r in rows):
        raise ValueError('finite input rank scores required')
    order = sorted(rows, key=lambda r: (-r[score_key], r['qid']))
    n = len(rows)
    em = sum(r['base_em'] for r in rows)
    recall = math.fsum(r['base_recall'] for r in rows)
    wf, gain, curve = 0, 0, []
    for k in range(n+1):
        if k:
            r = order[k-1]
            em += r['candidate_em']-r['base_em']
            recall += r['candidate_recall']-r['base_recall']
            wf += r['base_em']*(1-r['candidate_em'])
            gain += (1-r['base_em'])*r['candidate_em']
        curve.append(dict(k=k, n=n, last_qid=order[k-1]['qid'] if k else '',
                          coverage=k/n, open_em=em/n, open_recall=recall/n,
                          wrong_flip=wf/n, correction=gain/n, net=(gain-wf)/n,
                          conditional_wrong_flip=wf/k if k else None,
                          conditional_correction=gain/k if k else None))
    return curve


def cluster_intervals(rows, *, replicates=20000, seed=20261104):
    images = validate_rows(rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['qid']].append(contributions(r))
    qids = sorted(grouped)
    matrix = [[statistics.fmean(r[k] for r in grouped[q]) for k in CI_KEYS] for q in qids]
    result = cr.cluster_inference(matrix, [images[q] for q in qids], replicates=replicates, seed=seed)
    keep = ('estimate', 'ci95', 'n_qids', 'n_clusters', 'bootstrap_replicates', 'ci_semantics')
    return {key: {k: value[k] for k in keep} for key, value in zip(CI_KEYS, result)}


def require_review(receipt, root):
    root = Path(root)
    if receipt.get('status') != 'approved' or not str(receipt.get('reviewer', '')).strip():
        raise ValueError('independent approved reviewer receipt required')
    for key, name in [('runner_sha256', 'gate_diagnosis.py'), ('protocol_sha256', 'PROTOCOL.json'), ('freeze_sha256', 'FREEZE.json')]:
        if not (root/name).is_file() or receipt.get(key) != cr.sha256_file(root/name):
            raise ValueError('review receipt does not bind exact '+name)
    return receipt


def verify_bundle(root):
    root = Path(root).resolve()
    registry = json.loads((root/'FREEZE.json').read_text(encoding='utf8'))
    for relative, expected in registry['payloads'].items():
        path = (root/relative).resolve()
        if root not in path.parents or not path.is_file() or cr.sha256_file(path) != expected:
            raise ValueError('payload identity or path invalid: '+relative)
    return registry


def _write_jsonl(path, rows):
    with Path(path).open('x', encoding='utf8', newline='\n') as handle:
        for row in rows:
            handle.write(cr.canonical_bytes(row).decode('utf8'))


def _read_jsonl(path):
    with Path(path).open(encoding='utf8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _policy_check(row, *, tolerance=0.):
    for key in ('p_gain', 'p_harm', 'risk_score', 'lambda_harm', 'threshold', 'question_mean', 'joint_similarity'):
        if type(row[key]) not in (int, float) or not math.isfinite(row[key]):
            raise ValueError('invalid policy field: '+key)
    if not 0 <= row['p_gain'] <= 1 or not 0 <= row['p_harm'] <= 1:
        raise ValueError('raw sigmoid score out of bounds')
    if not math.isclose(row['risk_score'], row['p_gain']-row['lambda_harm']*row['p_harm'], abs_tol=1e-6):
        raise ValueError('risk score algebra differs')
    if type(row['selected']) is not bool or row['selected'] != (row['risk_score'] >= row['threshold']-tolerance):
        raise ValueError('original selected gate differs from threshold')


def freeze(workspace, output):
    """No normalization, scoring, calibration metrics or curve analysis here."""
    workspace, output = Path(workspace).resolve(), Path(output).resolve()
    if HERE not in output.parents or output.exists():
        raise ValueError('new output must be inside isolated gate_diagnosis_r2 directory')
    protocol = json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf8'))
    b1 = workspace/B1
    b1reg = json.loads((b1/'FREEZE.json').read_text(encoding='utf8'))
    cr.verify_frozen_sources(b1reg)
    b1complete = json.loads((b1/'scores/COMPLETE.json').read_text(encoding='utf8'))
    if b1complete.get('status') != 'complete':
        raise ValueError('B1 complete receipt missing')
    sources = {e['path']: e for e in b1reg['sources']}
    def register(path, role):
        entry = cr.source_entry(path, role)
        sources[entry['path']] = entry
        return entry
    for name in ('items_by_head.csv', 'metrics.json'):
        path = b1/'scores'/name
        if cr.sha256_file(path) != b1complete['outputs'][name]:
            raise ValueError('B1 output hash mismatch')
        register(path, 'B1 canonical scored '+name)
    for name in ('FREEZE.json', 'scores/COMPLETE.json', 'scores/REVIEW_RECEIPT.json'):
        register(b1/name, 'B1 lineage '+name)
    b4 = workspace/'Med_DVI/revision_20261103/ablation_replay_r1/results_nlp_r1/scores'
    b4complete = json.loads((b4/'COMPLETE.json').read_text(encoding='utf8'))
    for name in ('metrics.json', 'B1_NUMERICAL_PARITY.json'):
        if cr.sha256_file(b4/name) != b4complete['outputs'][name]:
            raise ValueError('B4 reference hash mismatch')
        register(b4/name, 'B4 prior reference '+name)
    register(b4/'COMPLETE.json', 'B4 completion reference')
    indexed = {ds: {} for ds in DATASETS}
    with (b1/'scores/items_by_head.csv').open(encoding='utf8', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['system'] not in ('Base', 'Always-Inject', 'CARES'):
                continue
            key = (row['system'], row['head'], row['qid'])
            ds = row['dataset']
            if key in indexed[ds]:
                raise ValueError('duplicate B1 item key')
            indexed[ds][key] = row
    test, audits = [], {}
    entries = {e['role']: e for e in b1reg['sources']}
    for ds in DATASETS:
        items = indexed[ds]
        qids = sorted(q for s, h, q in items if s == 'Base')
        if len(qids) != cr.DATASETS[ds][1] or len(items) != 7*len(qids):
            raise ValueError('B1 OPEN test membership/count mismatch')
        for h in HEADS:
            evidence = cr.read_jsonl(entries[ds+':CARES:'+h+':gate']['path'])
            cr.validate_cares_evidence(evidence, h)
            for q in qids:
                b, a, c = (items[s, hh, q] for s, hh in [('Base', 'single'), ('Always-Inject', h), ('CARES', h)])
                if any(b[k] != x[k] for x in (a, c) for k in ('answer', 'base_pred', 'image_sha256')):
                    raise ValueError('B1 paired identity mismatch')
                policy = evidence[q]['provenance']['risk_gate']
                features = evidence[q]['provenance']['risk_features']
                gate = evidence[q]['expert_applicable']
                if c['gate'] != str(gate) or c['pred'] != (a['pred'] if gate else b['pred']):
                    raise ValueError('frozen CARES/Always/Base raw replay differs')
                row = dict(dataset=ds, qid=q, head=h, image_sha256=b['image_sha256'], answer=b['answer'],
                           plain=b['pred'], injected=a['pred'], cares=c['pred'], atype='OPEN', selected=gate,
                           p_gain=policy['p_gain'], p_harm=policy['p_harm'], risk_score=policy['score'],
                           lambda_harm=policy['lambda_harm'], threshold=policy['threshold'],
                           question_mean=features['question_mean'], joint_similarity=.5*(features['image_mean']+features['question_mean']),
                           reference={s: {k: float(r[k]) for k in cr.ENDPOINTS} for s, r in [('Base', b), ('Always-Inject', a), ('CARES', c)]})
                _policy_check(row)
                test.append(row)
        audits[ds] = dict(test_qids=len(qids), test_decisions=3*len(qids),
                          test_images=len({items['Base', 'single', q]['image_sha256'] for q in qids}))
    closed = workspace/CONFIRM/'closed_b7_20260720'
    old_dir = closed/'train_oof_calibration_v1'
    old_summary = json.loads((old_dir/'train_oof_calibration_summary.json').read_text(encoding='utf8'))
    for relative, expected in old_summary['source_sha256'].items():
        path = workspace/relative
        if cr.sha256_file(path) != expected:
            raise ValueError('old head/OOF score provenance mismatch')
        register(path, 'old OOF source registry')
    for name in ('train_oof_items.jsonl', 'train_oof_calibration_summary.json', 'SHA256SUMS.txt'):
        register(old_dir/name, 'old OOF cached '+name)
    # The old SHA ledger itself is preserved and every listed file is verified.
    for line in (old_dir/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        digest, relative = line.split(None, 1)
        if cr.sha256_file(old_dir/relative.strip()) != digest:
            raise ValueError('old OOF cache checksum ledger mismatch')
    old = {}
    for r in _read_jsonl(old_dir/'train_oof_items.jsonl'):
        key = (r['dataset'], r['qid'])
        if key in old:
            raise ValueError('duplicate training score identity')
        old[key] = r
    train = []
    for ds, expected in zip(DATASETS, (1793, 4919, 19654)):
        op = closed/'train_oof_sources/oof_records'/(ds+'.jsonl')
        fp = workspace/'Med_DVI/xalign_v6_closed_polarity_20260722/inputs/train_oof_v3/folds'/(ds+'.jsonl')
        bp = workspace/CONFIRM/'structural_selected_c1_posthoc_20260724/restore_staging/std_runs_clean_20260718/data'/ds/'train_full.jsonl'
        sp = closed/'oof_risk_summaries'/(ds+'.json')
        records, folds, bank = cr.read_jsonl(op), cr.read_jsonl(fp), cr.read_jsonl(bp)
        summary = json.loads(sp.read_text(encoding='utf8'))
        for path in (op, fp, bp, sp):
            register(path, 'training OOF identity and policy '+ds)
        cr.require_qids(records, folds, 'OOF folds')
        cr.require_qids(records, bank, 'official training bank')
        cr.require_qids(records, {q for d, q in old if d == ds}, 'OOF scores')
        if len(records) != expected:
            raise ValueError('training OOF count mismatch')
        image_fold = {}
        for q, r in records.items():
            score, group = old[ds, q], folds[q]
            if r['fold'] != score['fold'] or r['fold'] != group['fold'] or any(r[k] != bank[q][k] for k in ('answer', 'atype')):
                raise ValueError('training bank/fold join mismatch')
            im = group['image_sha256']
            if not cr.SHA_RE.fullmatch(im) or (im in image_fold and image_fold[im] != r['fold']):
                raise ValueError('training image group crosses folds')
            image_fold[im] = r['fold']
            features = r['features']
            if set(features) != set(cr.FEATURE_KEYS) or any(not math.isfinite(v) for v in features.values()):
                raise ValueError('training feature schema mismatch')
            row = dict(dataset=ds, qid=q, head=str(r['fold']), atype=r['atype'], image_sha256=im,
                       plain=r['plain'], injected=r['injected'], answer=r['answer'],
                       selected=score['selected'], p_gain=score['p_gain'], p_harm=score['p_harm'],
                       risk_score=score['risk_score'], lambda_harm=score['lambda_harm'], threshold=score['threshold'],
                       question_mean=features['question_mean'], joint_similarity=.5*(features['image_mean']+features['question_mean']),
                       old_gain=r['gain'], old_harm=r['harm'], old_plain_exact=r['plain_exact'], old_injected_exact=r['injected_exact'])
            if score['atype'] != r['atype'] or score['gain'] != r['gain'] or score['harm'] != r['harm']:
                raise ValueError('old proxy label cache mismatch')
            _policy_check(row, tolerance=1e-7)
            train.append(row)
        for h in HEADS:
            policy = summary['folds'][h]['selected']
            selected = sorted(r['qid'] for r in train if r['dataset'] == ds and r['head'] == h and r['selected'])
            if selected != policy['injected_qids']:
                raise ValueError('old selected-QID identity mismatch')
            for r in train:
                if r['dataset'] == ds and r['head'] == h and (r['lambda_harm'] != policy['lambda_harm'] or r['threshold'] != policy['threshold']):
                    raise ValueError('old policy threshold/lambda mismatch')
        audits[ds].update(train_rows=expected, train_open=sum(r['atype'] == 'OPEN' for r in records.values()), train_registered_image_groups=len(image_fold))
    for name in ('gate_diagnosis.py', 'PROTOCOL.json', 'test_gate_diagnosis.py'):
        register(HERE/name, 'new diagnostic code/protocol')
    for path in (Path(cr.__file__), cr.CANONICAL_SCORER):
        register(path, 'unchanged reviewed diagnostic dependency')
    # All source identities are rechecked immediately before writing the freeze.
    cr.verify_frozen_sources({'sources': list(sources.values())})
    output.mkdir(parents=True, exist_ok=False)
    (output/'lib/revision_20261103').mkdir(parents=True)
    (output/'lib/jbhi_xalign_confirm_20260719/analysis').mkdir(parents=True)
    for name in ('gate_diagnosis.py', 'PROTOCOL.json', 'test_gate_diagnosis.py'):
        shutil.copyfile(HERE/name, output/name)
    shutil.copyfile(cr.__file__, output/'lib/revision_20261103/cpu_revision.py')
    shutil.copyfile(cr.CANONICAL_SCORER, output/'lib/jbhi_xalign_confirm_20260719/analysis/xalign_metrics.py')
    _write_jsonl(output/'test_inputs.jsonl', test)
    _write_jsonl(output/'train_inputs.jsonl', train)
    cr.write_json(output/'B1_REFERENCE.json', json.loads((b1/'scores/metrics.json').read_text(encoding='utf8')))
    cr.write_json(output/'SOURCE_LEDGER.json', {'sources': list(sources.values()), 'b1_image_validation': b1reg['audit']['image_bytes_validation'],
                  'b1_freeze_sha256': cr.sha256_file(b1/'FREEZE.json'), 'b1_complete': b1complete, 'b4_complete': b4complete,
                  'old_oof_source_sha256': old_summary['source_sha256'], 'no_new_correctness_computation': True})
    payloads = {str(p.relative_to(output)).replace('\\', '/'): cr.sha256_file(p) for p in output.rglob('*') if p.is_file()}
    cr.write_json(output/'FREEZE.json', dict(protocol=protocol, payloads=payloads, audit=audits,
                  created_utc=datetime.now(timezone.utc).isoformat(), source_count=len(sources), scoring_performed=False,
                  environment={'python': platform.python_version(), 'numpy': np.__version__}))
    verify_bundle(output)
    return output


def score(root, receipt_path):
    root = Path(root).resolve()
    receipt = require_review(json.loads(Path(receipt_path).read_text(encoding='utf8')), root)
    freeze_doc = verify_bundle(root)
    protocol = json.loads((root/'PROTOCOL.json').read_text(encoding='utf8'))
    if protocol != freeze_doc['protocol']:
        raise ValueError('protocol differs from freeze')
    output = root/'scores'
    output.mkdir(exist_ok=False)
    try:
        tests, trains = _read_jsonl(root/'test_inputs.jsonl'), _read_jsonl(root/'train_inputs.jsonl')
        for r in tests+trains:
            r.update(strict_labels(r['answer'], r['plain'], r['injected']))
        parity_count = 0
        for r in tests:
            if r['cares'] != (r['injected'] if r['selected'] else r['plain']):
                raise ValueError('raw CARES replay mismatch')
            for method, pred, gate in [('Base', r['plain'], False), ('Always-Inject', r['injected'], True), ('CARES', r['cares'], r['selected'])]:
                e = strict_labels(r['answer'], r['plain'], pred)
                expected = dict(open_em=e['candidate_em'], open_recall=e['candidate_recall'], wrong_flip=e['strict_harm'],
                                correction=e['strict_gain'], net=e['candidate_em']-e['base_em'], coverage=float(gate))
                if any(not math.isclose(expected[k], r['reference'][method][k], abs_tol=1e-12) for k in cr.ENDPOINTS):
                    raise ValueError('canonical B1 item parity failed')
                parity_count += 1
        for r in trains:
            if any(r[a] != r[b] for a, b in [('proxy_gain', 'old_gain'), ('proxy_harm', 'old_harm'), ('base_em', 'old_plain_exact'), ('candidate_em', 'old_injected_exact')]):
                raise ValueError('old training proxy/exact label parity failed')
        result = compute_diagnostics(tests, trains, protocol)
        for name, value in result.items():
            if name.endswith('.csv'):
                cr.write_csv(output/name, value)
            else:
                cr.write_json(output/name, value)
        with (output/'DIAGNOSIS_CN.md').open('x', encoding='utf8', newline='\n') as handle:
            handle.write(render_report(result))
        cr.write_json(output/'REVIEW_RECEIPT.json', receipt)
        cr.write_json(output/'ENVIRONMENT.json', dict(python=platform.python_version(), numpy=np.__version__, host=platform.node(),
                      single_thread={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                      device='CPU; no Torch import or GPU access'))
        cr.write_json(output/'PARITY.json', dict(canonical_test_system_head_qid_checks=parity_count,
                      train_proxy_and_exact_checks=len(trains), test_qids=len({(r['dataset'], r['qid']) for r in tests})))
        verify_bundle(root)
        cr.write_json(output/'COMPLETE.json', dict(status='complete', freeze_sha256=cr.sha256_file(root/'FREEZE.json'),
                      runner_sha256=cr.sha256_file(root/'gate_diagnosis.py'), protocol_sha256=cr.sha256_file(root/'PROTOCOL.json'),
                      outputs={p.name: cr.sha256_file(p) for p in output.iterdir() if p.is_file()},
                      scope='diagnosis only; no optimization, fit, calibration map or threshold selection',
                      limitations=['held_fold_not_threshold_held_out', 'weighted_BCE_scores_not_calibrated_probabilities',
                                   'PathVQA_training_V3_not_exact_V5_counterfactuals', 'retrospective_test_feedback',
                                   'registry_only_training_images', 'no_clinical_harm_evaluation']))
    except Exception as error:
        cr.write_json(output/'FAILED.json', dict(error=type(error).__name__, message=str(error)))
        raise
    return output


def compute_diagnostics(tests, trains, protocol):
    # This function is called only after the receipt-gated scoring boundary.
    decomposition_rows, curve_rows, calibration_rows, bins_rows, rank_rows, score_rows, mismatch_rows = [], [], [], [], [], [], []
    intervals = {}
    for ds in DATASETS:
        test = [r for r in tests if r['dataset'] == ds]
        train = [r for r in trains if r['dataset'] == ds]
        intervals[ds] = cluster_intervals(test, replicates=protocol['bootstrap_replicates'], seed=protocol['bootstrap_seed'])
        for head in ('pooled',)+HEADS:
            rows = test if head == 'pooled' else [r for r in test if r['head'] == head]
            decomposition_rows.append(dict(dataset=ds, split='test_OPEN', head=head, **decomposition(rows)))
        for split, population in [('test_OPEN', test), ('train_OPEN', [r for r in train if r['atype'] == 'OPEN'])]:
            by_rank = defaultdict(dict)
            for h in HEADS:
                rows = [r for r in population if r['head'] == h]
                for ranking in RANKINGS:
                    curve = coverage_curve(rows, ranking)
                    by_rank[ranking][h] = curve
                    curve_rows.extend(dict(dataset=ds, split=split, head=h, ranking=ranking, **r) for r in curve)
                for stratum in ('all', 'accepted', 'rejected'):
                    selected = [r for r in rows if stratum == 'all' or r['selected'] == (stratum == 'accepted')]
                    for key in ('p_gain', 'p_harm', 'risk_score', 'margin', 'question_mean', 'joint_similarity'):
                        values = [r['risk_score']-r['threshold'] if key == 'margin' else r[key] for r in selected]
                        quantiles = list(np.quantile(values, [0, .05, .25, .5, .75, .95, 1])) if values else [None]*7
                        score_rows.append(dict(dataset=ds, split=split, head=h, stratum=stratum, score=key, n=len(values),
                                               lambda_harm=rows[0]['lambda_harm'], threshold=rows[0]['threshold'],
                                               **dict(zip(('min', 'p05', 'p25', 'median', 'p75', 'p95', 'max'), quantiles))))
            if split == 'test_OPEN':
                for ranking, heads in by_rank.items():
                    lengths = {len(v) for v in heads.values()}
                    if len(lengths) != 1:
                        raise ValueError('test head population mismatch')
                    for k in range(len(heads['0'])):
                        row = dict(heads['0'][k])
                        for key in (*cr.ENDPOINTS, 'conditional_wrong_flip', 'conditional_correction'):
                            row[key] = None if k == 0 and key.startswith('conditional') else statistics.fmean(heads[h][k][key] for h in HEADS)
                        row['last_qid'] = ''
                        curve_rows.append(dict(dataset=ds, split=split, head='pooled', ranking=ranking, **row))
        for atype in ('OPEN', 'ALL', 'CLOSED'):
            pop = [r for r in train if atype == 'ALL' or r['atype'] == atype]
            for h in ('pooled',)+HEADS:
                rows = pop if h == 'pooled' else [r for r in pop if r['head'] == h]
                common = dict(dataset=ds, split='train_V3_OOF', atype=atype, head=h, n_images=len({r['image_sha256'] for r in rows}))
                for target in ('gain', 'harm'):
                    strict = [r['strict_'+target] for r in rows]
                    proxy = [r['proxy_'+target] for r in rows]
                    mismatch_rows.append(dict(common, target=target, n=len(rows), proxy_positives=sum(proxy), strict_positives=sum(strict),
                                             proxy_only=sum(p and not s for p, s in zip(proxy, strict)), strict_only=sum(s and not p for p, s in zip(proxy, strict))))
                    for label_name, labels in [('strict', strict), ('proxy', proxy)]:
                        stats, bins = reliability([r['p_'+target] for r in rows], labels)
                        calibration_rows.append(dict(common, target=target, label=label_name, **stats))
                        bins_rows.extend(dict(common, target=target, label=label_name, **b) for b in bins)
                    direction = 1 if target == 'gain' else -1
                    rank_rows.append(dict(common, target='strict_'+target, score='risk_score' if direction == 1 else 'negative_risk_score',
                                          **rank_metrics(strict, [direction*r['risk_score'] for r in rows])))
    decision_items = [dict(dataset=r['dataset'], qid=r['qid'], head=r['head'], image_sha256=r['image_sha256'],
                           base_em=r['base_em'], candidate_em=r['candidate_em'], selected=r['selected'],
                           **contributions(r)) for r in tests]
    return {'decomposition.csv': decomposition_rows, 'image_cluster_intervals.json': intervals,
            'coverage_all_k.csv': curve_rows, 'train_score_reliability.csv': calibration_rows,
            'train_reliability_bins.csv': bins_rows, 'train_risk_score_discrimination.csv': rank_rows,
            'score_distributions.csv': score_rows, 'train_target_mismatch.csv': mismatch_rows,
            'decision_items.csv': decision_items}


def render_report(result):
    rows = [r for r in result['decomposition.csv'] if r['head'] == 'pooled']
    lines = ['# 冻结 CARES gate 诊断（仅诊断，不优化）', '',
             '以下是原 Base/Always/CARES 固定 OPEN 反事实缓存的描述性拆解。整数是 QID×head 决策数，不是独立题数/患者数/训练 seed；端点先在题内平均三头，再等权平均 QID。', '',
             '| 数据集 | QID / 图像簇 | 接受 / 拒绝 | 拒绝纠错 / 防止翻错 | CARES−Always EM (pp) | oracle−CARES EM (pp) | 同原 k oracle−CARES (pp) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append('| %s | %d / %d | %d / %d | %d / %d | %+.4f | %.4f | %.4f |' %
                     (r['dataset'], r['n_qids'], r['n_images'], r['accepted_count'], r['rejected_count'],
                      r['rejected_t01'], r['rejected_t10'], 100*r['cares_minus_always'],
                      100*r['oracle_minus_cares'], 100*r['oracle_exact_k_minus_cares']))
    lines += ['', '## 可核验的近端解释', '',
              '门控相对 Always 的 EM 差恰好等于（拒绝而避免的严格翻错 − 拒绝而错失的严格纠错）/决策总数。这是同一候选与 Base 之间切换的有限缓存恒等式，不是对“训练目标为何学成这样”的因果识别。', '']
    for r in rows:
        lines.append('%s：拒绝率 %.4f%%；拒绝项中潜在纠错率 %s，潜在翻错率 %s。保留的严格翻错 %d，遗漏的纠错 %d，二者共同构成全信息 oracle 的差距。' %
                     (r['dataset'], 100*r['rejected_count']/r['n_decisions'],
                      'N/A' if r['conditional_rejected_gain'] is None else '%.4f%%' % (100*r['conditional_rejected_gain']),
                      'N/A' if r['conditional_rejected_harm'] is None else '%.4f%%' % (100*r['conditional_rejected_harm']),
                      r['accepted_t10'], r['rejected_t01']))
    lines += ['', 'oracle 只从当前 Base 与当前 Always 两个答案中用 gold 挑选，属于不可部署上界；它不能修复两者都错的题，也不是训练后能达到的承诺。同 k 上界仅表明在相同接受数量下还存在多少理论排序空间。图像簇区间见 image_cluster_intervals.json：固定端点的边际区间，不是同时区间；本批不报告 p 值。', '',
              '## 训练 OOF 原分数可靠性：严格 EM 目标', '',
              '| 数据集 | 目标 | n / 正例 | 均值分数 / 基率 | Brier / 常数参考 | ECE10 | ROC-AUC | AP |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    def fmt(x):
        return 'N/A' if x is None else '%.5f' % x
    for r in result['train_score_reliability.csv']:
        if r['atype'] == 'OPEN' and r['head'] == 'pooled' and r['label'] == 'strict':
            lines.append('| %s | %s | %d / %d | %s / %s | %s / %s | %s | %s | %s |' %
                         (r['dataset'], r['target'], r['n'], r['positives'], fmt(r['mean_score']), fmt(r['prevalence']),
                          fmt(r['brier']), fmt(r['empirical_constant_brier']), fmt(r['ece10']), fmt(r['roc_auc']), fmt(r['average_precision'])))
    lines += ['', '以上保留了所有三数据集；逐折、ALL/CLOSED、旧 proxy 目标对照与十个固定分箱全部另存，不挑最好分箱或折。AP 是按并列分数块处理的非插值 average precision，不是梯形积分 PR-AUC。常数 Brier 使用本诊断人群经验基率，仅为描述性参考，不是拟合/验证过的新模型。', '',
              '必须区分：原 p_gain/p_harm 来自类别加权 BCE，不能未经验证当作真实概率。原 head 的分数在训练 OOF 留折计算，但 lambda/threshold 在同一留折标签上选择；原 selected 的表现不是阈值留出验证。PathVQA 训练缓存使用 V3 formatter，而 9,879 个 OPEN 的当前 V5 注入 prompt 不同；这里的 PathVQA 可靠性对应 V3 答案，不能直接断言 V5 候选概率校准。训练图像采用既有内容 SHA registry，未重新验证训练图像字节。', '',
              '## 仍属假设，而非已证明根因', '',
              '1. 代理监督与严格 EM 转移不对齐可能使控制器优先预测 token 改善，而非严格纠错；实际标签分歧见 train_target_mismatch.csv。仅有分歧/相关性不能证明它导致测试退化。',
              '2. 稀有严格翻错、类别加权训练及按同留折联合指标选阈值，可能影响分数尺度和覆盖率。分数/阈值分布见 score_distributions.csv；这些统计不能把基率、排序与阈值作用完全分离。',
              '3. 若同覆盖率相似度优于原分数，说明当前排序尚有不足的观察证据；不等于在测试上换规则后就得到独立确认的新方法。coverage_all_k.csv 保留风险分数、question_mean 和先前 B3 joint_similarity 的全部 k，不选赢家/最优阈值。', '',
              '## 回复审稿边界及下一步', '',
              '应如实报告：门控贡献依赖数据分布；质量下降/近似 Always 的结果和相似度反例保留。Wrong-Flip 只是 benchmark 严格 EM 翻转，不是临床错误事件；原始 sigmoid 不是有校准保证的风险概率。不能声称模块普遍必要、普遍优于简单选择或已证实临床安全。', '',
              '本批零拟合、零校准映射、零新阈值、零新生成。若要检验监督目标或阈值机制，应先征求下一步方向，独立注册训练/校准/阈值/评价图像角色和唯一候选，并补齐 PathVQA exact-V5 训练反事实；不能用本测试曲线挑新方法。这是建议，不是本批启动的优化。', '',
              '来源：本目录全部 CSV/JSON，FREEZE.json 和 SOURCE_LEDGER.json；前序 B1/B3/B4 结论仍保留。该实验已有历史 benchmark 反馈，不是前瞻外部验证。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    freeze_parser = sub.add_parser('freeze')
    freeze_parser.add_argument('--workspace', type=Path, required=True)
    freeze_parser.add_argument('--output', type=Path, required=True)
    sub.add_parser('verify')
    score_parser = sub.add_parser('score')
    score_parser.add_argument('--review-receipt', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'freeze':
        value = str(freeze(args.workspace, args.output))
    elif args.command == 'score':
        value = str(score(HERE, args.review_receipt))
    else:
        value = {'payloads_verified': len(verify_bundle(HERE)['payloads'])}
    print(json.dumps(dict(command=args.command, result=value, scoring_performed=args.command == 'score')))


if __name__ == '__main__':
    main()
