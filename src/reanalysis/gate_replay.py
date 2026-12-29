"""B3 CPU gate replay: input-only freeze first, independent review, then score.

Selection functions receive no answers or correctness values. Historical files
and the reviewed GPU worker are never written. No target fitting or calibration.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import sys
import uuid

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cpu_revision as cr

PROTOCOL_PATH = HERE / 'PROTOCOL.json'
HEADS = ('0', '1', '2')
ENDPOINTS = cr.ENDPOINTS


def read_protocol():
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding='utf8'))
    if protocol['random_draws'] != 1000 or tuple(protocol['heads']) != HEADS or tuple(protocol['endpoints']) != ENDPOINTS:
        raise ValueError('unregistered draws, heads or endpoints')
    return protocol


def qid_contract(qids, k):
    qids = list(qids)
    if not qids or any(type(q) is not str or not q for q in qids) or len(set(qids)) != len(qids):
        raise ValueError('nonempty unique string QIDs required')
    if type(k) is not int or not 0 <= k <= len(qids):
        raise ValueError('k must be an integer in [0,n]')
    return sorted(qids)


def random_gates(qids, k, *, seed, draws=1000):
    """Uniform exact-k QID subsets; selection has no label/prediction interface."""
    qids = qid_contract(qids, k)
    if type(draws) is not int or draws < 1:
        raise ValueError('positive integer draws required')
    rng = random.Random(seed)
    for _ in range(draws):
        selected = set(rng.sample(qids, k))
        yield {q:q in selected for q in qids}


def joint_similarity(features):
    if set(features) != {'image_mean', 'question_mean'} or any(type(v) not in {int,float} or not math.isfinite(v) for v in features.values()):
        raise ValueError('exactly two finite original similarity fields required')
    return 0.5 * (features['image_mean'] + features['question_mean'])


def similarity_gate(qids, scores, k):
    qids = qid_contract(qids, k)
    cr.require_qids(scores, qids, 'similarity scores')
    if any(type(v) not in {int,float} or not math.isfinite(v) for v in scores.values()):
        raise ValueError('finite similarity scores required')
    selected = set(sorted(qids, key=lambda q:(-scores[q],q))[:k])
    return {q:q in selected for q in qids}


def derived_seed(protocol, dataset, head):
    value = f"{protocol['protocol']}|{protocol['seed']}|{dataset}|{head}"
    return int(hashlib.sha256(value.encode('utf8')).hexdigest()[:16], 16)


def selection_sha(gates):
    return cr.object_sha(sorted(q for q,g in gates.items() if g))


def replay_predictions(base, candidate, gates):
    cr.require_qids(candidate, base, 'candidate replay')
    cr.require_qids(gates, base, 'gate replay')
    if any(type(g) is not bool for g in gates.values()):
        raise ValueError('Boolean gates required')
    return {q:candidate[q] if gates[q] else base[q] for q in sorted(base)}


def selection_registry(data, protocol, dataset):
    """Input-only registration: reads keys/images/gates/scores, never answers."""
    qids = qid_contract(data['images'], 0)
    if set(data['gates']) != set(HEADS) or set(data['similarity']) != set(HEADS):
        raise ValueError('three original heads required')
    result = {'n_open':len(qids), 'n_images':len(set(data['images'].values())),
              'ordered_qids':qids, 'qid_sha256':cr.object_sha(qids),
              'image_mapping_sha256':cr.object_sha(data['images']), 'heads':{}}
    for h in HEADS:
        gates = data['gates'][h]
        cr.require_qids(gates, qids, 'original CARES gate')
        if any(type(v) is not bool for v in gates.values()):
            raise ValueError('original CARES gates must be Boolean')
        k = sum(gates.values())
        similarity = similarity_gate(qids, data['similarity'][h], k)
        seed = derived_seed(protocol, dataset, h)
        result['heads'][h] = {
            'n':len(qids), 'k':k, 'coverage':k/len(qids),
            'cares_selected_qids':sorted(q for q in qids if gates[q]),
            'cares_selection_sha256':selection_sha(gates),
            'similarity_scores_sha256':cr.object_sha(data['similarity'][h]),
            'similarity_selected_qids':sorted(q for q in qids if similarity[q]),
            'similarity_selection_sha256':selection_sha(similarity),
            'random_seed':seed,
            'random_selection_sha256':[selection_sha(g) for g in random_gates(qids,k,seed=seed,draws=protocol['random_draws'])],
        }
    return result


def endpoint_arrays(data):
    """Scoring-only boundary: canonical per-item outcomes for Base and Always."""
    qids = sorted(data['base'])
    if set(data['candidate']) != set(HEADS) or any(row.get('atype') != 'OPEN' for row in data['gold'].values()):
        raise ValueError('three candidate heads and OPEN-only gold required')
    all_true = {h:{q:True for q in qids} for h in HEADS}
    raw, _, _ = cr.score_system(data['gold'],data['base'],data['candidate'],all_true,data['images'],'exemplar_injector')
    indexed = {(r['head'],r['qid']):r for r in raw}
    candidate = np.array([[[indexed[h,q][e] for e in ENDPOINTS] for q in qids] for h in HEADS],dtype=float)
    _, base_qids, _ = cr.score_system(data['gold'],data['base'],{'single':data['base']},
                                    {'single':{q:False for q in qids}},data['images'],'reference')
    base = np.array([[base_qids[q][e] for e in ENDPOINTS] for q in qids],dtype=float)
    return base, candidate


def combine_endpoints(base, candidate, masks):
    base, candidate, masks = np.asarray(base), np.asarray(candidate), np.asarray(masks)
    if base.ndim != 2 or base.shape[1] != len(ENDPOINTS) or base.shape[0] == 0 or candidate.shape != (3,*base.shape) or masks.shape != candidate.shape[:2] or masks.dtype != np.bool_:
        raise ValueError('invalid endpoint or Boolean gate dimensions')
    if not np.isfinite(base).all() or not np.isfinite(candidate).all():
        raise ValueError('nonfinite endpoint value')
    outcomes = np.where(masks[:,:,None],candidate,base[None,:,:])
    per_qid, per_head = outcomes.mean(axis=0), outcomes.mean(axis=1)
    # Both checks are per-head/QID, not merely aggregate cancellation checks.
    if not np.allclose(outcomes[:,:,4],outcomes[:,:,3]-outcomes[:,:,2],atol=1e-12,rtol=0) or not np.allclose(outcomes[:,:,4],outcomes[:,:,0]-base[None,:,0],atol=1e-12,rtol=0):
        raise ValueError('strict-EM transition identities failed')
    if not np.array_equal(outcomes[:,:,5],masks.astype(float)):
        raise ValueError('coverage differs from gates')
    summary = per_qid.mean(axis=0)
    # Algebraically identical QID/head weighting; retain exact integer coverage.
    summary[5] = int(masks.sum()) / masks.size
    return per_qid, per_head, summary


def distribution_summary(draws, cares):
    draws, cares = np.asarray(draws,dtype=float), np.asarray(cares,dtype=float)
    if draws.ndim != 2 or draws.shape[1] != len(ENDPOINTS) or cares.shape != (len(ENDPOINTS),) or not np.isfinite(draws).all() or not np.isfinite(cares).all() or len(draws) < 1:
        raise ValueError('invalid random distribution')
    def stats(values):
        return {'mean':float(values.mean()), 'sample_sd':float(values.std(ddof=1)) if len(values)>1 else 0.0,
                'minimum':float(values.min()), 'maximum':float(values.max()),
                'percentile_2_5':float(np.quantile(values,0.025)), 'median':float(np.quantile(values,0.5)),
                'percentile_97_5':float(np.quantile(values,0.975))}
    report = {}
    for j,e in enumerate(ENDPOINTS):
        delta = cares[j]-draws[:,j]
        report[e] = {'n_draws':len(draws),'cares':float(cares[j]),'random':stats(draws[:,j]),
                     'cares_minus_random':stats(delta), 'fraction_cares_greater':float((delta>1e-12).mean()),
                     'fraction_equal':float((np.abs(delta)<=1e-12).mean()), 'fraction_cares_less':float((delta < -1e-12).mean()),
                     'interpretation':'descriptive Monte Carlo distribution; not a p-value or sampling confidence interval'}
    return report


def compute_dataset(data, protocol, dataset):
    registry = selection_registry(data,protocol,dataset)
    qids = registry['ordered_qids']
    base, candidate = endpoint_arrays(data)
    deterministic, headwise, qid_rows, vectors = {}, [], [], {}
    masks_by_method = {
        'Base':np.zeros((3,len(qids)),dtype=bool),
        'Always-Inject':np.ones((3,len(qids)),dtype=bool),
        'CARES':np.array([[data['gates'][h][q] for q in qids] for h in HEADS],dtype=bool),
        'Matched-Similarity':np.array([[q in set(registry['heads'][h]['similarity_selected_qids']) for q in qids] for h in HEADS],dtype=bool),
    }
    for h in HEADS:
        if replay_predictions(data['base'],data['candidate'][h],data['gates'][h]) != data['cares'][h]:
            raise ValueError('replayed CARES differs from frozen CARES')
    for method,masks in masks_by_method.items():
        per_qid, per_head, summary = combine_endpoints(base,candidate,masks)
        vectors[method] = summary
        deterministic[method] = {e:float(summary[j]) for j,e in enumerate(ENDPOINTS)}
        headwise.extend({'method':method,'head':h,**{e:float(per_head[int(h),j]) for j,e in enumerate(ENDPOINTS)}} for h in HEADS if method!='Base')
        if method=='Base':
            headwise.append({'method':method,'head':'single',**deterministic[method]})
        qid_rows.extend({'method':method,'qid':q,'image_sha256':data['images'][q], 'n_heads':1 if method=='Base' else 3,
                         **{e:float(per_qid[i,j]) for j,e in enumerate(ENDPOINTS)}} for i,q in enumerate(qids))
    iterators = {h:random_gates(qids,registry['heads'][h]['k'],seed=registry['heads'][h]['random_seed'],draws=protocol['random_draws']) for h in HEADS}
    draw_rows, head_rows, draw_values = [], [], []
    for draw in range(protocol['random_draws']):
        gates = {h:next(iterators[h]) for h in HEADS}
        for h in HEADS:
            if selection_sha(gates[h]) != registry['heads'][h]['random_selection_sha256'][draw] or sum(gates[h].values()) != registry['heads'][h]['k']:
                raise ValueError('random selection differs from input registration')
        masks = np.array([[gates[h][q] for q in qids] for h in HEADS],dtype=bool)
        _, per_head, summary = combine_endpoints(base,candidate,masks)
        draw_values.append(summary)
        draw_rows.append({'draw':draw,**{e:float(summary[j]) for j,e in enumerate(ENDPOINTS)},
                          **{'cares_minus_'+e:float(vectors['CARES'][j]-summary[j]) for j,e in enumerate(ENDPOINTS)}})
        head_rows.extend({'draw':draw,'head':h,**{e:float(per_head[int(h),j]) for j,e in enumerate(ENDPOINTS)}} for h in HEADS)
    return {'selection_registry':registry, 'deterministic':deterministic,'deterministic_heads':headwise,'deterministic_qids':qid_rows,
            'random_draws':draw_rows,'random_head_draws':head_rows,
            'random_distribution':distribution_summary(np.array(draw_values),vectors['CARES']),
            'cares_minus_fixed':{method:{e:float(vectors['CARES'][j]-vector[j]) for j,e in enumerate(ENDPOINTS)} for method,vector in vectors.items() if method!='CARES'}}


def project_inputs(loaded, source_registry):
    entries = {e['role']:e for e in source_registry['sources']}
    data = {}
    for ds,item in loaded.items():
        qids = sorted(q for q,r in item['gold'].items() if r['atype']=='OPEN')
        result = {key:{q:item[key][q] for q in qids} for key in ('gold','base','images')}
        result.update(candidate={},cares={},gates={},similarity={})
        for h in HEADS:
            entry = entries[f'{ds}:CARES:{h}:gate']
            if cr.sha256_file(entry['path']) != entry['sha256']:
                raise ValueError('CARES feature source changed during input projection')
            evidence = cr.read_jsonl(entry['path'])
            cr.require_qids(evidence,item['gold'],'registered full feature source')
            result['candidate'][h] = {q:item['systems']['Always-Inject']['predictions'][h][q] for q in qids}
            result['cares'][h] = {q:item['systems']['CARES']['predictions'][h][q] for q in qids}
            result['gates'][h] = {q:item['systems']['CARES']['gates'][h][q] for q in qids}
            result['similarity'][h] = {q:joint_similarity({k:evidence[q]['provenance']['risk_features'][k] for k in ('image_mean','question_mean')}) for q in qids}
            if replay_predictions(result['base'],result['candidate'][h],result['gates'][h]) != result['cares'][h]:
                raise ValueError('accepted candidate or rejected Base parity failed')
        data[ds] = result
    return data


def write_registration(output, registry):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    cr.write_json(output/'PREREGISTRATION.json',registry)


def require_review(receipt, registration_path):
    receipt = json.loads(Path(receipt).read_text(encoding='utf8'))
    required = {'runner_sha256':cr.sha256_file(__file__), 'protocol_sha256':cr.sha256_file(PROTOCOL_PATH),
                'registration_sha256':cr.sha256_file(registration_path)}
    if receipt.get('status')!='approved' or not str(receipt.get('reviewer','')).strip() or any(receipt.get(k)!=v for k,v in required.items()):
        raise ValueError('independent receipt does not approve exact runner/protocol/registration')
    return receipt


def freeze(workspace):
    protocol = read_protocol()
    loaded, source_registry = cr.prepare_workspace(workspace,verify_images=True)
    data = project_inputs(loaded,source_registry)
    datasets = {ds:selection_registry(item,protocol,ds) for ds,item in data.items()}
    sources = list(source_registry['sources'])
    for path,role in ((Path(__file__),'B3_gate_replay_runner'),(PROTOCOL_PATH,'B3_predeclared_protocol'),(HERE/'test_gate_replay.py','B3_synthetic_contract_tests')):
        sources.append(cr.source_entry(path,role))
    registry = {'protocol':protocol,'workspace':str(Path(workspace).resolve()),'created_utc':datetime.now(timezone.utc).isoformat(),
                'scoring_performed':False,'python':platform.python_version(),'numpy':np.__version__,
                'datasets':datasets,'input_audit':source_registry['audit'],'sources':sources}
    cr.verify_frozen_sources(registry)
    output = HERE/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    write_registration(output,registry)
    return output


def score(run_dir, receipt_path):
    run_dir = Path(run_dir).resolve()
    if run_dir.parent != (HERE/'runs').resolve():
        raise ValueError('score only accepts this isolated B3 runs/<id> namespace')
    registration = run_dir/'PREREGISTRATION.json'
    review = require_review(receipt_path,registration)
    registry = json.loads(registration.read_text(encoding='utf8'))
    if registry['protocol'] != read_protocol():
        raise ValueError('protocol changed')
    cr.verify_frozen_sources(registry)
    loaded, source_registry = cr.prepare_workspace(registry['workspace'],verify_images=False)
    data = project_inputs(loaded,source_registry)
    if {ds:selection_registry(item,registry['protocol'],ds) for ds,item in data.items()} != registry['datasets']:
        raise ValueError('reconstructed selection differs from preregistration')
    output = run_dir/'scores'
    output.mkdir(exist_ok=False)
    try:
        cr.write_json(output/'REVIEW_RECEIPT.json',review)
        summaries, random_rows, head_rows, qid_rows, fixed_heads = {}, [], [], [], []
        for ds,item in data.items():
            result = compute_dataset(item,registry['protocol'],ds)
            if result['selection_registry'] != registry['datasets'][ds]:
                raise ValueError('scored gates differ from preregistration')
            summaries[ds] = {key:result[key] for key in ('deterministic','random_distribution','cares_minus_fixed')}
            summaries[ds].update(n_open=registry['datasets'][ds]['n_open'],n_images=registry['datasets'][ds]['n_images'])
            random_rows.extend({'dataset':ds,**r} for r in result['random_draws'])
            head_rows.extend({'dataset':ds,**r} for r in result['random_head_draws'])
            qid_rows.extend({'dataset':ds,**r} for r in result['deterministic_qids'])
            fixed_heads.extend({'dataset':ds,**r} for r in result['deterministic_heads'])
        cr.verify_frozen_sources(registry)
        cr.write_json(output/'metrics.json',summaries)
        for name,rows in [('random_all_draws.csv',random_rows),('random_all_heads.csv',head_rows),('fixed_per_qid.csv',qid_rows),('fixed_per_head.csv',fixed_heads)]:
            cr.write_csv(output/name,rows)
        cr.write_json(output/'COMPLETE.json',{'status':'complete','registration_sha256':cr.sha256_file(registration),
            'runner_sha256':cr.sha256_file(__file__),'protocol_sha256':cr.sha256_file(PROTOCOL_PATH),
            'b3_scope':'partial random/similarity diagnostic only',
            'outputs':{p.name:cr.sha256_file(p) for p in output.iterdir() if p.is_file()}})
    except Exception as error:
        cr.write_json(output/'FAILED.json',{'error':type(error).__name__,'message':str(error)})
        raise
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    p = sub.add_parser('freeze',help='input integrity and exact selection registration only; no scoring')
    p.add_argument('--workspace',required=True,type=Path)
    p = sub.add_parser('score',help='requires exact independent approval receipt')
    p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--review-receipt',required=True,type=Path)
    args = parser.parse_args(argv)
    result = freeze(args.workspace) if args.command=='freeze' else score(args.run_dir,args.review_receipt)
    print(json.dumps({'command':args.command,'output':str(result),'scoring_performed':args.command=='score'}))


if __name__=='__main__':
    main()
