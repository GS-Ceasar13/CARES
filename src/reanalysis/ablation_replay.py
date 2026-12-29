#!/usr/bin/env python3
"""B4 archived-definition cached rescoring. Freeze is label-score blind.

Portable CPU package; real score requires an independent exact-hash receipt.
The reviewed endpoint/bootstrap implementation is imported without changes.
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import sys

HERE = Path(__file__).resolve().parent
_lib = HERE / 'lib/revision_20261103'
_lib = _lib if _lib.is_dir() else HERE.parent
CPU_SHA = '34334b89626cb38794dfe851812e1d43d5ea11c4145f46b01a70e23159819b0b'
SCORER_SHA = '55f28ba0d3ccdb20b76e7fc478c32e95d65d9f9588c8eccd25c37558794163f4'
for _path,_digest in ((_lib/'cpu_revision.py',CPU_SHA),(_lib.parent/'jbhi_xalign_confirm_20260719/analysis/xalign_metrics.py',SCORER_SHA)):
    if hashlib.sha256(_path.read_bytes()).hexdigest()!=_digest:
        raise ValueError('reviewed library hash mismatch: '+str(_path))
sys.path.insert(0, str(_lib))
import cpu_revision as cr

HEADS = ('0','1','2')
CONFIGS = ('always_inject','no_cross_modal_alignment','no_coherence')
SYSTEMS = ('CARES',) + CONFIGS
TEST_ENDPOINTS = cr.ENDPOINTS[:5]
POPULATIONS = {'vqarad':(451,200,120),'slake':(1061,645,96),'pathvqa':(6719,3357,849)}
LABELS = {
    'CARES':'Full CARES (frozen XAlign-v5)',
    'always_inject':'w/o selective gain-harm gate (Always-Inject)',
    'no_cross_modal_alignment':'w/o image-agreement re-ranking term; learned image-conditioned answer support retained',
    'no_coherence':'w/o coherence selection + five coherence risk features; raw ranked top-3 and five zeros before unchanged gate',
}
PLAIN_TEMPLATE = 'Answer the medical visual question concisely. Respond with only the answer. Question: {question}'
RUNTIME_SHA = 'e7738e99037c5bc424278279e37a5a342b075176917b47fe7c13a446f55628e1'
PROTOCOL = {
    'name':'B4 exact archived-definition cached OPEN rescoring r1',
    'systems':list(SYSTEMS),'labels':LABELS,'heads':list(HEADS),'endpoints':list(cr.ENDPOINTS),
    'bootstrap_replicates':20000,'seed':cr.SEED,'holm_family_size':45,
    'estimand':'equal unique-QID weight after averaging each endpoint over the three frozen heads',
    'population':'official OPEN only, identical for every endpoint; full QID validation precedes filtering',
    'cluster':'actual image-content SHA256; marginal paired image-cluster percentile 95% CI',
    'comparisons':'Full CARES minus each of three variants, 3 datasets x 3 variants x 5 outcomes; fixed family',
    'coverage':'descriptive only; excluded from tests/Holm',
    'conditional':'descriptive ratio-of-sums bootstrap; zero-denominator draws excluded and counted; coverage=0 means N/A',
    'reporting_fold_SD':'descriptive image-disjoint reporting-fold heterogeneity, not seed variance',
    'gate':'Full uses frozen V3 evidence; ablations use exact plain-prompt hash inequality (Always true), with raw Base fallback validation',
    'scope':'not pure learned-alignment-head deletion, not pure compatibility-predicate deletion; no C1/C2/C3 structural mixing; no universal necessity claim',
}


def plain_sha(question):
    return hashlib.sha256(PLAIN_TEMPLATE.format(question=str(question).strip()).encode('utf8')).hexdigest()


def qid_sha(qids):
    return hashlib.sha256(('\n'.join(sorted(qids))+'\n').encode('utf8')).hexdigest()


def comparison_columns():
    return [(d,s,e) for d in POPULATIONS for s in CONFIGS for e in TEST_ENDPOINTS]


def favorable(endpoint, estimate):
    return None if estimate == 0 else (estimate < 0 if endpoint == 'wrong_flip' else estimate > 0)


def recover_gates(routes, predictions, base, questions, config):
    if config not in CONFIGS:
        raise ValueError('unregistered archived config')
    for rows in (routes,predictions,questions):
        cr.require_qids(rows,base,'ablation routes/predictions/questions')
    for q,row in routes.items():
        if (set(row) != {'qid','config','route','prompt_sha256'} or row['qid'] != q or row['config'] != config
                or row['route'] not in {'ablation_generated','v3_cache_equivalent'}
                or not cr.SHA_RE.fullmatch(str(row['prompt_sha256']))):
            raise ValueError('ablation route schema/hash/config invalid: '+q)
    gates = {q: config == 'always_inject' or routes[q]['prompt_sha256'] != plain_sha(questions[q]) for q in base}
    cr.validate_gate_fallback(base,predictions,gates,'exemplar_injector')
    return gates


def validate_marker(marker,config,dataset,head,qids,prediction_sha,route_sha):
    expected = {'config':config,'dataset':dataset,'fold':int(head),'status':'complete','rows':len(qids),
                'expected_qid_sha256':qid_sha(qids),'prediction_sha256':prediction_sha,'route_sha256':route_sha}
    if any(marker.get(k) != v for k,v in expected.items()):
        raise ValueError('ablation completion marker identity mismatch')


def verify_package_files(root, files):
    root=Path(root).resolve()
    for relative,digest in files.items():
        path=(root/relative).resolve()
        if path == root or root not in path.parents or Path(relative).is_absolute():
            raise ValueError('unsafe package path')
        if not path.is_file() or cr.sha256_file(path) != digest:
            raise ValueError('package hash mismatch: '+relative)


def require_review(receipt,freeze_path):
    review=json.loads(Path(receipt).read_text(encoding='utf8'))
    if (review.get('status') != 'approved' or not str(review.get('reviewer','')).strip()
            or review.get('runner_sha256') != cr.sha256_file(__file__)
            or review.get('freeze_sha256') != cr.sha256_file(freeze_path)):
        raise ValueError('independent review receipt does not approve exact runner/freeze hashes')
    return review


def create_output(path):
    Path(path).mkdir(parents=False,exist_ok=False)


def verify_b1_qids(actual,reference):
    cr.require_qids(actual,reference,'B1 reference')
    keys=(*cr.ENDPOINTS,'base_em',*(f't{s}' for s in cr.TRANSITIONS))
    for q,row in actual.items():
        if row['image_sha256'] != reference[q]['image_sha256']:
            raise ValueError('B1 image identity mismatch: '+q)
        for key in keys:
            a,b=row[key],reference[q][key]
            if (a is None) != (b is None) or (a is not None and not math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-12)):
                raise ValueError('B1 numeric equivalence mismatch: '+q+'/'+key)
    return len(actual)


def prepare(workspace,b1_run):
    """Validate identities, schemas and fallback only; no correctness metrics."""
    workspace,b1_run=Path(workspace).resolve(),Path(b1_run).resolve()
    root=workspace/'Med_DVI/jbhi_xalign_confirm_20260719'
    frozen=root/'frozen_inputs'
    generated=root/'ablation/remote_output_20260720'
    plus=root/'additional_open_baselines_20260726'
    entries={}
    def register(path,role):
        path=Path(path).resolve()
        entry=cr.source_entry(path,role)
        entries[str(path)]=entry
        return entry
    def load(path,role):
        register(path,role)
        rows=cr.read_jsonl(path)
        entries[str(Path(path).resolve())].update(rows=len(rows),qid_sha256=qid_sha(rows),schema_keys=sorted({tuple(sorted(row)) for row in rows.values()}))
        return rows
    if cr.sha256_file(cr.__file__) != CPU_SHA:
        raise ValueError('reviewed CPU library hash mismatch')
    # Pin both the canonical v5 runtime and original source-root ledger.
    canonical_path=root/'code_snapshots/ablation/CANONICAL.json'
    canonical=json.loads(canonical_path.read_text(encoding='utf8'))
    register(canonical_path,'canonical_v5_selector')
    if canonical.get('canonical_snapshot') != '../ablation_v5' or canonical['code_sha256']['ablation_infer.py'] != RUNTIME_SHA:
        raise ValueError('wrong original method runtime')
    runtime_path=root/'code_snapshots/ablation_v5/ablation_infer.py'
    for path in (runtime_path,root/'remote/ablation_infer.py'):
        if register(path,'exact_original_v5_runtime')['sha256'] != RUNTIME_SHA:
            raise ValueError('archived runtime hash mismatch')
    snapshot=root/'code_snapshots/ablation_v5/SNAPSHOT.json'
    register(snapshot,'original_runtime_snapshot')
    snap=json.loads(snapshot.read_text(encoding='utf8'))
    if snap.get('source_lock_snapshot') != '../ablation_source_locks_v3':
        raise ValueError('wrong original source lock root')
    job_manifest=root/'runtime/missing_ablation_jobs.json'
    if register(job_manifest,'archived_v5_frozen_jobs')['sha256'] != snap['frozen_job_manifest_sha256']:
        raise ValueError('archived job manifest hash mismatch')
    jobs={(j['dataset'],j['system'],str(j['fold'])):j for j in json.loads(job_manifest.read_text(encoding='utf8'))['jobs']}
    if set(jobs)!={(d,s,h) for d in POPULATIONS for s in CONFIGS for h in HEADS}:
        raise ValueError('archived job population mismatch')
    locks=root/'code_snapshots/ablation_source_locks_v3'
    ledger=locks/'SHA256SUMS.txt'
    if register(ledger,'original_source_root_ledger')['sha256'] != snap['source_lock_snapshot_ledger_sha256']:
        raise ValueError('source lock ledger hash mismatch')
    for line in ledger.read_text(encoding='utf8').splitlines():
        digest,relative=line.split(None,1)
        if register(locks/relative.strip(),'original_source_lock')['sha256'] != digest:
            raise ValueError('original source lock content changed')
    spec=importlib.util.spec_from_file_location('b4_frozen_original_runtime',runtime_path)
    runtime=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    if runtime.PLAIN_TEMPLATE != PLAIN_TEMPLATE:
        raise ValueError('plain prompt source mismatch')
    # Verify the entire approved B1 identity ledger before reusing its references.
    b1_freeze=b1_run/'FREEZE.json'
    b1_complete=b1_run/'scores/COMPLETE.json'
    b1_receipt=b1_run/'scores/REVIEW_RECEIPT.json'
    previous=json.loads(b1_freeze.read_text(encoding='utf8'))
    complete=json.loads(b1_complete.read_text(encoding='utf8'))
    receipt=json.loads(b1_receipt.read_text(encoding='utf8'))
    freeze_sha=register(b1_freeze,'approved_B1_freeze')['sha256']
    register(b1_complete,'B1_completion')
    register(b1_receipt,'B1_independent_approval')
    if (freeze_sha != '76339db6399c3d5fa50929d63ccd1e6a9f73031a22aca79c8420406a987309bc'
            or complete.get('status') != 'complete' or complete.get('runner_sha256') != CPU_SHA
            or complete.get('freeze_sha256') != freeze_sha or receipt.get('status') != 'approved'
            or receipt.get('runner_sha256') != CPU_SHA or receipt.get('freeze_sha256') != freeze_sha
            or not receipt.get('reviewer') or complete['outputs']['REVIEW_RECEIPT.json'] != cr.sha256_file(b1_receipt)):
        raise ValueError('B1 provenance/approval mismatch')
    cr.verify_frozen_sources(previous)
    for entry in previous['sources']:
        entries[entry['path']]=entry
    b1_csv=b1_run/'scores/items_by_qid.csv'
    if register(b1_csv,'verified_B1_per_QID_reference')['sha256'] != complete['outputs']['items_by_qid.csv']:
        raise ValueError('B1 per-QID output hash mismatch')
    references={d:{'Base':{},'CARES':{}} for d in POPULATIONS}
    with b1_csv.open(encoding='utf8',newline='') as handle:
        for row in csv.DictReader(handle):
            if row['dataset'] in references and row['system'] in {'Base','CARES'}:
                target=references[row['dataset']][row['system']]
                if row['qid'] in target:
                    raise ValueError('duplicate B1 reference QID')
                target[row['qid']]={k:row[k] if k in {'qid','image_sha256'} else float(row[k]) for k in ('qid','image_sha256',*cr.ENDPOINTS,'base_em',*(f't{s}' for s in cr.TRANSITIONS))}
    ledger_path=frozen/'SHA256SUMS.txt'
    register(ledger_path,'frozen_prediction_checksum_ledger')
    frozen_sha={}
    for line in ledger_path.read_text(encoding='utf8').splitlines():
        if line.strip():
            digest,relative=line.split(None,1)
            frozen_sha[str((frozen/relative.strip()).resolve())]=digest
    data,audit={},{}
    all_queries={}
    for d,(n_full,n_open,n_clusters) in POPULATIONS.items():
        gold=load(frozen/'gold'/d/'gold.jsonl',d+':gold')
        if len(gold)!=n_full or any(set(r)!={'qid','answer','atype'} or type(r['answer']) is not str or r['atype'] not in {'OPEN','CLOSED'} for r in gold.values()):
            raise ValueError('gold population/schema mismatch: '+d)
        base_rows=load(frozen/'systems/Base'/d/'prediction.jsonl',d+':Base')
        base=cr.prediction_map(base_rows,gold)
        query=load(plus/'query_inputs'/d/'fold0/inputs.jsonl',d+':image_query')
        metadata=load(root/'stress/source_inputs'/f'{d}.test_inputs.jsonl',d+':original_query')
        for rows in (query,metadata):
            cr.require_qids(rows,gold,'query')
        questions={}
        for q,row in query.items():
            if (set(metadata[q])!={'qid','image','question'} or row.get('test_labels_accessed') is not False
                    or any(row.get(k)!=metadata[q][k] for k in ('qid','image','question'))
                    or not cr.SHA_RE.fullmatch(str(row.get('image_sha256','')))):
                raise ValueError('label-blind query/image identity mismatch')
            questions[q]=row['question']
            if plain_sha(questions[q]) != runtime._prompt_sha256(runtime._build_v3_prompt(questions[q],None)):
                raise ValueError('exact frozen plain-prompt mismatch')
        images={q:r['image_sha256'] for q,r in query.items()}
        open_images={q:images[q] for q in gold if gold[q]['atype']=='OPEN'}
        if len(open_images)!=n_open or len(set(open_images.values()))!=n_clusters:
            raise ValueError('OPEN population/image cluster mismatch: '+d)
        for s in ('Base','CARES'):
            cr.require_qids(references[d][s],open_images,'B1 OPEN reference')
            if any(references[d][s][q]['image_sha256']!=images[q] for q in open_images):
                raise ValueError('B1 image reference mismatch')
        systems={s:{'predictions':{},'gates':{}} for s in SYSTEMS}
        ds_audit={'n_full':n_full,'n_open':n_open,'n_open_content_clusters':n_clusters,'heads':{},'all_qid_sha256':qid_sha(gold)}
        for h in HEADS:
            full_rows=load(frozen/'systems/XAlign-v5'/d/f'fold{h}.jsonl',d+':Full:'+h)
            full=cr.prediction_map(full_rows,gold)
            evidence=load(frozen/'v3_gate_evidence'/d/f'fold{h}.jsonl',d+':Full-gate:'+h)
            cr.require_qids(evidence,gold,'Full gates')
            cr.validate_cares_evidence(evidence,h)
            full_gates={q:row['expert_applicable'] for q,row in evidence.items()}
            cr.validate_gate_fallback(base,full,full_gates,'exemplar_injector')
            routes=load(frozen/'v5_routes'/d/f'fold{h}.jsonl',d+':Full-route:'+h)
            cr.require_qids(routes,gold,'Full routes')
            cr.validate_routes(routes,'CARES')
            if any((routes[q]['prompt_sha256']!=plain_sha(questions[q]))!=full_gates[q] for q in gold):
                raise ValueError('Full route/gate plain-prompt discrepancy')
            systems['CARES']['predictions'][h]=full
            systems['CARES']['gates'][h]=full_gates
            ds_audit['heads'][h]={}
            for config in CONFIGS:
                pred_path=generated/config/d/f'fold{h}.jsonl'
                route_path=generated/'routes'/config/d/f'fold{h}.jsonl'
                marker_path=generated/'markers'/f'{config}__{d}__fold{h}.done.json'
                pred_rows=load(pred_path,d+':'+config+':'+h+':prediction')
                if any(set(r)!={'qid','pred'} for r in pred_rows.values()):
                    raise ValueError('prediction schema mismatch')
                predictions=cr.prediction_map(pred_rows,gold)
                ab_routes=load(route_path,d+':'+config+':'+h+':routes')
                marker=json.loads(marker_path.read_text(encoding='utf8'))
                register(marker_path,d+':'+config+':'+h+':marker')
                validate_marker(marker,config,d,h,gold,entries[str(pred_path.resolve())]['sha256'],entries[str(route_path.resolve())]['sha256'])
                job=jobs[d,config,h]
                original_root='/home/ubuntu/remedi_vqa/std_runs_xalign_jbhi_confirm_20260719/ablation/'
                suffix=f'{config}/{d}/fold{h}.jsonl'
                if (job['expected_rows']!=len(gold) or job['expected_qid_sha256']!=qid_sha(gold)
                        or '/home/ubuntu/remedi_vqa/'+job['output_path']!=original_root+suffix
                        or marker.get('prediction_path')!=original_root+suffix or marker.get('route_path')!=original_root+'routes/'+suffix):
                    raise ValueError('archived job/marker source path mismatch')
                gates=recover_gates(ab_routes,predictions,base,questions,config)
                if config=='always_inject':
                    if any(full_gates[q] and (full[q]!=predictions[q] or routes[q]['prompt_sha256']!=ab_routes[q]['prompt_sha256']) for q in gold):
                        raise ValueError('Full/Always accepted raw prediction/prompt mismatch')
                systems[config]['predictions'][h]=predictions
                systems[config]['gates'][h]=gates
                ds_audit['heads'][h][config]={'prediction_sha256':entries[str(pred_path.resolve())]['sha256'],'route_sha256':entries[str(route_path.resolve())]['sha256'],'marker_sha256':entries[str(marker_path.resolve())]['sha256'],'n_full':len(predictions),'n_open_injected':sum(gates[q] for q in open_images),'gate_sha256':cr.object_sha(gates),'raw_false_gate_fallback_violations':0}
        data[d]={'gold':gold,'base':base,'images':images,'systems':systems,'reporting_folds':cr.reporting_folds(open_images)}
        all_queries[d]=query
        audit[d]=ds_audit
    archive=plus/'test_images.tar.gz'
    register(archive,'actual_image_bytes_archive')
    image_audit=cr.verify_archive_images(archive,all_queries)
    for key,entry in entries.items():
        if frozen in Path(key).parents and Path(key)!=ledger_path and frozen_sha.get(key)!=entry['sha256']:
            raise ValueError('original frozen checksum mismatch: '+key)
    register(cr.__file__,'unchanged_reviewed_CPU_library')
    register(cr.CANONICAL_SCORER,'canonical_scorer')
    register(__file__,'B4_adapter')
    registry={'created_utc':datetime.now(timezone.utc).isoformat(),'scoring_performed':False,'protocol':PROTOCOL,
              'source_entries':sorted(entries.values(),key=lambda x:x['path']),'audit':audit,'image_bytes_audit':image_audit,
              'B1_provenance':{'freeze_sha256':freeze_sha,'runner_sha256':CPU_SHA,'per_qid_csv_sha256':complete['outputs']['items_by_qid.csv']}}
    cr.verify_frozen_sources({'sources':registry['source_entries']})
    return data,references,registry


def freeze(workspace,b1_run,output):
    output=Path(output).resolve()
    if HERE not in output.parents or output.exists():
        raise ValueError('freeze output must be new and within ablation_replay_r1')
    data,references,registry=prepare(workspace,b1_run)
    output.mkdir()
    # Copy byte-identical library files into their expected relative layout.
    copies={Path(__file__):Path('ablation_replay.py'),Path(cr.__file__):Path('lib/revision_20261103/cpu_revision.py'),
            cr.CANONICAL_SCORER:Path('lib/jbhi_xalign_confirm_20260719/analysis/xalign_metrics.py'),HERE/'test_ablation_replay.py':Path('test_ablation_replay.py')}
    for source,relative in copies.items():
        target=output/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
    cr.write_json(output/'records.json',data)
    cr.write_json(output/'b1_reference.json',references)
    registry['package_files']={p.relative_to(output).as_posix():cr.sha256_file(p) for p in sorted(output.rglob('*')) if p.is_file()}
    cr.write_json(output/'FREEZE.json',registry)
    verify_package_files(output,registry['package_files'])
    return output


def verify_bundle(root):
    root=Path(root).resolve()
    registry=json.loads((root/'FREEZE.json').read_text(encoding='utf8'))
    if registry['protocol']!=PROTOCOL or registry.get('scoring_performed') is not False:
        raise ValueError('frozen protocol mismatch')
    verify_package_files(root,registry['package_files'])
    return registry


def score(root,receipt):
    root=Path(root).resolve()
    if root!=HERE or not (HERE/'lib/revision_20261103/cpu_revision.py').is_file():
        raise ValueError('score must use the frozen portable package runner')
    review=require_review(receipt,root/'FREEZE.json')
    registry=verify_bundle(root)
    data=json.loads((root/'records.json').read_text(encoding='utf8'))
    references=json.loads((root/'b1_reference.json').read_text(encoding='utf8'))
    output=root/'scores'
    create_output(output)
    cr.write_json(output/'REVIEW_RECEIPT.json',review)
    summaries,comparisons,raw_rows,qid_rows,fold_rows,parity={},{},[],[],[],{}
    for d,item in data.items():
        summaries[d],all_qids,parity[d]={},{},{}
        _,base_qids,_=cr.score_system(item['gold'],item['base'],{'single':item['base']},{'single':{q:False for q in item['base']}},item['images'],'reference')
        parity[d]['Base_numerically_equal_qids']=verify_b1_qids(base_qids,references[d]['Base'])
        for s in SYSTEMS:
            system=item['systems'][s]
            if tuple(sorted(system['predictions']))!=HEADS or tuple(sorted(system['gates']))!=HEADS:
                raise ValueError('three frozen heads required')
            raw,qids,summary=cr.score_system(item['gold'],item['base'],system['predictions'],system['gates'],item['images'],'exemplar_injector')
            if s=='CARES':
                parity[d]['CARES_numerically_equal_qids']=verify_b1_qids(qids,references[d]['CARES'])
            raw_rows.extend({'dataset':d,'system':s,**r} for r in raw)
            qid_rows.extend({'dataset':d,'system':s,**r} for r in qids.values())
            all_qids[s]=qids
            summary['label']=LABELS[s]
            summary['conditional_injection_intervals']=cr.conditional_cluster_intervals(list(qids.values()),replicates=20000,seed=cr.SEED)
            fold_stats=[]
            for f in range(3):
                sub={q:r for q,r in qids.items() if item['reporting_folds'][q]==f}
                stats=cr.summarize_qids(sub,n_prediction=len(sub)*3,kind='exemplar_injector')
                fold_stats.append(stats)
                fold_rows.append({'dataset':d,'system':s,'reporting_fold':f,'n_unique_qid':len(sub),**{e:stats[e] for e in cr.ENDPOINTS}})
            summary['reporting_fold_descriptive']={e:{'macro_mean':statistics.fmean(x[e] for x in fold_stats),'sample_sd':statistics.stdev(x[e] for x in fold_stats)} for e in cr.ENDPOINTS}
            summaries[d][s]=summary
        order=sorted(all_qids['CARES'])
        columns=[(s,e) for s in CONFIGS for e in TEST_ENDPOINTS]
        deltas=[[all_qids['CARES'][q][e]-all_qids[s][q][e] for s,e in columns] for q in order]
        results=cr.cluster_inference(deltas,[item['images'][q] for q in order],replicates=20000,seed=cr.SEED)
        for (s,e),result in zip(columns,results):
            key=d+'|CARES-minus-'+s+'|'+e
            comparisons[key]={'dataset':d,'comparator':s,'endpoint':e,'direction':'Full minus variant; negative favors Full for Wrong-Flip, positive favors Full for EM/Recall/Correction/Net','favors_Full':favorable(e,result['estimate']),**result}
    expected={d+'|CARES-minus-'+s+'|'+e for d,s,e in comparison_columns()}
    if set(comparisons)!=expected or len(comparisons)!=45:
        raise ValueError('fixed 45 comparison family changed')
    adjusted=cr.holm({k:r['p_value'] for k,r in comparisons.items()})
    for k,row in comparisons.items():
        row.update(p_holm=adjusted[k],holm_family_size=45)
    verify_bundle(root)
    cr.write_csv(output/'items_by_head.csv',raw_rows)
    cr.write_csv(output/'items_by_qid.csv',qid_rows)
    cr.write_csv(output/'reporting_folds_descriptive.csv',fold_rows)
    cr.write_json(output/'metrics.json',summaries)
    cr.write_json(output/'paired_comparisons.json',comparisons)
    cr.write_json(output/'B1_NUMERICAL_PARITY.json',parity)
    environment={'python':sys.version,'numpy':cr.np.__version__,'platform':platform.platform(),'command':sys.argv,'thread_environment':{k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}}
    cr.write_json(output/'ENVIRONMENT.json',environment)
    cr.write_json(output/'COMPLETE.json',{'status':'complete','runner_sha256':cr.sha256_file(__file__),'freeze_sha256':cr.sha256_file(root/'FREEZE.json'),'protocol':PROTOCOL,'outputs':{p.name:cr.sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()}})
    return output


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('freeze',help='integrity only, no scoring')
    p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--b1-run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('verify',help='portable package hashes only')
    p.add_argument('--bundle',type=Path,default=HERE)
    p=sub.add_parser('score',help='requires independent exact code/freeze receipt')
    p.add_argument('--review-receipt',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.command=='freeze':
        result=freeze(args.workspace,args.b1_run,args.output)
    elif args.command=='verify':
        registry=verify_bundle(args.bundle)
        result={'package_files_verified':len(registry['package_files']),'scoring_performed':False}
    else:
        result=score(HERE,args.review_receipt)
    print(json.dumps({'command':args.command,'result':str(result),'scoring_performed':args.command=='score'}))
    return 0


if __name__=='__main__':
    sys.exit(main())
