"""Label-free fixed-prompt Qwen generator-image sensitivity worker.

No fitting, scoring, reference answers, shell job termination, or environment edits.
Every invocation creates an exclusive output directory; partial records are preserved.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import time
from pathlib import Path, PurePosixPath


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with open(path, encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def choose_donors(rows, seed):
    by = {str(r['qid']):r for r in rows}
    if len(by) != len(rows):
        raise ValueError('duplicate qid')
    groups = {}
    for qid, row in by.items():
        groups.setdefault(row['image_sha256'], []).append(qid)
    hashes = sorted(groups)
    if len(hashes) < 2:
        raise ValueError('need at least two different image contents')
    rng = random.Random(seed)
    rng.shuffle(hashes)
    # A cyclic permutation of unique image groups avoids self/same-image donors.
    # Equal weighting is over image contents, not duplicate exported QA files.
    next_hash = {h:hashes[(i+1)%len(hashes)] for i,h in enumerate(hashes)}
    return {q:min(groups[next_hash[by[q]['image_sha256']]]) for q in sorted(by)}


def task_id(image_sha, prompt):
    return sha_text(image_sha + '\n' + sha_text(prompt))


def validate_task(row):
    required = {'task_id','image_sha256','image','prompt','prompt_sha256'}
    if set(row) != required:
        raise ValueError('unregistered task field (query labels are forbidden)')
    path = PurePosixPath(row['image'])
    if path.is_absolute() or '..' in path.parts or '\\' in row['image']:
        raise ValueError('image path outside package')
    if len(row['image_sha256']) != 64 or row['prompt_sha256'] != sha_text(row['prompt']):
        raise ValueError('image/prompt hash malformed')
    if row['task_id'] != task_id(row['image_sha256'], row['prompt']):
        raise ValueError('task identity mismatch')


def make_tasks(rows, prompts, donors):
    by = {str(r['qid']):r for r in rows}
    if len(by) != len(rows) or set(by) != set(donors):
        raise ValueError('qid/donor registry mismatch')
    tasks, assignments = {}, []
    for p in prompts:
        qid = str(p['qid'])
        donor_qid = donors[qid]
        h = by[donor_qid]['image_sha256']
        key = task_id(h, p['prompt'])
        task = {'task_id':key, 'image_sha256':h, 'image':'images/'+h,
                'prompt':p['prompt'], 'prompt_sha256':sha_text(p['prompt'])}
        validate_task(task)
        tasks[key] = task
        assignments.append({'qid':qid,'system':p['system'],'fold':p['fold'],
                            'injected':p['injected'],'donor_qid':donor_qid,
                            'original_image_sha256':by[qid]['image_sha256'],
                            'image_sha256':h,'task_id':key})
    return list(tasks.values()), assignments


def resource_ok(free_mib, cap_mib, headroom_mib, disk_free, disk_required):
    return free_mib >= cap_mib+headroom_mib and disk_free >= disk_required


def create_output(path):
    Path(path).mkdir(parents=True, exist_ok=False)


def validate_assignments(rows, task_ids, condition):
    fields = {'qid','system','fold','injected','donor_qid','original_image_sha256','image_sha256','task_id'}
    seen = set()
    base = {r['qid']:r['task_id'] for r in rows if r.get('system') == 'Base'}
    for row in rows:
        if set(row) != fields or row['task_id'] not in task_ids:
            raise ValueError('unregistered assignment field or task')
        key = (row['qid'],row['system'],row['fold'])
        if key in seen or row['system'] not in {'Base','CARES'} or row['fold'] not in {0,1,2}:
            raise ValueError('assignment registry mismatch')
        seen.add(key)
        if not isinstance(row['injected'], bool):
            raise ValueError('injected must be Boolean')
        if condition == 'generator_image_shuffled':
            if row['image_sha256'] == row['original_image_sha256']:
                raise ValueError('same-content shuffle')
            if row['system'] == 'CARES' and not row['injected'] and base.get(row['qid']) != row['task_id']:
                raise ValueError('rejected CARES must use perturbed Base')


def validate_package(root):
    root = Path(root)
    manifest = json.loads((root/'MANIFEST.json').read_text(encoding='utf-8'))
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual != set(manifest['files']) | {'MANIFEST.json'}:
        raise ValueError('unmanifested or missing package file')
    if any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('package symlinks not allowed')
    for rel, expected in manifest['files'].items():
        if PurePosixPath(rel).is_absolute() or '..' in PurePosixPath(rel).parts or '\\' in rel:
            raise ValueError('manifest path escape')
        if sha_file(root/rel) != expected:
            raise ValueError('package hash mismatch: '+rel)
    for name, job in manifest.get('jobs', {}).items():
        task_path = job['tasks']
        assignment_path = task_path.replace('_tasks.jsonl','_assignments.jsonl')
        if task_path not in manifest['files'] or assignment_path not in manifest['files']:
            raise ValueError('job inputs not hash registered')
        rows = read_jsonl(root/task_path)
        ids = {r['task_id'] for r in rows}
        if len(rows) != job['expected_tasks'] or len(ids) != len(rows):
            raise ValueError('task cardinality mismatch')
        for row in rows:
            validate_task(row)
            if manifest['files'].get(row['image']) != row['image_sha256']:
                raise ValueError('image absent from manifest')
        assignments = read_jsonl(root/assignment_path)
        validate_assignments(assignments, ids, job['condition'])
        by = {r['task_id']:r for r in rows}
        for a in assignments:
            if by[a['task_id']]['image_sha256'] != a['image_sha256']:
                raise ValueError('assignment/task image mismatch')
        if 'logical_assignments' in job and len(assignments) != job['logical_assignments']:
            raise ValueError('assignment cardinality mismatch')
    return manifest


def gpu_sample(gpu):
    output = subprocess.check_output(['nvidia-smi','-i',str(gpu),
        '--query-gpu=memory.free,memory.total,utilization.gpu,uuid',
        '--format=csv,noheader,nounits'], text=True).strip().split(',')
    return {'free_mib':int(output[0]), 'total_mib':int(output[1]),
            'utilization':int(output[2]),'uuid':output[3].strip(), 'time':time.time()}


def write_json(path, obj):
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def run(args):
    root, out, model_path = Path(args.package), Path(args.output), Path(args.model)
    manifest = validate_package(root)
    if args.job not in manifest['jobs']:
        raise ValueError('unregistered job')
    job = manifest['jobs'][args.job]
    tasks = read_jsonl(root/job['tasks'])
    if len(tasks) != job['expected_tasks'] or len({r['task_id'] for r in tasks}) != len(tasks):
        raise ValueError('task cardinality mismatch')
    for row in tasks:
        validate_task(row)
        if sha_file(root/row['image']) != row['image_sha256']:
            raise ValueError('image bytes mismatch')
    for rel, expected in manifest['model_files'].items():
        if sha_file(model_path/rel) != expected:
            raise ValueError('checkpoint mismatch '+rel)
    create_output(out)
    try:
        samples = []
        for i in range(2):
            sample = gpu_sample(args.gpu)
            sample['disk_free'] = shutil.disk_usage(out).free
            samples.append(sample)
            print('RESOURCE '+json.dumps(sample), flush=True)
            if not resource_ok(sample['free_mib'], args.cap_mib, 4096,
                               sample['disk_free'], 1024**3):
                raise RuntimeError('blocked_resource: safe memory/disk margin unavailable')
            if i == 0:
                time.sleep(5)
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from PIL import Image
        torch.cuda.set_per_process_memory_fraction(args.cap_mib/samples[-1]['total_mib'], 0)
        torch.manual_seed(20261103)
        torch.cuda.manual_seed_all(20261103)
        torch.backends.cuda.matmul.allow_tf32 = False
        start = time.perf_counter()
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_path), torch_dtype=torch.bfloat16, device_map='cuda',
            attn_implementation='sdpa', local_files_only=True).eval()
        model.generation_config.temperature = None
        processor = AutoProcessor.from_pretrained(str(model_path), min_pixels=4*28*28,
            max_pixels=512*28*28, use_fast=False, local_files_only=True)
        environment = {'python':platform.python_version(),'torch':torch.__version__,
            'transformers':transformers.__version__,'processor_class':type(processor).__name__,
            'image_processor_class':type(processor.image_processor).__name__,
            'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0),
            'package_manifest_sha256':sha_file(root/'MANIFEST.json'), 'job':args.job,
            'resource_samples':samples,'allocator_cap_mib':args.cap_mib,
            'load_seconds':time.perf_counter()-start}
        write_json(out/'STARTED.json', environment)
        print('MODEL_LOADED '+json.dumps(environment), flush=True)
        with open(out/'predictions.jsonl', 'x', encoding='utf-8') as f:
            for i, row in enumerate(tasks):
                if gpu_sample(args.gpu)['free_mib'] < 2048:
                    raise RuntimeError('blocked_resource: runtime external headroom fell below 2048 MiB')
                if shutil.disk_usage(out).free < 512*1024**2:
                    raise RuntimeError('blocked_resource: runtime disk below 512 MiB')
                tick = time.perf_counter()
                with Image.open(root/row['image']) as raw:
                    image = raw.convert('RGB')
                messages = [{'role':'user','content':[{'type':'image'},
                    {'type':'text','text':row['prompt']}]}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text], images=[image], return_tensors='pt').to('cuda')
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=24, do_sample=False)
                pred = processor.tokenizer.decode(generated[0][inputs['input_ids'].shape[1]:],
                                                  skip_special_tokens=True).strip()
                torch.cuda.synchronize()
                result = {'task_id':row['task_id'],'pred':pred,'seconds':time.perf_counter()-tick,
                    'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
                    'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2}
                f.write(json.dumps(result, ensure_ascii=False)+'\n')
                f.flush()
                os.fsync(f.fileno())
                del inputs, generated, image
                if i == 0 or (i+1)%10 == 0 or i+1 == len(tasks):
                    print('PROGRESS '+json.dumps({'done':i+1,'total':len(tasks),
                        'seconds_last':result['seconds'], 'peak_reserved_mib':result['peak_reserved_mib']}), flush=True)
        write_json(out/'COMPLETE.json', {'job':args.job,'rows':len(tasks),
            'predictions_sha256':sha_file(out/'predictions.jsonl'),
            'package_manifest_sha256':sha_file(root/'MANIFEST.json'),
            'elapsed_seconds':time.perf_counter()-start})
    except Exception as e:
        write_json(out/'FAILED.json', {'error':type(e).__name__,'message':str(e),'time':time.time()})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--job', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--cap-mib', type=int, default=13312)
    run(parser.parse_args())
