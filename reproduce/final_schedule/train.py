"""Reproduce an archived GDN schedule from public sources and a seed.

--prepare-only requires only Python's standard library. Running the archived
trainer requires PyTorch with CUDA, FLA and the versions in requirements.txt.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def match(actual, expected, name):
    if actual != expected:
        raise ValueError(f'{name} differs from the public archive: {actual} != {expected}')


def prepare(args, spec):
    arm, seed = args.arm, args.seed
    run = f'{arm}_s{seed}'
    root = args.out.resolve()/run
    archived = ROOT/spec['archive_folder']
    original = archived/'train'/run
    snapshot = root/'snapshot'
    source_sha = dict(spec['archive_source_sha256'], **spec['companion_source_sha256'])
    for rel, expected in source_sha.items():
        src = original/Path(rel).name if rel in spec['archive_source_sha256'] else ROOT/rel
        match(sha(src), expected, rel)
        target = snapshot/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(src.read_bytes())
    expected = spec['runs'][run]
    match(sha(original/'manifest.json'),expected['manifest_sha256'],'training manifest')
    match(sha(archived/'resolved_plan.json'),spec['plan_sha256'],'resolved training plan')
    match(sha(archived/'locked_test_time.json'),spec['locked_test_time_sha256'],'test-time schedule')
    old = read(archived/'resolved_plan.json')
    manifest = read(original/'manifest.json')
    cfg = {key:manifest['config'][key] for key in ('training','model','data')}
    t = cfg['training']
    match((t['seed'],t['steps'],t['lengths'],t['batch_size'],t['microbatch_size'],t['total_training_tokens']),
          (seed,2500,[512],256,64,327680000),'training dimensions')
    # The cluster trainer uses a historical checkpoint entry only to locate its
    # configuration and reference data hash. It initializes all weights afresh.
    cfg_path = root/'config.json'
    save(cfg_path, {'config':cfg})
    original_entry = next(r for r in old['checkpoints'] if r['seed']==seed)
    plan = dict(output_root=str(root), checkpoints=[dict(seed=seed,manifest=str(cfg_path),path='from_scratch',
                training_data_sha256=original_entry['training_data_sha256'])], train=old['train'],
                resources={'train_soft_limit_seconds':old['resources']['train_soft_limit_seconds']},
                source_files=old['source_files'],evaluation=old['evaluation'])
    save(root/'local_plan.json',plan)
    init_file = args.initial_weights
    if init_file is not None and not init_file.is_file():
        raise FileNotFoundError(init_file)
    provenance = dict(archive_revision=spec['archive_revision'], seed=seed, arm=arm,
                      training_manifest=f'{spec["archive_folder"]}/train/{run}/manifest.json',
                      training_manifest_sha256=expected['manifest_sha256'],
                      historical_checkpoint_sha256=expected['historical_checkpoint_sha256'],
                      initial_tensor_sha256=expected['initial_tensor_sha256'],
                      historical_training_data_sha256=expected['training_data_sha256'],
                      source_sha256=source_sha,initial_file_sha256=(sha(init_file) if init_file else None))
    if args.initial_file_sha256:
        match(provenance['initial_file_sha256'],args.initial_file_sha256,'initial weights file')
    save(root/'provenance.json',provenance)
    return root,provenance


def train(args, spec, run, provenance):
    # These settings match the personal A100 replication. The pinned training
    # and scanner modules load only from the prepared snapshot.
    os.environ.update(FLA_CONV_BACKEND='triton',TRITON_F32_DEFAULT='ieee',HF_HUB_OFFLINE='1')
    sys.path.insert(0,str(run/'snapshot/src'))
    import torch
    import forecast_decay_ablation as study
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required to train with FLA; --prepare-only works on CPU.')
    expected = spec['runs'][f'{args.arm}_s{args.seed}']
    supplied = torch.load(args.initial_weights,map_location='cpu',weights_only=True) if args.initial_weights else None
    factory = study.ReferenceForecaster
    def verified_init(config):
        model = factory(config)  # Retain the archived RNG consumption even when restoring exact initial tensors.
        if supplied is not None:
            model.load_state_dict(supplied,strict=True)
        match(study.digest_params(model),expected['initial_tensor_sha256'],'initial tensor digest (before optimizer)')
        return model
    study.ReferenceForecaster = verified_init
    try:
        study.cmd_train(SimpleNamespace(plan=run/'local_plan.json',arm=args.arm,seed=args.seed))
    finally:
        study.ReferenceForecaster = factory
    d = run/'train'/f'{args.arm}_s{args.seed}'
    m = read(d/'manifest.json')
    protocol = read(run/'snapshot/config/evaluation/ar1_comparison_v1.json')
    match(m['cohort_verified'],protocol['reference_array_sha256'],'ordinary comparison reference hashes')
    match(m['init_parameter_sha256'],expected['initial_tensor_sha256'],'recorded starting weights')
    weights = d/'state_step_2500.pt'
    match(sha(weights),m['checkpoint_sha256'],'written checkpoint')
    coupling = read(ROOT/spec['archive_folder']/'locked_test_time.json')['locked']['coupled_eq']
    test_time = dict(name='coupled_eq',label='test_coupled',heads='all',beta='scaled',alpha='scaled',
                     t0=coupling['t0'],p=coupling['p'])
    conditions = [dict(name='trained_schedule',label=args.arm)]
    old = read(ROOT/spec['archive_folder']/'resolved_plan.json')
    def evaluate(name, cohort, conds, stream_hash):
        out = run/name
        job = dict(checkpoint=str(weights),checkpoint_sha256=m['checkpoint_sha256'],seed=args.seed,
                   cohort=cohort,model_label=args.arm,conditions=conds,output=str(out),**old['evaluation'])
        path = run/(name+'.json')
        save(path,job)
        study.cmd_eval(SimpleNamespace(job=path))
        result = read(out/'result.json')
        match(result['cohort']['stream_sha256'],stream_hash,name+' stream')
        match(result['parameters_unchanged'],True,'frozen prediction')
    if args.arm=='base':
        evaluate('canonical_test_coupled', old['cohorts']['canonical'], [test_time], m['cohort_stream_sha256'])
        conditions.append(test_time)
    evaluate('confirmation',old['cohorts']['confirmation'],conditions,spec['confirmation_stream_sha256'])
    provenance.update(checkpoint_sha256=m['checkpoint_sha256'], snapshot_training_data_sha256=m['training_data_sha256'],
                      matches_historical_training_stream=(m['training_data_sha256']==expected['training_data_sha256']),
                      completed_steps=m['completed_steps'],torch_version=torch.__version__,gpu=torch.cuda.get_device_name())
    save(run/'provenance.json',provenance)
    print(f'Finished {args.arm} seed {args.seed}: {weights}')


def main():
    spec=read(HERE/'spec.json')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',required=True,choices=spec['training_arms'])
    parser.add_argument('--seed',required=True,type=int,choices=spec['seeds'])
    parser.add_argument('--out',type=Path,default=Path('outputs/public_schedule_reproduction'))
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--initial-weights',type=Path,help='Plain PyTorch state_dict of verified starting tensors')
    parser.add_argument('--initial-file-sha256',help='Optional expected checksum of the supplied file')
    args=parser.parse_args()
    if args.initial_file_sha256 and not args.initial_weights:
        parser.error('--initial-file-sha256 requires --initial-weights')
    target=args.out.resolve()/f'{args.arm}_s{args.seed}'
    if (target/'train').exists():
        raise FileExistsError(f'The output already contains a training run: {target}')
    root,provenance=prepare(args,spec)
    if args.prepare_only:
        print(f'Verified {args.arm} / {args.seed}: {root / "local_plan.json"}')
        return
    train(args,spec,root,provenance)


if __name__=='__main__':
    main()
