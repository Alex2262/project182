"""Verify the independent V2 schedule replications and score their ordinary forecasts.

Without --downloaded, rescore the published predictions on CPU. With --downloaded,
verify the worker receipts, checkpoints, inputs and row-level scores before export.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/2026-12-12-final-schedule-replication'
PAPER = ROOT / 'report/v2/data/decay_full_scale'
PROTOCOL = ROOT / 'config/evaluation/ar1_comparison_v1.json'
HISTORIES = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
SEEDS = (185, 186, 188)
TRAINING_ARMS = ('base', 'coupled_train', 'rls')
ARMS = ('base', 'test_coupled', 'coupled_train', 'rls')
LABELS = dict(base='Matched GDN', test_coupled='Test-time coupling',
              coupled_train='Trained coupling', rls='Trained write decay with no fading')
COHORTS = {'canonical': 'ar1_comparison_v1', 'confirmation': 'confirm_93093003'}
# Oracle (a*y_t) in the original 2,048-series confirmation reference, from
# Git 941241665636b962bc17618cf6f8703831afca5d: results/2026-12-07-decay-ablations-full-scale/confirmation/s185/reference.npz.
CONFIRM_ORACLE = 'ed5715fe175995e41f38f63328274fe0eb88b9f40dff3d79284d0881092daf44'
CONFIRM_STREAM = '15b4afc49330f5afc61f52fc1de16946d034ccf8ffe7f59b162d6f55f8ef466d'


def read(path):
    return json.loads(path.read_text())


def sha_file(path):
    with path.open('rb') as source:
        result = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            result.update(chunk)
        return result.hexdigest()


def sha_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def rows_from_table(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def write_table(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_prediction(arrays, cohort, arm, seed, prediction, reported):
    oracle = arrays[cohort+'_oracle']
    verify(prediction.shape == oracle.shape == (2048,len(HISTORIES)) and np.isfinite(prediction).all(),
           f'Unexpected predictions on {cohort}, {arm}, {seed}')
    mse = np.mean(np.square(prediction - oracle), axis=0)
    verify(tuple(r['history'] for r in reported) == HISTORIES, 'Wrong worker history indices')
    np.testing.assert_allclose(mse,[r['mse'] for r in reported],rtol=1e-10,atol=1e-14,
                               err_msg=f'mismatched {cohort} {arm} seed {seed} oracle/MSE')
    arrays[f'{cohort}_{arm}_{seed}'] = prediction


def from_workers(downloaded, out, seeds=SEEDS, unavailable=()):
    protocol = read(PROTOCOL)
    archive = ROOT/'results/2026-12-07-decay-ablations-full-scale/train'
    if archive.is_dir():
        manifests = {(arm,seed):read(archive/f'{arm}_s{seed}'/'manifest.json')
                     for arm in TRAINING_ARMS for seed in seeds}
    else:
        manifests = {(m['arm'],m['seed']):m for m in (r['manifest'] for r in read(PAPER/'manifests.json'))}
    arrays = {}
    with np.load(ROOT/protocol['reference_source']) as z:
        verify({k:sha_array(z[k]) for k in protocol['reference_array_sha256']} == protocol['reference_array_sha256'],
               'Canonical reference differs from published protocol')
        arrays['canonical_oracle'] = z['oracle']
    records = []
    stream_ids = {s:set() for s in seeds}
    labels = set()
    for seed in seeds:
        for arm in TRAINING_ARMS:
            d = downloaded/f'{arm}_s{seed}'
            if d.name in unavailable:
                status = read(d/'worker.json')
                verify(status['phase']=='failed' and not (d/'replication_manifest.json').exists(),
                       f'Only failed trainings without a saved checkpoint may be omitted: {d.name}')
                continue
            meta = read(d/'replication_manifest.json')
            original = manifests[arm,seed]
            labels.add(meta['replication_run_id'])
            verify(meta['checkpoint_origin']=='independent_replication' and meta['completed_steps']==2500
                   and meta['seed']==seed and meta['arm']==arm, 'Incorrect checkpoint/meta origin')
            verify(meta['init_parameter_sha256']==original['init_parameter_sha256'] and meta['decay']==original['decay']
                   and all(meta['config'][k]==original['config'][k] for k in ('model','data','training')),
                   f'Model, training settings, schedule or initialization differ for {arm}/{seed}')
            ck = sha_file(d/'last.pt')
            verify(ck == meta['checkpoint_sha256'] and meta['historical_checkpoint_sha256']==original['checkpoint_sha256'],
                   'Weight digest mismatch')
            stream_ids[seed].add(meta['training_data_sha256'])
            records.append(dict(training_arm=arm,seed=seed,checkpoint_sha256=ck,
                                historical_checkpoint_sha256=original['checkpoint_sha256'],
                                training_data_sha256=meta['training_data_sha256'],
                                initialization_sha256=meta['init_parameter_sha256'],
                                matches_historical_training_stream=meta['training_data_sha256']==original['training_data_sha256'],
                                training_manifest_sha256=sha_file(d/'replication_manifest.json')))
            canonical = read(d/'canonical.json')
            verify(canonical['reference_hashes']==protocol['reference_array_sha256'] and canonical['checkpoint_sha256']==ck
                   and canonical['cohort_hash']==original['cohort_stream_sha256'], 'Wrong native canonical evaluation')
            with np.load(d/'canonical_predictions.npz') as z:
                np.testing.assert_array_equal(z['histories'],HISTORIES)
                add_prediction(arrays,'canonical',arm,seed,z['prediction'],canonical['rows'])
            cohorts = [('confirmation','confirmation',[arm]+(['test_coupled'] if arm=='base' else []))]
            if arm=='base':
                cohorts.append(('canonical','canonical_test_coupled',['test_coupled']))
            for cohort,dirname,conditions in cohorts:
                e = d/dirname
                result = read(e/'result.json')
                verify(result['status']=='finished' and result['parameters_unchanged'] and result['checkpoint_sha256']==ck
                       and result['cohort']['name']==COHORTS[cohort]
                       and result['cohort']['stream_sha256']==(original['cohort_stream_sha256'] if cohort=='canonical' else CONFIRM_STREAM),
                       'Frozen evaluation hash or stream differs')
                with np.load(e/'reference.npz') as ref:
                    oracle = ref['oracle']
                    verify(sha_array(oracle)==(protocol['reference_array_sha256']['oracle'] if cohort=='canonical' else CONFIRM_ORACLE),
                           'Fixed oracle array differs from original evaluation')
                    np.testing.assert_array_equal(ref['histories'],HISTORIES)
                    arrays[cohort+'_oracle'] = oracle
                with np.load(e/'predictions.npz') as z:
                    verify(set(z.files)==set(conditions), 'Incomplete evaluation conditions')
                    for name in conditions:
                        reported = [r for r in result['rows'] if r['condition']==name]
                        add_prediction(arrays,cohort,name,seed,z[name],reported)
    verify(all(len(s)==1 for s in stream_ids.values()) and len(labels)==1, 'Within-seed pairing or replication ID differs')
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'ordinary_predictions.npz',histories=HISTORIES,**arrays)
    metadata = dict(replication_run_id=labels.pop(),checkpoint_origin='independent_replication',seeds=list(seeds),
                    unavailable={name:read(downloaded/name/'worker.json')['error'] for name in unavailable},
                    raw_array_sha256={k:sha_array(v) for k,v in arrays.items()},checkpoints=records,
                    historical_archive_revision=meta['archive_revision'])
    (out/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')


def history_archive():
    values = {}
    primary = ROOT/'results/2026-12-07-decay-ablations-full-scale/metrics.csv'
    for r in rows_from_table(primary if primary.exists() else PAPER/'metrics.csv'):
        c,h,s = r['cohort'],int(r['history']),int(r['seed'])
        key = r['model'],r['condition']
        if r['section'] not in ('A','B','confirm'):
            continue
        if key == ('base_alex','baseline'):
            arm = 'native_v2'
        elif key == ('base_alex','coupled_eq'):
            arm = 'test_coupled'
        elif key[1] == 'trained_schedule' and key[0] in {'trained_'+a for a in TRAINING_ARMS}:
            arm = key[0][len('trained_'):]
        else:
            continue
        values[c,arm,s,h] = float(r['mse'])
    return values


def score(out):
    meta = read(out/'manifest.json')
    seeds = meta['seeds']
    available = {a:[s for s in seeds if f'{a}_s{s}' not in meta.get('unavailable',{})] for a in ARMS}
    old = history_archive()
    rows = []
    with np.load(out/'ordinary_predictions.npz',allow_pickle=False) as ar:
        np.testing.assert_array_equal(ar['histories'],HISTORIES)
        verify({k:sha_array(ar[k]) for k in ar if k!='histories'}==meta['raw_array_sha256'], 'Released raw arrays disagree with manifest')
        for cohort, cohort_id in COHORTS.items():
            oracle = ar[f'{cohort}_oracle']
            for arm in ARMS:
                for seed in available[arm]:
                    pred = ar[f'{cohort}_{arm}_{seed}']
                    base = ar[f'{cohort}_base_{seed}']
                    errors = np.square(pred-oracle)
                    baseline = np.square(base-oracle).mean(axis=0)
                    for j,h in enumerate(HISTORIES):
                        err = float(errors[:,j].mean())
                        historic_base = 'native_v2' if arm=='test_coupled' else 'base'
                        historic_err = old[cohort_id,arm,seed,h]
                        rows.append(dict(cohort=cohort,arm=arm,seed=seed,history=h,mse=err,
                                         ratio_to_paired_base=err/baseline[j], archived_mse=historic_err,
                                         archived_ratio=historic_err/old[cohort_id,historic_base,seed,h],
                                         archived_base=historic_base))
    write_table(out/'ordinary_per_seed.csv',rows)
    means = []
    for cohort in COHORTS:
        for arm in ARMS:
            for h in HISTORIES:
                group = [r for r in rows if (r['cohort'],r['arm'],r['history'])==(cohort,arm,h)]
                verify(len(group)==len(available[arm])>0,'Incomplete result group')
                means.append(dict(cohort=cohort,arm=arm,history=h,seed_count=len(group),
                                  **{k:float(np.mean([r[k] for r in group])) for k in
                                     ('mse','ratio_to_paired_base','archived_mse','archived_ratio')}))
    write_table(out/'ordinary_summary.csv',means)
    return rows,means


def render(out, rows, means):
    import matplotlib.pyplot as plt
    meta = read(out/'manifest.json')
    seeds = meta['seeds']
    fig, axes = plt.subplots(1,2,figsize=(10.0,3.9),sharey=True,layout='constrained')
    colors = {'base':'#444444','test_coupled':'#b35709','coupled_train':'#247156','rls':'#3565a1'}
    for ax,(cohort,title) in zip(axes, [('canonical','Comparison cohort'),('confirmation','Confirmation cohort')]):
        for arm in ARMS:
            group = [r for r in means if (r['cohort'],r['arm'])==(cohort,arm)]
            label = f'{LABELS[arm]} ({group[0]["seed_count"]} seeds)'
            ax.plot(HISTORIES,[r['mse'] for r in group],marker='o',color=colors[arm],label=label,ms=3.5)
            for seed in seeds:
                per = [r for r in rows if (r['cohort'],r['arm'],r['seed'])==(cohort,arm,seed)]
                if per:
                    ax.plot(HISTORIES,[r['mse'] for r in per],color=colors[arm],alpha=.20,linewidth=.85)
        ax.set(xscale='log',yscale='log',title=title,xlabel='Observed transitions')
        ax.set_xticks([512,2048,8192,32768,65536],['512','2k','8k','32k','64k'])
        ax.grid(alpha=.13,which='major')
    axes[0].set_ylabel('MSE against the oracle mean')
    axes[1].legend(fontsize=8)
    fig.savefig(out/'ordinary.png',dpi=190)
    plt.close(fig)
    cols = ['| Schedule | Matched seeds | New, comparison | V2, comparison | New, confirmation | V2, confirmation |',
            '|---|---|---:|---:|---:|---:|']
    for arm in ARMS:
        selected = [r for r in means if r['arm']==arm and r['history']==65536]
        entries = [r[k] for r in selected for k in ('ratio_to_paired_base','archived_ratio')]
        seed_ids = [str(r['seed']) for r in rows if r['arm']==arm and r['cohort']=='canonical' and r['history']==65536]
        cols.append('| '+LABELS[arm]+' | '+', '.join(seed_ids)+' | '+' | '.join(f'{x:.3f}' for x in entries)+' |')
    detail=[]
    for cohort in COHORTS:
        group=[r for r in rows if r['cohort']==cohort and r['history']==65536 and r['arm']!='base']
        counts={}
        for arm in ARMS[1:]:
            subset=[r for r in group if r['arm']==arm]
            counts[arm]=f'{sum(r["ratio_to_paired_base"]<1 for r in subset)}/{len(subset)}'
        detail.append(f'On the {cohort} cohort, trained coupling improved 64k MSE in {counts["coupled_train"]} seeds, trained write decay with no fading in {counts["rls"]}, and test-time coupling in {counts["test_coupled"]}.')
    matched = sorted({r['seed'] for r in meta['checkpoints'] if r['matches_historical_training_stream']})
    match_text = (f'The training-stream digest also matched the original Berkeley run in {len(matched)} of the {len(seeds)} seeds'
                  + (f' ({", ".join(str(s) for s in matched)})' if matched else '') + '. ')
    incomplete = ' '.join(f'The {key} run produced no checkpoint. Its worker recorded `{error}`.'
                          for key,error in meta.get('unavailable',{}).items())
    text = ('# Independent schedule replication on ordinary forecasts\n\n'
            f'These comparisons use three Gated DeltaNet training conditions trained from scratch on personal A100 GPUs, at seeds {", ".join(str(s) for s in seeds)}. '
            'Each model saw 327.68 million training positions at length 512. Evaluation uses 2,048 paired series per cohort. '
            'The confirmation cohort uses seed 93093003 and was previously inspected for V2. '
            'Both trained schedules multiply writes on two of the four heads in each layer by min(1, 16/t). '
            'Trained coupling also multiplies log retention by this factor, whereas the no-fading arm sets retention to one on those heads. '
            'Test-time coupling applies the previously selected min(1, 1024/t) raised to the power 0.5 to writes and log retention on all heads.\n\n'
            'At 65,536 observed transitions, each entry is the average of the seed-specific MSE ratios to a matched control. '
            'A ratio below one favors the schedule.\n\n'+'\n'.join(cols)+'\n\n'+' '.join(detail)+'\n\n'
            'In V2, the test-time schedule used the original native checkpoints, whereas its trained schedule comparisons used retrained unscheduled baselines. '
            'In the replication, each seed uses a single freshly trained baseline for each intervention. Available arms share their initialization and training stream within each seed. '+match_text+
            'Repeating the same initialization seeds assesses reproducibility across runs and hardware. Each comparison counts distinct training seeds once. '+incomplete+'\n\n'
            '![Ordinary error by history. Faint lines show individual seeds.](ordinary.png)\n\n'
            'The per-seed CSV contains the absolute errors and both ratios for every history. Run `python scripts/score_final_schedule_ordinary.py` from the repository to regenerate the two CSVs and figure from the released predictions.\n')
    (out/'README.md').write_text(text)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--downloaded',type=Path)
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=list(SEEDS))
    p.add_argument('--unavailable',nargs='+',choices=[f'{a}_s{s}' for a in TRAINING_ARMS[1:] for s in SEEDS],default=[])
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    if len(set(args.seeds))!=len(args.seeds) or (set(args.seeds)!=set(SEEDS) and args.out==OUT):
        p.error('For an interim result, specify distinct complete seeds and a separate --out directory.')
    if args.downloaded:
        from_workers(args.downloaded,args.out,tuple(sorted(args.seeds)),tuple(args.unavailable))
    rows,means=score(args.out)
    render(args.out,rows,means)


if __name__=='__main__':
    main()
