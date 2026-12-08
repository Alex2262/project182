"""Write resolved_plan.json and per-job JSONs for the full-scale decay ablations.

Nothing here touches a GPU. Paths use the node-visible /clusterfs mount.
"""
import json
from pathlib import Path

ROOT = Path('/clusterfs/bebb/users/pghosh2/182_project/project182')
OUT = ROOT / 'results/2026-12-07-decay-ablations-full-scale'
CKPT_DIR = Path('/clusterfs/bebb/users/pghosh2/182_project/checkpoints/alex')

BASE = [
    dict(seed=185, run='alex_261125_gdn512_lr_170042_r05_b256_lr0.0001_s185',
         sha256='15f3ce3cfcdf0ba849f8f2061cda83672a2a8059f90c5ec404befce5690a6852',
         manifest='results/2026-11-25-fixed512-baseline-three-seeds/raw/alex_261125_gdn512_lr_170042_r05_b256_lr0.0001_s185/manifest.json',
         training_data_sha256='5791f1b914df6b62defd024aa086a23d221d7ae465ec38933c280ea1895a61e7'),
    dict(seed=186, run='alex_261125_gdn512_lr_170042_r06_b256_lr0.0001_s186',
         sha256='c2718b702ba7e0bdedb6ee9007d4322372a1849389f2a5411f07c73484c90578',
         manifest='results/2026-11-25-fixed512-baseline-three-seeds/raw/alex_261125_gdn512_lr_170042_r06_b256_lr0.0001_s186/manifest.json',
         training_data_sha256='169560a5c219daff3a35f8a889e565970f02c8b5a0ccbcaaf04ad79f28b99446'),
    dict(seed=188, run='alex_261126_gdn_endpoint_seeds_152610_l512_gated_deltanet_s188',
         sha256='72ad4947ba5a1d9c133a350fe6fd6a8578c621f32a2502f2caa09ae7971d5ca7',
         manifest='results/2026-11-26-gdn-endpoint-five-seeds/raw/alex_261126_gdn_endpoint_seeds_152610_l512_gated_deltanet_s188/manifest.json',
         training_data_sha256='40f9550c0baa58f4acaf2646138d5711bd719ac4d8ef8073afcbd98b8c3a4911'),
]
for b in BASE:
    b['path'] = str(CKPT_DIR / b['run'] / 'state_step_2500.pt')
    b['manifest'] = str(ROOT / b['manifest'])

COHORTS = dict(
    dev=dict(name='dev_93092003', seed=93092003, series=512, histories=[512, 1024, 2048, 4096, 8192, 16384]),
    head_selection=dict(name='head_selection_93091003', seed=93091003, series=32),
    canonical=dict(name='ar1_comparison_v1'),
    confirmation=dict(name='confirm_93093003', seed=93093003, series=2048,
                      histories=[512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]),
)
TEST_GRID = ['baseline', 'beta_only', 'alpha_slow_only', 'coupled_eq', 'alpha1_only', 'beta_alpha1']
MODES = dict(baseline=('const', 'const'), beta_only=('scaled', 'const'), alpha_slow_only=('const', 'scaled'),
             coupled_eq=('scaled', 'scaled'), alpha1_only=('const', 'one'), beta_alpha1=('scaled', 'one'))
T0S, PS = [256, 512, 1024], [0.5, 1.0]
TRAIN_ARMS_ORDER = ['base', 'split', 'alpha1_only', 'rls', 'coupled_train', 'learned2']  # minimum set first
# Alex's 2026-12-02 label-free selection (zero-indexed layer 3, head 3; seeds 186/188 select none).
SELECTED_HEADS = {185: [[], [], [], [3]], 186: [[], [], [], []], 188: [[], [], [], []]}

plan = dict(
    status='DRAFT', doc='docs/forecast_decay_ablations_full_scale.md', output_root=str(OUT),
    checkpoints=BASE, cohorts=COHORTS,
    train=dict(t0=16, p_init=0.1, heads='half (heads 0,1 of 4); learned2 all heads, p learned, T0 fixed at 16',
               alpha_one='from t=1 (pilot rls)', arms=TRAIN_ARMS_ORDER,
               base_note='base retrained on RTX A4500 for a hardware-matched reference; Alex H100 checkpoints are the test-time base'),
    test_time=dict(grid=TEST_GRID, heads='all', t0_sweep=T0S, p_sweep=PS, alpha_one='for t > T0 (Dhruv beta_alpha1)',
                   selection='per condition, lowest mean dev MSE over the 3 seeds at history 16384',
                   gate_path='all conditions incl. baseline use the out-of-kernel gate path; baseline_inkernel row reproduces the original FLA path',
                   selected_heads_secondary=SELECTED_HEADS),
    evaluation=dict(batch_size=32, chunk_length=4096),
    resources=dict(gpu='RTX_A4500 (20 GB)', gpus_concurrent=4, partition='bebb', retries=0,
                   train_soft_limit_seconds=4 * 3600, train_job_time='05:00:00', eval_job_time='02:00:00'),
    source_files=['forecast_decay_ablation.py', 'forecast_decay_schedule.py', 'forecast_beta_schedule.py',
                  'forecast_reference.py', 'forecast_fixed512_train.py', 'forecast_fixed512_data.py',
                  'forecast_data.py', 'forecast_eval_stream.py'],
)


def cond(label, beta, alpha, t0=None, p=None):
    return dict(label=label, name=label, beta=beta, alpha=alpha, heads='all', t0=t0, p=p)


def dev_jobs():
    """Experiment A dev sweep: every non-baseline condition x (T0, p), per base seed."""
    jobs = []
    for b in BASE:
        conds = [cond('baseline', 'const', 'const'), dict(cond('baseline_inkernel', 'const', 'const'), in_kernel=True)]
        for name in TEST_GRID[1:]:
            be, al = MODES[name]
            for t0 in T0S:
                # alpha=1 switches on after T0; p only matters when something is scaled.
                for p in (PS if (be == 'scaled' or al == 'scaled') else [1.0]):
                    conds.append(cond(f'{name}_T{t0}_p{p}', be, al, t0, p))
        jobs.append(dict(kind='eval', model_label='base', seed=b['seed'], checkpoint=b['path'],
                         checkpoint_sha256=b['sha256'], cohort=COHORTS['dev'], conditions=conds,
                         batch_size=64, chunk_length=4096, output=str(OUT / 'dev' / f"base_s{b['seed']}")))
    return jobs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'jobs').mkdir(exist_ok=True)
    (OUT / 'resolved_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    for j in dev_jobs():
        (OUT / 'jobs' / f"dev_s{j['seed']}.json").write_text(json.dumps(j, indent=2) + '\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
