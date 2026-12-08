"""Full-scale write/fade decay ablations (docs/forecast_decay_ablations_full_scale.md).

Subcommands (all CUDA):
  check  : hook equivalence and exactness checks on a frozen base checkpoint
  train  : one train-time arm for one seed (same init and data stream as base),
           then canonical evaluation with the trained schedule
  eval   : test-time conditions on frozen checkpoints, on a named cohort
  audit  : state-norm audit per condition on the head-selection cohort
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast_data import sample_streams, transition_tokens  # noqa: E402
from forecast_decay_schedule import DecaySchedule, TEST_CONDITIONS, TRAIN_ARMS  # noqa: E402
from forecast_eval_stream import predict_batch, transition_tokens as stream_tokens  # noqa: E402
from forecast_fixed512_data import FixedTrainingStream  # noqa: E402
from forecast_fixed512_train import save, emit, scheduled_lr  # noqa: E402
from forecast_reference import ReferenceForecaster  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'config/evaluation/ar1_comparison_v1.json'


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def digest_params(model, skip_prefix='decay_schedule'):
    h = hashlib.sha256()
    for name, p in model.state_dict().items():
        if name.startswith(skip_prefix):
            continue
        h.update(name.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def deterministic():
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def versions():
    return {n: importlib.metadata.version(n) for n in
            ['torch', 'transformers', 'fla-core', 'flash-linear-attention', 'triton', 'numpy', 'scipy']}


# ---------------------------------------------------------------- models
def load_checkpoint(path, sha=None):
    path = Path(path)
    digest = sha256_file(path)
    if sha is not None:
        assert digest == sha, f'checkpoint hash mismatch {path}'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['completed_steps'] == 2500
    model = ReferenceForecaster(saved['config']['model']).cuda().float()
    decay = saved.get('decay')  # present for train-time arms
    schedule = None
    if decay and decay['arm'] != 'base':
        schedule = arm_schedule(model, decay['arm'], decay)
    model.load_state_dict(saved['model'])
    model.eval(); model.requires_grad_(False)
    return model, saved['config'], decay, digest, schedule


def arm_schedule(model, arm, decay):
    beta, alpha, heads, learned = TRAIN_ARMS[arm]
    return DecaySchedule(model, heads, beta, alpha, decay['t0'], p=decay.get('p', 1.0),
                         learned=learned, p_init=decay.get('p_init', 0.1), alpha_one_from_start=True)


# ---------------------------------------------------------------- cohorts
def canonical_cohort():
    from forecast_matched_baseline_eval import prepare_cohort
    p = json.loads(PROTOCOL.read_text())
    prepared = prepare_cohort(dict(adapt_eval=dict(test_seed=p['series_seed'], test_series=p['series_count'],
                                                   histories=p['histories']), data=p['data'], comparison_protocol=p))
    ref = prepared['data']
    return dict(name=p['protocol_id'], seed=p['series_seed'], histories=p['histories'], values=prepared['values'],
                oracle=ref['oracle'], bayes=ref['bayes'], theta=ref['theta'], query=ref['query'],
                verified=prepared['verified'], stream_sha256=prepared['stream_hash'])


def fresh_cohort(name, seed, series, histories, data=dict(bound=.95, noise_std=.5)):
    from forecast_data import references
    d = sample_streams(seed, series, max(histories), data['bound'], data['noise_std'])
    vals = d['values']
    oracle = d['theta'][:, None] * vals[:, histories]
    bayes = np.concatenate([references(vals[i:i + 128], histories, data['bound'], data['noise_std'])['bayes_mean']
                            for i in range(0, series, 128)])
    stream = hashlib.sha256(memoryview(vals).cast('B')).hexdigest()
    return dict(name=name, seed=seed, histories=histories, theta=d['theta'], query=vals[:, histories],
                values=torch.from_numpy(vals.astype(np.float32)).cuda(), oracle=oracle, bayes=bayes,
                stream_sha256=stream, verified={})


def get_cohort(spec):
    if spec['name'] == 'ar1_comparison_v1':
        return canonical_cohort()
    return fresh_cohort(spec['name'], spec['seed'], spec['series'], spec['histories'])


# ---------------------------------------------------------------- prediction
@torch.no_grad()
def predict(model, cohort, schedule, batch, chunk, in_kernel=False):
    """All conditions share the out-of-kernel gate path unless in_kernel (original FLA path)."""
    from forecast_decay_schedule import precomputed_gate
    from contextlib import nullcontext
    values, hs = cohort['values'], cohort['histories']
    out = torch.empty((len(values), len(hs)), device=values.device, dtype=torch.float32)
    ctx = schedule if schedule is not None else nullcontext()
    with (nullcontext() if in_kernel else precomputed_gate()), ctx:
        for lo in range(0, len(values), batch):
            hi = min(lo + batch, len(values))
            out[lo:hi] = predict_batch(model, values[lo:hi], hs, chunk)
    pred = out.cpu().numpy()
    assert np.isfinite(pred).all()
    return pred


def mse_rows(pred, cohort, **labels):
    rows = []
    for j, h in enumerate(cohort['histories']):
        err = (pred[:, j] - cohort['oracle'][:, j]) ** 2
        rows.append(dict(labels, history=int(h), mse=float(err.mean()),
                         series_se=float(err.std(ddof=1) / math.sqrt(len(err)))))
    return rows


# ---------------------------------------------------------------- check
def check_model(a):
    if a.checkpoint:
        model, cfg, _, digest, _ = load_checkpoint(a.checkpoint, a.sha256)
        return model, digest
    # No checkpoint: a briefly perturbed random init so all heads have distinct gates.
    torch.manual_seed(0)
    cfg = dict(implementation='reference', layers=4, width=256, heads=4, key_dim=64, expand_v=2.0,
               intermediate_size=768, chunk_size=64, dtype='float32', precision='bfloat16', family='gated_deltanet')
    model = ReferenceForecaster(cfg).cuda().float()
    model.eval(); model.requires_grad_(False)
    return model, None


def cmd_check(a):
    """Hook checks; prints one JSON line, raises on any failure.

    Exactness is required within the shared out-of-kernel gate path. The difference
    between that path and FLA's in-kernel gate is reported (diag_*), not required to be 0.
    """
    import forecast_decay_schedule as fds
    from forecast_decay_schedule import precomputed_gate
    deterministic()
    model, digest = check_model(a)
    before = digest_params(model)
    d = sample_streams(93091003, 8, 4100)
    values = torch.from_numpy(d['values'].astype(np.float32)).cuda()
    hs = [256, 512, 1024, 2048, 4096]
    layers = model.backbone.layers
    ids = [id(b.attn.A_log) for b in layers]
    R = {}
    with torch.no_grad():
        tokens = stream_tokens(values, 0, 4096)
        # 0. Diagnostics: in-kernel vs shared gate path, and the model's own noise scales.
        inkernel_full = model(tokens)
        inkernel_stream = predict_batch(model, values, hs, 1024)
        with precomputed_gate(debug=True):
            full_plain = model(tokens)
            base_gates = [fds.DEBUG_GATES[i].clone() for i in ids]
            plain = predict_batch(model, values, hs, 1024)
        R['diag_pred_std'] = float(inkernel_full.std())
        R['diag_shared_vs_inkernel_path_maxabs'] = float((full_plain - inkernel_full).abs().max())
        R['diag_shared_vs_inkernel_path_streamed_maxabs'] = float((plain - inkernel_stream).abs().max())
        R['diag_repeat_maxabs'] = float((model(tokens) - inkernel_full).abs().max())
        model.config['precision'] = 'float32'
        R['diag_fp32_vs_bf16_maxabs'] = float((model(tokens) - inkernel_full).abs().max())
        model.config['precision'] = 'bfloat16'
        R['diag_streamed_vs_oneshot_baseline_maxabs'] = float(
            (predict_batch(model, values, [1000, 2500, 4096], 700)[:, -1] - inkernel_full[:, -1]).abs().max())
        # 1. g == 1 everywhere (T0 huge): every condition reproduces the shared-path baseline exactly.
        for name, (b, al) in TEST_CONDITIONS.items():
            if name == 'baseline':
                continue
            with precomputed_gate(), DecaySchedule(model, 'all', b, al, t0=1e9):
                out = predict_batch(model, values, hs, 1024)
            R[f'neutral_exact_{name}'] = bool(torch.equal(out, plain))
        # 2. Before turn-on: identical outputs; after: changed. Gates: exact transform.
        t = torch.arange(1, 4097, device='cuda', dtype=torch.float32)
        for name, (b, al) in TEST_CONDITIONS.items():
            if name == 'baseline':
                continue
            for t0 in (256, 512):
                with precomputed_gate(debug=True), DecaySchedule(model, 'all', b, al, t0=t0, p=1.0):
                    full = model(tokens)
                    g0 = fds.DEBUG_GATES[ids[0]].clone()
                R[f'pre_turn_on_exact_{name}_{t0}'] = bool(torch.equal(full[:, :t0], full_plain[:, :t0]))
                R[f'post_turn_on_changed_{name}_{t0}'] = not torch.equal(full[:, t0:], full_plain[:, t0:])
                # Layer 0 sees identical inputs, so its gate must be exactly the transform of base.
                if al == 'scaled':
                    want = base_gates[0] * (t0 / t).clamp(max=1.)[None, :, None]
                elif al == 'one':
                    want = torch.where((t > t0)[None, :, None], torch.zeros_like(base_gates[0]), base_gates[0])
                else:
                    want = base_gates[0]
                R[f'layer0_gate_exact_{name}_{t0}'] = bool(torch.equal(g0, want))
        # 3. alpha == 1 from t=1 on heads 0,1 equals A_log = -inf on those heads (same path).
        half = [[0, 1]] * 4
        with precomputed_gate():
            with DecaySchedule(model, half, 'const', 'one', t0=512, alpha_one_from_start=True):
                one = model(tokens)
            saved = [blk.attn.A_log.detach().clone() for blk in layers]
            for blk in layers:
                blk.attn.A_log.data[:2] = float('-inf')
            ref = model(tokens)
            for blk, sv in zip(layers, saved):
                blk.attn.A_log.data.copy_(sv)
        R['alpha_one_vs_Alog_neginf_exact'] = bool(torch.equal(one, ref))
        R['alpha_one_vs_Alog_neginf_maxabs'] = float((one - ref).abs().max())
        # 4. Scaled alpha at constant c on layer 0: gate == gate with A_log + log c (to fp32 rounding).
        c = 0.25

        class Const(DecaySchedule):
            def needs_change(self, start, length):
                return True

            def factor(self, layer, start, length, device):
                gg = torch.full((length, self.nh), c, device=device)
                return torch.where(self.mask(layer, device)[None, :], gg, torch.ones_like(gg))
        only0 = [[0, 1], [], [], []]
        with precomputed_gate(debug=True):
            with Const(model, only0, 'const', 'scaled', t0=1.):
                model(tokens); gc_ = fds.DEBUG_GATES[ids[0]].clone()
            layers[0].attn.A_log.data[:2] += math.log(c)
            model(tokens); gref = fds.DEBUG_GATES[ids[0]].clone()
            layers[0].attn.A_log.data.copy_(saved[0])
        R['alpha_const_gate_vs_Alog_shift_max_rel'] = float(((gc_ - gref).abs() / gref.abs().clamp(min=1e-30)).max())
        # 5. beta' == g * beta, layer 0 only scheduled and measured.
        rec = {}
        attn = layers[0].attn
        hb = attn.b_proj.register_forward_hook(lambda m, i, o: rec.__setitem__('b0', o))
        model(tokens); hb.remove()
        g = (512 / t).clamp(max=1.)
        with DecaySchedule(model, [[0, 1, 2, 3], [], [], []], 'scaled', 'const', t0=512, p=1.0):
            hb = attn.b_proj.register_forward_hook(lambda m, i, o: rec.__setitem__('b1', o))
            model(tokens); hb.remove()
        b0, b1 = rec['b0'].float().sigmoid(), rec['b1'].float().sigmoid()
        R['beta_scaled_max_rel_error'] = float(((b1 - g[None, :, None] * b0).abs() / b0).max())
        # 6. Positions carry across chunks and reset per batch; streamed ~ one-shot.
        for name in ('coupled_eq', 'beta_alpha1'):
            b, al = TEST_CONDITIONS[name]
            with precomputed_gate(), DecaySchedule(model, 'all', b, al, t0=256, p=1.0) as sch:
                one = model(tokens)[:, -1]
                streamed = predict_batch(model, values, [1000, 2500, 4096], 700)[:, -1]
                R[f'positions_after_stream_{name}'] = sch.positions == [4096] * len(layers)
                predict_batch(model, values[:, :1002], [1000], 700)
                R[f'positions_reset_per_batch_{name}'] = sch.positions == [1000] * len(layers)
            R[f'streamed_vs_oneshot_maxabs_{name}'] = float((one - streamed).abs().max())
        R['registry_empty_after_exit'] = not fds._ALPHA_REGISTRY and not fds._FORCE[0]
    R['parameters_unchanged'] = digest_params(model) == before
    # 7. Train-time arms: same init, finite gradients, learned p receives gradient.
    cfg = model.config
    del model
    torch.cuda.empty_cache()
    v = sample_streams(1, 4, 512)['values']
    x = torch.as_tensor(transition_tokens(v), dtype=torch.float32, device='cuda')
    y = torch.as_tensor(v[:, 2:], dtype=torch.float32, device='cuda')
    inits = {}
    for arm in TRAIN_ARMS:
        torch.manual_seed(185)
        m = ReferenceForecaster(cfg).cuda().float()
        inits[arm] = digest_params(m)
        sched = arm_schedule(m, arm, dict(t0=16, p=1.0, p_init=0.1)) if arm != 'base' else None
        m.train()
        from contextlib import nullcontext
        with (sched if sched is not None else nullcontext()):
            loss = (m(x) - y).square().mean()
            loss.backward()
        grads = [p.grad for p in m.parameters() if p.grad is not None]
        R[f'train_{arm}_loss'] = float(loss.detach())
        R[f'train_{arm}_grads_finite'] = all(bool(torch.isfinite(gr).all()) for gr in grads)
        if arm == 'learned2':
            R['train_learned2_p_grad_abs'] = float(m.decay_schedule['p_direct'].grad.abs().sum())
        del m
    R['train_same_init_all_arms'] = len(set(inits.values())) == 1
    R['checkpoint_sha256'] = digest
    failures = [k for k, v in R.items() if v is False]
    noise = R['diag_streamed_vs_oneshot_baseline_maxabs']
    tol = dict(alpha_const_gate_vs_Alog_shift_max_rel=1e-5, beta_scaled_max_rel_error=1e-5,
               streamed_vs_oneshot_maxabs_coupled_eq=max(3 * noise, 1e-3),
               streamed_vs_oneshot_maxabs_beta_alpha1=max(3 * noise, 1e-3))
    failures += [k for k, tl in tol.items() if not R[k] <= tl]
    R['failures'] = failures
    emit('checks', **R)
    if a.out:
        save(Path(a.out), R)
    if failures:
        raise AssertionError(failures)


def cmd_bench(a):
    """Seconds per training step (arm) and per eval batch, on this GPU."""
    deterministic(); torch.set_num_threads(4)
    cfg = dict(implementation='reference', layers=4, width=256, heads=4, key_dim=64, expand_v=2.0,
               intermediate_size=768, chunk_size=64, dtype='float32', precision='bfloat16', family='gated_deltanet')
    out = {}
    stream = FixedTrainingStream(410300000, 512)
    batches = [stream.batch(256)['values'] for _ in range(3)]
    for arm in a.arms.split(','):
        torch.manual_seed(185)
        m = ReferenceForecaster(cfg).cuda().float()
        sched = arm_schedule(m, arm, dict(t0=16, p=1.0, p_init=0.1)) if arm != 'base' else None
        opt = torch.optim.Adam(m.parameters(), lr=1e-4)
        ctx = sched if sched is not None else DecaySchedule(m, 'none', 'const', 'const', 1.)
        m.train()
        with ctx:
            for step in range(a.steps + 3):
                if step == 3:
                    torch.cuda.synchronize(); t = time.monotonic()
                vals = batches[step % 3]
                opt.zero_grad(set_to_none=True)
                for off in range(0, 256, 64):
                    v = vals[off:off + 64]
                    x = torch.as_tensor(transition_tokens(v), dtype=torch.float32, device='cuda')
                    y = torch.as_tensor(v[:, 2:], dtype=torch.float32, device='cuda')
                    ((m(x) - y).square().mean() / 4).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
                opt.step()
            torch.cuda.synchronize()
        out[f'train_{arm}_s_per_step'] = (time.monotonic() - t) / a.steps
        out[f'train_{arm}_est_2500_steps_min'] = out[f'train_{arm}_s_per_step'] * 2500 / 60
        if arm in ('base', 'coupled_train'):
            m.eval(); m.requires_grad_(False)
            d = sample_streams(5, a.eval_batch, a.eval_len + 1)
            values = torch.from_numpy(d['values'].astype(np.float32)).cuda()
            ctx = sched if sched is not None else DecaySchedule(m, 'none', 'const', 'const', 1.)
            with ctx:
                predict_batch(m, values[:, :4200], [4096], 4096)
                torch.cuda.synchronize(); t = time.monotonic()
                predict_batch(m, values, [a.eval_len], 4096)
                torch.cuda.synchronize()
            sec = time.monotonic() - t
            out[f'eval_{arm}_s_per_batch{a.eval_batch}_len{a.eval_len}'] = sec
            out[f'eval_{arm}_est_2048x64k_min'] = sec * (2048 / a.eval_batch) * (65536 / a.eval_len) / 60
            out['eval_peak_mem_gb'] = torch.cuda.max_memory_allocated() / 1e9
        del m, opt
        torch.cuda.empty_cache()
    out['gpu'] = torch.cuda.get_device_name()
    emit('bench', **out)


# ---------------------------------------------------------------- train
def cmd_train(a):
    plan = json.loads(Path(a.plan).read_text())
    arm, seed = a.arm, int(a.seed)
    base = next(c for c in plan['checkpoints'] if c['seed'] == seed)
    config = copy.deepcopy(json.loads(Path(base['manifest']).read_text())['config'])
    tr = config['training']
    if tr.get('expected_training_data_sha256') is None:
        tr['expected_training_data_sha256'] = base['training_data_sha256']
    decay = dict(arm=arm, t0=plan['train']['t0'], p=1.0, p_init=plan['train']['p_init'], heads=TRAIN_ARMS[arm][2])
    out = Path(plan['output_root']) / 'train' / f'{arm}_s{seed}'
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); deadline = started + plan['resources']['train_soft_limit_seconds']
    torch.set_num_threads(4); deterministic()
    torch.manual_seed(tr['seed'])
    model = ReferenceForecaster(config['model']).cuda().float()
    init_digest = digest_params(model)
    schedule = arm_schedule(model, arm, decay) if arm != 'base' else None
    if schedule is not None:
        schedule.model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=tr['learning_rate'], betas=tuple(tr['betas']),
                                 eps=tr['eps'], weight_decay=tr['weight_decay'])
    state = dict(status='starting', arm=arm, seed=seed, decay=decay, base_checkpoint=base['path'],
                 init_parameter_sha256=init_digest, gpu=torch.cuda.get_device_name(), versions=versions(),
                 config=config, slurm_job=os.environ.get('SLURM_JOB_ID'))
    for name in plan['source_files']:
        (out / name).write_bytes((ROOT / 'src' / name).read_bytes())
    save(out / 'manifest.json', state)
    # Step-0 checks on the first microbatch from a separate stream (main stream untouched).
    probe = FixedTrainingStream(tr['effective_data_seed'], 512, config['data']['bound'], config['data']['noise_std'])
    v0 = probe.batch(tr['microbatch_size'])['values']
    x0 = torch.as_tensor(transition_tokens(v0), dtype=torch.float32, device='cuda')
    y0 = torch.as_tensor(v0[:, 2:], dtype=torch.float32, device='cuda')
    with torch.no_grad():
        state['step0_loss_unscheduled'] = float((model(x0) - y0).square().mean())
        if schedule is not None:
            with schedule:
                state['step0_loss_scheduled'] = float((model(x0) - y0).square().mean())
    del x0, y0, probe
    stream = FixedTrainingStream(tr['effective_data_seed'], 512, config['data']['bound'], config['data']['noise_std'])
    history, p_log = [], []
    ctx = schedule if schedule is not None else DecaySchedule(model, 'none', 'const', 'const', 1.)
    t_start = time.monotonic()
    model.train(); state['status'] = 'training'; save(out / 'manifest.json', state)
    completed = 0
    with ctx:
        for step in range(tr['steps']):
            if time.monotonic() > deadline:
                raise TimeoutError('train soft limit')
            lr = scheduled_lr(tr, step)
            for g in optimizer.param_groups:
                g['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            data = stream.batch(tr['batch_size'])
            acc = torch.zeros((), device='cuda')
            for off in range(0, tr['batch_size'], tr['microbatch_size']):
                values = data['values'][off:off + tr['microbatch_size']]
                x = torch.as_tensor(transition_tokens(values), dtype=torch.float32, device='cuda')
                y = torch.as_tensor(values[:, 2:], dtype=torch.float32, device='cuda')
                loss = (model(x) - y).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                w = len(values) / tr['batch_size']
                (loss * w).backward(); acc += loss.detach() * w
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), tr['grad_clip'], error_if_nonfinite=True)
            optimizer.step(); completed = step + 1
            if completed == 1 or completed % tr['log_every'] == 0:
                row = dict(step=completed, loss=float(acc), grad_norm=float(grad), learning_rate=lr,
                           elapsed_seconds=time.monotonic() - t_start)
                history.append(row)
                if completed == 1 or completed % 250 == 0:
                    emit('training_progress', arm=arm, seed=seed, **row)
                    state.update(completed_steps=completed); save(out / 'training.json', history)
                    save(out / 'manifest.json', state)
            if schedule is not None and schedule.learned and (completed == 1 or completed % 100 == 0):
                p_log.append(dict(step=completed, **schedule.p_values())); save(out / 'p_trajectory.json', p_log)
    assert stream.series_consumed == tr['series_per_run']
    data_sha = stream.digest.hexdigest()
    state['training_data_sha256'] = data_sha
    # Recorded, not asserted: arms are compared with each other on this machine's stream
    # (identical across arms by construction); a mismatch with Alex's H100 hash is reported.
    state['training_data_matches_base'] = data_sha == tr['expected_training_data_sha256']
    emit('training_data_hash', arm=arm, seed=seed, sha256=data_sha,
         matches_alex=state['training_data_matches_base'])
    ck = out / 'state_step_2500.pt'
    torch.save(dict(model=model.state_dict(), completed_steps=completed, config=config, decay=decay), ck)
    state.update(status='trained', completed_steps=completed, training_elapsed_seconds=time.monotonic() - t_start,
                 checkpoint=str(ck), checkpoint_sha256=sha256_file(ck))
    if schedule is not None and schedule.learned:
        state['final_p'] = schedule.p_values()
    save(out / 'training.json', history); save(out / 'manifest.json', state)
    emit('trained', arm=arm, seed=seed, seconds=state['training_elapsed_seconds'])
    del optimizer
    torch.cuda.empty_cache()
    # Canonical evaluation with the trained schedule.
    model.eval(); model.requires_grad_(False)
    cohort = canonical_cohort()
    ev = plan['evaluation']
    pred = predict(model, cohort, schedule, ev['batch_size'], ev['chunk_length'])
    rows = mse_rows(pred, cohort, arm=arm, seed=seed, condition='trained_schedule')
    np.savez_compressed(out / 'canonical_predictions.npz', prediction=pred, histories=cohort['histories'])
    state.update(status='finished', canonical=rows, cohort_stream_sha256=cohort['stream_sha256'],
                 cohort_verified=cohort['verified'], elapsed_seconds=time.monotonic() - started)
    save(out / 'manifest.json', state)
    emit('finished', arm=arm, seed=seed, mse_64k=rows[-1]['mse'])


# ---------------------------------------------------------------- eval
def build_condition(model, cond, trained_schedule):
    """cond: dict(name, beta, alpha, heads, t0, p). 'trained' uses the checkpoint's own schedule."""
    if cond['name'] == 'trained_schedule':
        return trained_schedule
    if cond['beta'] == 'const' and cond['alpha'] == 'const':
        return None
    assert trained_schedule is None, 'test-time stacking on trained arms is not implemented'
    return DecaySchedule(model, cond['heads'], cond['beta'], cond['alpha'], cond['t0'], cond['p'])


def cmd_eval(a):
    """Evaluate a list of conditions for one checkpoint on one cohort. Writes one JSON + npz."""
    deterministic(); torch.set_num_threads(4)
    job = json.loads(Path(a.job).read_text())
    out = Path(job['output']); out.mkdir(parents=True, exist_ok=False)
    model, cfg, decay, digest, trained = load_checkpoint(job['checkpoint'], job.get('checkpoint_sha256'))
    before = digest_params(model)
    cohort = get_cohort(job['cohort'])
    state = dict(job=job, checkpoint_sha256=digest, gpu=torch.cuda.get_device_name(), versions=versions(),
                 cohort=dict(name=cohort['name'], seed=cohort['seed'], histories=cohort['histories'],
                             stream_sha256=cohort['stream_sha256'], verified=cohort['verified']),
                 rows=[], slurm_job=os.environ.get('SLURM_JOB_ID'))
    np.savez_compressed(out / 'reference.npz', theta=cohort['theta'], query=cohort['query'],
                        oracle=cohort['oracle'], bayes=cohort['bayes'], histories=cohort['histories'])
    preds = {}
    t = time.monotonic()
    for cond in job['conditions']:
        sched = build_condition(model, cond, trained)
        pred = predict(model, cohort, sched, job['batch_size'], job['chunk_length'],
                       in_kernel=cond.get('in_kernel', False))
        preds[cond['label']] = pred
        state['rows'] += mse_rows(pred, cohort, seed=job['seed'], model=job['model_label'], condition=cond['label'],
                                  t0=cond.get('t0'), p=cond.get('p'))
        assert digest_params(model) == before
        emit('condition_done', label=cond['label'], seed=job['seed'], mse_last=state['rows'][-1]['mse'],
             seconds=time.monotonic() - t)
        np.savez_compressed(out / 'predictions.npz', **preds)
        save(out / 'result.json', state)
    state['parameters_unchanged'] = True; state['status'] = 'finished'
    save(out / 'result.json', state)


# ---------------------------------------------------------------- audit
@torch.no_grad()
def cmd_audit(a):
    """||S_t||_F and ||S_t q_t|| per layer/head at chosen positions, per condition."""
    deterministic()
    job = json.loads(Path(a.job).read_text())
    out = Path(job['output']); out.mkdir(parents=True, exist_ok=False)
    model, cfg, decay, digest, trained = load_checkpoint(job['checkpoint'], job.get('checkpoint_sha256'))
    c = job['cohort']
    d = sample_streams(c['seed'], c['series'], max(job['positions']) + 1)
    values = torch.from_numpy(d['values'].astype(np.float32)).cuda()
    rows = []
    for cond in job['conditions']:
        sched = build_condition(model, cond, trained)
        ctx = sched if sched is not None else DecaySchedule(model, 'none', 'const', 'const', 1.)
        qs = {}
        hooks = []
        for li, blk in enumerate(model.backbone.layers):
            hooks.append(blk.attn.q_proj.register_forward_hook(lambda m, i, o, li=li: qs.__setitem__(li, o)))
        try:
            with ctx:
                cache, last = None, 0
                for pos in job['positions']:
                    while last < pos:
                        stop = min(pos, last + job['chunk_length'])
                        _, cache = model(stream_tokens(values, last, stop), states=cache, return_state=True)
                        last = stop
                    for li in range(len(model.backbone.layers)):
                        S = cache[li]['recurrent_state'].float()  # B,H,K,V
                        attn = model.backbone.layers[li].attn
                        q = qs[li][:, -1].float().reshape(len(values), attn.num_heads, -1)
                        # Approximate readout: FLA applies conv + l2norm to q; use the stored conv output
                        # is not exposed, so report ||S||_F and the spectral norm as the main diagnostics.
                        fro = S.flatten(2).norm(dim=-1)
                        spec = torch.linalg.matrix_norm(S, ord=2)
                        rows.append(dict(condition=cond['label'], position=pos, layer=li,
                                         frobenius=fro.mean(0).tolist(), spectral=spec.mean(0).tolist()))
        finally:
            for h in hooks:
                h.remove()
    save(out / 'audit.json', dict(job=job, checkpoint_sha256=digest, rows=rows))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check'); c.add_argument('--checkpoint'); c.add_argument('--sha256'); c.add_argument('--out')
    b = sub.add_parser('bench'); b.add_argument('--arms', default='base,rls,coupled_train,learned2')
    b.add_argument('--steps', type=int, default=20); b.add_argument('--eval-batch', type=int, default=32)
    b.add_argument('--eval-len', type=int, default=16384)
    t = sub.add_parser('train'); t.add_argument('--plan', required=True); t.add_argument('--arm', required=True)
    t.add_argument('--seed', required=True)
    e = sub.add_parser('eval'); e.add_argument('--job', required=True)
    u = sub.add_parser('audit'); u.add_argument('--job', required=True)
    a = ap.parse_args()
    dict(check=cmd_check, bench=cmd_bench, train=cmd_train, eval=cmd_eval, audit=cmd_audit)[a.cmd](a)


if __name__ == '__main__':
    main()
