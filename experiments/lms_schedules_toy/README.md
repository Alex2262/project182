# Toy experiments: write/forget schedules, packet tests, evidence counter

Small CPU Gated DeltaNet on the paper's AR(1) task (a ~ U[-0.95, 0.95], noise 0.5), trained on 128-step series.
Toy GDN: 4 layers x width 128 x 4 heads (key 32, value 64). Run scripts from this folder (`python scripts/<name>.py ...`).

| Experiment | Script | Results |
|---|---|---|
| Constant vs scheduled beta on slow heads (eval only) | `lms_const_vs_sched.py` | `results/lms/const_*.json` |
| Train-time schedules (base / no fading+1/t / forget+1/t / no fading const / coupled) | `lms_train.py`, `lms_eval.py`, `x2_summary.py` | `results/lms`, `results/x2` |
| Noise-vs-lag (switch) test | `lms_switch.py` | `results/lms/switch_*.json` |
| Test-time ablation on frozen models (+ memory-size logging) | `tt_ablation.py` | `results/tt/s{1..4}.json` |
| Test-time position clock vs evidence counter; strong/weak test | `tt_evidence.py` | `results/ev/exp8_*.json` |
| State-dependent updates (evidence counter, gates read memory, RLS) | `state_update.py` | `results/su/*.json` |
| Packet tests (paper Sec 3.3) on schedule models | `packet_tests.py` | `results/pk/*.json` |
| Keys+decay fine-tune (incomplete) | `ft_keys_alpha.py`, `ft_analyze.py` | `results/ft` |
| Chronos-Bolt zero-shot on AR(1) | `chronos_ar1_tests.py` | (run locally) |

`checkpoints/`: toy GDNs used by the packet tests (`gdn_L128_s1.pt` = original toy; `*_s2/3.pt` = short-recipe
base, no fading+1/t, and trained coupled models). Toy scale, 1-4 seeds per experiment.
