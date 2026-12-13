"""Recompute the paper's schedule packet measurements from paired branch predictions."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = ('base', 'test_coupled', 'coupled_train', 'rls')


def read_scores(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def dot_gain(forecast, reference):
    return np.sum(forecast*reference) / np.sum(reference**2)


def measure(nat, strong, bayes_nat, bayes_strength):
    # Arrays use series as the first dimension. Project the two strength
    # endpoints onto the same unit-strength reference at arrival.
    gain_short = dot_gain(nat[:,0,0], bayes_nat[:,0,0])
    gain_long = dot_gain(nat[:,1,0], bayes_nat[:,1,0])
    aligned_short = gain_short*np.sqrt(np.mean(bayes_nat[:,0,0]**2))
    aligned_long = gain_long*np.sqrt(np.mean(bayes_nat[:,1,0]**2))
    unit = bayes_strength[:,1,0]
    weak = np.dot(strong[:,0,0],unit)
    strong_value = np.dot(strong[:,2,0],unit)
    return {
        'gain_arrival_long': gain_long,
        'gain_late_long': dot_gain(nat[:,1,1], bayes_nat[:,1,1]),
        'normalized_mse_arrival_long': np.sum((nat[:,1,0]-bayes_nat[:,1,0])**2) / np.sum(bayes_nat[:,1,0]**2),
        'normalized_mse_late_long': np.sum((nat[:,1,1]-bayes_nat[:,1,1])**2) / np.sum(bayes_nat[:,1,1]**2),
        'long_short_arrival': aligned_long / aligned_short,
        'reduction_unit_direction': 1-strong_value/weak,
        'long_amplitude': aligned_long, 'short_amplitude': aligned_short,
    }


def verify():
    folder = ROOT / 'data/schedule_packet_replication'
    from schedule_table import render
    if render(folder) != (ROOT/'tables/schedule_packets.tex').read_text():
        raise ValueError('Printed schedule table differs from the matched scorecard')
    metadata = json.loads((folder/'inputs.json').read_text())
    seeds = tuple(metadata['comparison_seeds'])
    assert seeds in ((185,186),(185,186,188))
    scores = read_scores(folder/'matched_grid_metrics.csv')
    mapped = { (r['model'],r['seed'],r['metric']):r for r in scores
              if not r['comparison'] and r['source'] == metadata['source'] }
    with np.load(ROOT/'data/packet_revision/paired_differences_v1.npz') as ref:
        bn,bs = ref['natural_bayes'][:,:,[0,3]],ref['strength_bayes'][:,[0,2,4],:]
    ordinary_file = folder / 'ordinary_64k.npz'
    assert hashlib.sha256(ordinary_file.read_bytes()).hexdigest() == metadata['assets'][ordinary_file.name]
    with np.load(ROOT/'data/ordinary_reference.npz') as reference, np.load(ordinary_file) as predictions:
        assert int(reference['histories'][-1]) == 65536
        for key in reference:
            assert hashlib.sha256(reference[key].tobytes()).hexdigest() == metadata['ordinary_64k']['reference_array_sha256'][key]
        for label in predictions:
            mse = np.mean((predictions[label].astype(float) - reference['oracle'][:, -1])**2)
            np.testing.assert_allclose(mse, metadata['ordinary_64k']['mse'][label], rtol=1e-12)
    additional = metadata.get('additional_seeds', {})
    extra = {}
    if additional:
        rr = read_scores(folder/'all_available_metrics.csv')
        extra = {(r['model'],r['seed'],r['metric']):r for r in rr
                 if not r['comparison'] and r['source']==metadata['source']}
    total = 0
    for arm in ARMS:
        result = []
        others = tuple(additional.get(arm, []))
        assert not (set(seeds) & set(others))
        for seed in (*seeds, *others):
            path = folder / f'{arm}_s{seed}.npz'
            assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata['assets'][path.name]
            with np.load(path,allow_pickle=False) as pair:
                training_arm = 'base' if arm == 'test_coupled' else arm
                train = (folder / f'{training_arm}_s{seed}_manifest.json').read_bytes()
                assert hashlib.sha256(train).hexdigest() == pair['training_manifest_sha256'].item()
                assert json.loads(train)['checkpoint_sha256'] == pair['checkpoint_sha256'].item()
                assert str(pair['arm'].item()) == arm and int(pair['seed'].item()) == seed
                np.testing.assert_array_equal(pair['series_id'],np.arange(2048))
                np.testing.assert_array_equal(pair['prefixes'],[512,8192])
                np.testing.assert_array_equal(pair['lags'],[0,8192])
                np.testing.assert_array_equal(pair['scales'],[.8,1,1.2])
                np.testing.assert_array_equal(pair['branches'],['original','alternative'])
                assert str(pair['checkpoint_origin'].item()) == 'independent_replication'
                assert str(pair['replication_run_id'].item()) == metadata['source'].split('/',1)[1]
                n,s = (pair[k].astype(np.float64) for k in ('natural_pred','strength_pred'))
                assert n.shape == (2048,2,2,2) and s.shape == (2048,3,2,2)
                np.testing.assert_array_equal(n[:,1],s[:,1])
                raw = measure(n[:,:,1]-n[:,:,0],s[:,:,1]-s[:,:,0],bn,bs)
            for metric,value in raw.items():
                if metric.endswith('amplitude'): continue
                ref = (mapped if seed in seeds else extra)[arm,str(seed),metric]
                np.testing.assert_allclose(value,float(ref['estimate']),atol=1e-11,rtol=1e-10)
                total += 1
            if seed in seeds:
                result.append(raw)
        avg = {k:np.mean([r[k] for r in result]) for k in raw}
        avg['long_short_arrival'] = avg['long_amplitude']/avg['short_amplitude']
        for metric,value in avg.items():
            if metric.endswith('amplitude'): continue
            ref = mapped[arm,'mean',metric]
            assert ref['seeds_included'] == ','.join(map(str,seeds))
            np.testing.assert_allclose(value,float(ref['estimate']),atol=1e-11,rtol=1e-10)
            total += 1
    return total

if __name__=='__main__':
    print(f'Verified {verify()} schedule packet estimates.')
