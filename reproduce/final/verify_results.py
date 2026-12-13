#!/usr/bin/env python3
"""CPU audit of the report's bundled arrays, metrics, and paired controls."""
from pathlib import Path
import hashlib,json,csv
import numpy as np
from build_tables import adaptation_context_table
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'
def js(p):return json.loads((D/p).read_text())
def rows(p):return list(csv.DictReader((D/p).open()))
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def pick(rs,**kw):return [r for r in rs if all(str(r[k])==str(v) for k,v in kw.items())]
def same(a,b):np.testing.assert_allclose(a,b,rtol=2e-7,atol=1e-12)

def verify_appendix():
    """Recompute the reported trained-seed and address comparisons from frozen outputs."""
    folder = D / "appendix_evidence"
    address_summary = rows("appendix_evidence/address_summary.csv")
    natural_summary = js("appendix_evidence/natural_uncertainty_probe.json")
    for seed in (185, 186, 187):
        with np.load(folder / f"address_s{seed}.npz") as data:
            np.testing.assert_array_equal(data["row_ids"], np.arange(2048))
            np.testing.assert_array_equal(data["levels"], ["weak", "strong"])
            names = data["read_names"].tolist()
            scores = data["scores"]
        np.testing.assert_equal(scores.shape, (2048, 2, 13))
        assert np.isfinite(scores).all()
        accuracy = ((scores[:, 0] < 0).mean(axis=0) +
                    (scores[:, 1] > 0).mean(axis=0)) / 2
        fixed = [accuracy[names.index(f"fixed_{s}")] for s in range(93030003, 93030013)]
        saved = pick(address_summary, seed=seed, metric="single_history_balanced_accuracy")[0]
        for name, value in (("min", min(fixed)), ("median", np.median(fixed)), ("max", max(fixed)),
                            ("current_key_read", accuracy[names.index("current_key_read")]),
                            ("full_memory", accuracy[names.index("memory")])):
            same(value, float(saved[name]))

    for seed in (185, 186):
        saved = natural_summary[str(seed)]
        with np.load(folder / f"natural_probe_s{seed}.npz") as data:
            coefficient = data["coefficient"]
            order = np.flatnonzero(np.abs(coefficient) <= 0.9)
            order = order[np.argsort(coefficient[order])]
            left, right = order.reshape(-1, 2).T
            assert len(order) == saved["test_series"] and len(left) == saved["matched_pairs"]
            target_delta = data["target"][right] - data["target"][left]
            for name, key in (("full_memory", "matched_layer4_h8192"), ("recent", "matched_recent_h8192")):
                prediction_delta = data[name][right] - data[name][left]
                agreement = target_delta * prediction_delta
                accuracy = (agreement > 0).mean() + 0.5 * (agreement == 0).mean()
                same(accuracy, saved[key]["paired_order_accuracy"])

    pilot = js("appendix_evidence/optimizer_pilots.json")
    search = pilot["2026-11-25-transformer-fixed512-refine"]
    best = min(search, key=lambda r: r["mse"])
    assert len(search) == 10 and (best["batch"], best["peak_lr"]) == (256, 0.0001)
    gdns = pilot["2026-11-25-gdn-fixed512"]
    assert {r["peak_lr"] for r in gdns} == {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}
    survey = js("survey_receipts.json")
    schedules = [row["manifest"] for row in js("decay_full_scale/manifests.json")]
    assert {row["gpu"] for row in schedules} == {"NVIDIA RTX A4500"}
    hours = [sum(r["training_elapsed_seconds"] for r in runs)/3600 for runs in (survey, schedules)]
    assert [round(value, 2) for value in hours] == [2.81, 2.84]
    return {"address_draws_per_seed": 10, "backbone_seeds": [185, 186, 187],
            "natural_uncertainty_probe_pairs": 242, "natural_uncertainty_seeds": [185, 186],
            "survey_training_hours": hours[0], "schedule_training_hours": hours[1]}

def revision_headlines(ref, response):
    """Recompute the shortened report's baseline, recency, and controller claims."""
    z=np.load(D/'recency_arrays.npz')
    np.testing.assert_array_equal(z['histories'],ref['histories'])
    np.testing.assert_array_equal(z['bayes'],ref['bayes'])
    baseline=rows('baseline_metrics.csv'); recency=rows('recency_scores.csv')
    base_values={}; recency_values={}
    x=z['ewls_64k'].astype(float)-z['bayes'][:,-1]
    for j,(model,seed) in enumerate(zip(z['models'],z['seeds'])):
        pred=z['prediction'][j].astype(float)
        assert pred.shape==(2048,8) and np.isfinite(pred).all()
        mse=np.mean((pred-ref['oracle'])**2,axis=0)
        for k,h in enumerate(ref['histories']):
            same(mse[k],float(pick(baseline,family=model,target='noisy',training_history=512,seed=seed,evaluation_history=h)[0]['oracle_mse']))
        base_values.setdefault(str(model),{})[str(seed)]={'512':float(mse[0]),'65536':float(mse[-1])}
        y=pred[:,-1]-z['bayes'][:,-1]; residual=np.empty_like(y); slopes=[]
        for fit,test in [(slice(0,1024),slice(1024,2048)),(slice(1024,2048),slice(0,1024))]:
            c=np.sum(x[fit]*y[fit])/np.sum(x[fit]**2)
            residual[test]=y[test]-c*x[test];slopes.append(c)
        score=1-np.sum(residual**2)/np.sum(y**2)
        saved=pick(recency,family=model,length=512,seed=seed,target='noisy')[0]
        same(score,float(saved['out_of_fold_score']))
        for c,key in zip(slopes,['slope_fit_ids_0_1023','slope_fit_ids_1024_2047']):same(c,float(saved[key]))
        recency_values.setdefault(str(model),{})[str(seed)]=float(score)
    base_means={m:{h:float(np.mean([v[h] for v in seeds.values()])) for h in ['512','65536']} for m,seeds in base_values.items()}
    long_ratio=base_means['gdn']['65536']/base_means['transformer']['65536']
    assert round(long_ratio,2)==9.02
    gradient=rows('gradient.csv')
    assert {r['cohort_seed'] for r in gradient}=={'93090003'}
    training={c:float(np.mean([float(r['mse']) for r in pick(gradient,condition=c,history=65536)])) for c in ['gdn512','gdn1024','gdn2048','gdn4096','transformer','reset','detach','full']}
    assert training['gdn512']>training['gdn1024']>training['gdn2048']>training['gdn4096']
    historical=np.load(D/'adaptation_reference.npz')
    provenance={r['file']:r for r in json.loads((ROOT/'provenance.json').read_text())['inputs']}
    for name in ['adaptation_reference.npz','adaptation_context.csv','transformer_context.csv','precision_packet_scores.csv']:
        assert hashlib.sha256((D/name).read_bytes()).hexdigest()==provenance['data/'+name]['sha256']
    np.testing.assert_array_equal(historical['histories'],ref['histories'])
    assert historical['oracle'].shape==(2048,8)
    assert not np.array_equal(historical['theta'],ref['theta'])
    historical_bayes=np.mean((historical['bayes']-historical['oracle'])**2,axis=0)
    assert np.isfinite(historical_bayes).all()
    transformer_sweep = rows('transformer_context.csv')
    transformer_means = {}
    for length in [512, 1024, 2048, 4096]:
        endpoints = pick(transformer_sweep, train_context=length, history=65536)
        assert sorted(int(r['seed']) for r in endpoints) == [185, 186]
        transformer_means[str(length)] = float(np.mean([float(r['mse']) for r in endpoints]))
    same(transformer_means['512'], base_means['transformer']['65536'])
    assert transformer_means['1024'] < transformer_means['2048'] > transformer_means['4096']
    # This sweep has its own parent evaluation on the historical 93040003 cohort.
    context_scores = rows('adaptation_context.csv')
    methods = ('original', 'gdn4k', 'full_8k_250', 'key_alpha_8k_250',
               'full_l4096', 'key_alpha_l4096', 'full_l8192', 'key_alpha_l8192',
               'full_l16384', 'key_alpha_l16384')
    context_means = {}
    for method in methods:
        endpoint = pick(context_scores, condition=method, history=65536)
        assert sorted(int(r['seed']) for r in endpoint) == [185, 186, 188]
        context_means[method] = float(np.mean([float(r['oracle_mse']) for r in endpoint]))
    assert (ROOT/'tables/adaptation_context.tex').read_text() == adaptation_context_table(context_means)
    figure_scores = js('adaptation.json')['metrics']
    for sweep, panel in [('gdn4k', 'gdn4k'), ('full_l16384', 'full'), ('key_alpha_l16384', 'key_alpha')]:
        for row in pick(context_scores, condition=sweep):
            match = pick(figure_scores, condition=panel, seed=row['seed'], history=row['history'])
            assert len(match) == 1
            same(float(row['oracle_mse']), match[0]['mse'])
    rich_scores=rows('rich_feedback/plotted_scores.csv')
    rich_pairs=rows('rich_feedback/paired_same_memory_minus_token.csv')
    rich_checkpoints=js('rich_feedback/checkpoint_provenance.json')
    receipts=js('rich_feedback/manifests.json')
    assert len(receipts)==4
    for seed in [185,186]:
        pair=[r['manifest'] for r in receipts if r['manifest']['config']['training']['seed']==seed]
        assert len(pair)==2
        for key in ['initial_shared_weights_sha256','initial_controller_sha256','training_data_sha256']:
            assert len({r[key] for r in pair})==1
        assert all(r['status']=='finished' and r['completed_steps']==2500 and r['training_positions']==327680000 for r in pair)
        assert all(r['model']['controller_parameters']==17296 for r in pair)
    rich={}
    for p in sorted((D/'rich_feedback/predictions').glob('*.npz')):
        f=np.load(p); meta=json.loads(f['metadata'].item());model=meta['model'];seed=meta['seed']
        assert meta['input_hashes']==response['input_hashes']
        assert meta['checkpoint_sha256']==pick(rich_checkpoints,model=model,seed=seed)[0]['checkpoint_sha256']
        np.testing.assert_array_equal(f['histories'],ref['histories'])
        np.testing.assert_array_equal(f['series_ids'],np.arange(2048))
        err=(f['ordinary'].astype(float)-ref['oracle'])**2
        mse=np.mean(err,axis=0)
        for k,h in enumerate(ref['histories']):same(mse[k],float(pick(rich_scores,model=model,seed=seed,domain='ordinary',metric='oracle_mse',position=h)[0]['estimate']))
        rich.setdefault(str(seed),{})[model]={'mse':float(mse[-1]),'errors':err[:,-1]}
    for seed,values in rich.items():
        a,b=values['same_memory'],values['token_only']
        delta=float(np.mean(a.pop('errors')-b.pop('errors')))
        saved=pick(rich_pairs,seed=seed,domain='ordinary',metric='oracle_mse',position=65536)[0]
        same(delta,float(saved['difference']))
        assert float(saved['lo95'])>0 and float(saved['lo95'])<delta<float(saved['hi95'])
        values['mse_increase_percent']=100*(a['mse']/b['mse']-1)
        values['paired_mse_difference']=delta
        values['paired_interval']=[float(saved[k]) for k in ['lo95','hi95']]
        for lag in [0,8192]:
            pair=pick(rich_pairs,seed=seed,domain='natural',prior=8192,metric='gain',position=lag)[0]
            a,b=[float(pick(rich_scores,seed=seed,model=m,domain='natural',prior=8192,metric='gain',position=lag)[0]['estimate']) for m in ['same_memory','token_only']]
            same(a-b,float(pair['difference']))
            assert float(pair['lo95'])<0<float(pair['hi95'])
    strength=rows('precision_packet_scores.csv')
    native_strength={}
    for model in ['original_gdn','transformer','bayes']:
        v=float(pick(strength,model=model,seed='mean',metric='high_low_ratio')[0]['estimate'])
        if model!='bayes':same(v,np.mean([float(pick(strength,model=model,seed=s,metric='high_low_ratio')[0]['estimate']) for s in [185,186]]))
        native_strength[model]={'strong_over_weak':v,'response_reduction_percent':100*(1-v)}
    result={'baseline_512_training_seed_means':base_means,'baseline_64k_gdn_over_transformer':long_ratio,
            'training_context_and_gradient_64k_means':training,
            'transformer_training_context_64k_mse':transformer_means,
            'historical_adaptation_context_64k_mse':context_means,
            'historical_adaptation_bayes_mse':dict(zip(map(str,historical['histories']),map(float,historical_bayes))),
            'recency_crossfit_fraction_explained':recency_values,'rich_feedback':rich,
            'historical_two_seed_native_equal_length_response':native_strength}
    (ROOT/'revision_headlines.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

def main():
    protocol=js('ordinary_protocol.json'); response=js('response_protocol.json')
    ref=np.load(D/'ordinary_reference.npz'); packet_ref=np.load(D/'packet_reference.npz')
    for k,h in protocol['reference_array_sha256'].items():assert sha(ref[k])==h,k
    assert sha(packet_ref['bayes'])==response['packet_references_sha256']
    np.testing.assert_array_equal(packet_ref['levels'],['low','high','natural'])
    values=rows('survey.csv'); receipts={r['run_name']:r for r in js('survey_receipts.json')}
    plan=js('survey_plan.json'); configs=plan['configs']
    # Configs are keyed by run name in some launch-plan revisions.
    if isinstance(configs,dict):configs=list(configs.values())
    hashes={}; n=0
    for path in sorted((D/'survey_predictions').glob('*.npz')):
        f=np.load(path); meta=json.loads(f['metadata'].item()); receipt=receipts[path.stem]
        assert receipt['status']=='finished' and receipt['completed_steps']==2500
        assert receipt['training_positions']==327680000
        assert meta['checkpoint_sha256']==receipt['checkpoints']['2500']
        assert meta['input_hashes']==response['input_hashes']
        np.testing.assert_array_equal(f['histories'],ref['histories'])
        np.testing.assert_array_equal(f['levels'],['low','high'])
        np.testing.assert_array_equal(f['branches'],['original','alternative'])
        np.testing.assert_array_equal(f['delays'],[0,8192])
        ids=f['series_ids'];order=np.argsort(ids)
        np.testing.assert_array_equal(ids[order],np.arange(2048))
        ordinary=f['ordinary'][order].astype(float);pred=f['packet'][order].astype(float)
        assert ordinary.shape==(2048,8) and pred.shape==(2048,2,2,2)
        assert np.isfinite(ordinary).all() and np.isfinite(pred).all()
        rr=pick(values,model=meta['model'],seed=meta['seed'],train_length=meta['train_length'])
        mse=((ordinary-ref['oracle'])**2).mean(0)
        for j,h in enumerate(ref['histories']):same(mse[j],float(pick(rr,metric='oracle_mse',position=h)[0]['estimate']))
        delta=pred[:,:,1,:]-pred[:,:,0,:]
        b=packet_ref['bayes'][:,:2,1,:]-packet_ref['bayes'][:,:2,0,:]
        for j,lag in enumerate([0,8192]):
            err=np.mean([np.sum((delta[:,i,j]-b[:,i,j])**2)/np.sum(b[:,i,j]**2) for i in [0,1]])
            gain=np.sum(delta[:,1,j]*b[:,1,j])/np.sum(b[:,1,j]**2)
            same(err,float(pick(rr,metric='relative_response_mse',position=lag)[0]['estimate']))
            same(gain,float(pick(rr,metric='strong_prior_gain',position=lag)[0]['estimate']))
        ratio=np.sum(delta[:,1,0]*b[:,0,0])/np.sum(delta[:,0,0]*b[:,0,0])
        same(ratio,float(pick(rr,metric='attenuation_ratio',position=0)[0]['estimate']))
        hashes.setdefault((meta['train_length'],meta['seed']),set()).add(receipt['training_data_sha256'])
        n+=1
    assert n==20 and all(len(v)==1 for v in hashes.values())
    # Recompute paired schedule comparisons from recorded per-seed metrics.
    manifests=js('decay_full_scale/manifests.json');assert len(manifests)==18
    for seed in [185,186,188]:
        mm=[r['manifest'] for r in manifests if r['manifest']['seed']==seed]
        assert len(mm)==6
        assert len({m['training_data_sha256'] for m in mm})==1
        assert len({m['init_parameter_sha256'] for m in mm})==1
        for m in mm:
            assert m['status']=='finished' and m['completed_steps']==2500
            assert m['cohort_verified']==protocol['reference_array_sha256']
    decay=rows('decay_full_scale/metrics.csv');summary=js('decay_full_scale/summary.json')
    ratios=[]
    for arm,sc in summary['B_ratio_to_retrained_base'].items():
        for h,reported in sc.items():
            ms=[];rat=[]
            for seed in [185,186,188]:
                v=float(pick(decay,section='B',model='trained_'+arm,seed=seed,history=h)[0]['mse'])
                base=float(pick(decay,section='B',model='trained_base',seed=seed,history=h)[0]['mse'])
                same(v/base,reported['per_seed'][str(seed)]);ms.append(v);rat.append(v/base)
            same(np.mean(ms),reported['mean_mse']);same(np.mean(rat),reported['mean_ratio'])
            if arm=='coupled_train' and h=='65536':ratios=rat
    pilot=rows('dhruv_coupled_pilot/phase1b_confirmation.csv')
    pilot_base=[float(pick(pilot,seed=s,arm='baseline',history=2048)[0]['oracle_mse']) for s in [185,186,188]]
    pilot_coupled=[float(pick(pilot,seed=s,arm='coupled_eq',history=2048)[0]['oracle_mse']) for s in [185,186,188]]
    assert all(c<b for c,b in zip(pilot_coupled,pilot_base))
    pilot_reduction=100*(1-np.mean(pilot_coupled)/np.mean(pilot_base))
    assert round(pilot_reduction,1)==57.9
    perturb=rows('dhruv_coupled_pilot/h2a_perturbation_gain.csv')
    pilot_gains={band:{arm:np.mean([float(r['aligned_gain']) for r in pick(perturb,band=band,arm=arm)]) for arm in ['baseline','coupled_eq']} for band in ['recent_1_256','oldest_768_1023']}
    assert [round(pilot_gains['recent_1_256'][a],2) for a in ['baseline','coupled_eq']]==[3.48,0.73]
    assert round(pilot_gains['oldest_768_1023']['baseline'],3)==0.076
    assert round(pilot_gains['oldest_768_1023']['coupled_eq'],2)==1.90
    shift=rows('dhruv_coupled_pilot/h2b_regime_shift.csv')
    shift_means={a:np.mean([float(r['oracle_mse']) for r in pick(shift,arm=a,history=2048)]) for a in ['baseline','coupled_eq']}
    assert round(shift_means['coupled_eq']/shift_means['baseline'],1)==35.8
    packet=rows('packet.csv');gate=rows('gate.csv');ad=js('adaptation.json')['metrics']
    for seed in [185,186]:
        for model in ['native','A','B','C','D']:
            for delay in [0,8192]:
                v=[float(pick(gate,seed=seed,model=model,metric='relative_response_mse',prior=p,position=delay)[0]['estimate']) for p in ['weak','strong','both']]
                same((v[0]+v[1])/2,v[2])
    arrival=np.mean([float(r['estimate']) for r in pick(packet,model='original_gdn',prefix=8192,lag=0,metric='gain')])
    adaptation={c:np.mean([float(r['mse']) for r in pick(ad,condition=c,history=65536)]) for c in ['original','keys','key_alpha','full']}
    attenuation={str(seed):{c:100*(1-float(pick(gate,seed=seed,model=c,position=0,metric='attenuation_ratio')[0]['estimate'])) for c in ['native','B','D']} for seed in [185,186]}
    revision=revision_headlines(ref,response)
    report={'status':'passed','survey_predictions_recomputed':n,'ordinary_reference_arrays_verified':5,
      'revision_headlines':revision,'appendix_evidence':verify_appendix(),
      'packet_reference_hash_verified':True,'schedule_manifests_paired':18,'schedule_ratios_recomputed':True,
      'dhruv_pilot':{'confirmation_mean_error_reduction_percent':pilot_reduction,'band_gains':pilot_gains,'post_switch_mse':shift_means},
      'historical_two_seed_gdn_natural_packet_arrival_gain_mean':arrival,'restricted_adaptation_64k':adaptation,
      'coupled_training_64k_paired_ratios':ratios,'historical_two_seed_gate_arrival_reduction_percent':attenuation,
      'verification_limits':['Checkpoint byte hashes are evaluator receipts, not newly rehashed weights.',
      'Survey, recency cross-fits, baseline comparisons, and rich-feedback ordinary scores are recomputed from bundled per-series predictions; other comparisons use archived numerical records.',
      'Rich-feedback paired confidence intervals are checked against archived records; bootstrap draws are not regenerated.',
      'Input fingerprints are checked against archived protocols; full observation paths are not regenerated.',
      'Restricted adaptation uses its original separate cohort, not pooled with canonical scores.']}
    if (D/'survey_replication/manifest.json').is_file():
        from build_tables import SURVEY_FAMILIES, survey_replication_rows
        extra = survey_replication_rows(D/'survey_replication')
        extras = {(r['model'],r['train_length'],r['seed']) for r in extra}
        additional = sum(m in SURVEY_FAMILIES for m,length,seed in extras)
        assert additional == 10 and len(extras) == 11
        report['survey_checkpoint_coverage'] = dict(archived_recurrent=n,
            additional_recurrent=additional, total_recurrent=n+additional,
            additional_ordinary_transformer=len(extras)-additional)
    from verify_packet_scores import verify as verify_packet_scores
    verify_packet_scores()
    report['final_three_seed_packet_scores_verified'] = True
    if (D/'schedule_packet_replication/inputs.json').is_file():
        from verify_schedule_packets import verify as verify_schedule
        report['independent_schedule_packet_estimates_checked'] = verify_schedule()
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
