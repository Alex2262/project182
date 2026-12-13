#!/usr/bin/env python3
"""Regenerate the final paper figures from the bundled CPU-readable data."""
from pathlib import Path
import argparse
import csv
import json
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'project182-mpl'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter
from build_tables import survey_rows

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
H = np.array([512, 1024, 2048, 4096, 8192, 16384, 32768, 65536])
MODELS = ['delta_net', 'gated_deltanet', 'kda', 'gated_deltanet2', 'iso_kdn', 'transformer', 'bayes']
LABEL = dict(zip(MODELS, ['DeltaNet', 'GDN', 'KDA', 'GDN-2', 'Iso-KDN', 'Transformer', 'Bayes']))
COLOR = dict(zip(MODELS, ['#8c6d31', '#c44e52', '#8172b3', '#dd8452', '#55a868', '#2c7fb8', '#222222']))
SURVEY_STYLES = {
    'delta_net': ('-', 'p'), 'gated_deltanet': ('-', 'o'),
    'kda': ('--', 's'), 'gated_deltanet2': ('-.', '^'),
    'iso_kdn': (':', 'D'), 'transformer': ('-', 'v'), 'bayes': ('--', ''),
}
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'axes.labelsize':9,
    'axes.titlesize':10, 'legend.fontsize':8, 'xtick.labelsize':8, 'ytick.labelsize':8,
    'axes.spines.top':False, 'axes.spines.right':False, 'lines.linewidth':1.6,
    'pdf.fonttype':42, 'savefig.dpi':180})

def rows(name):
    with (DATA / name).open() as f: return list(csv.DictReader(f))

def js(name): return json.loads((DATA / name).read_text())

def select(rs, **kw): return [r for r in rs if all(str(r[k]) == str(v) for k,v in kw.items())]

def curve(rs, x='history', y='mse', seed=None):
    if seed is not None: rs = select(rs, seed=seed)
    xs = sorted({int(r[x]) for r in rs})
    values = [[float(r[y]) for r in rs if int(r[x]) == t] for t in xs]
    return np.array(xs), np.array([np.mean(v) for v in values]), np.array([min(v) for v in values]), np.array([max(v) for v in values])

def draw(ax, rs, label, color, x='history', y='mse', seed=None, ls='-'):
    xx, yy, lo, hi = curve(rs,x,y,seed)
    if not len(xx): raise ValueError('Empty plotted series: '+label)
    ax.plot(xx, yy, label=label, color=color, ls=ls, marker='o', ms=2.5)
    if seed is None: ax.fill_between(xx,lo,hi,color=color,alpha=.12,lw=0)

def history_axis(ax, ylabel='Oracle-mean MSE'):
    ax.set_xscale('log',base=2); ax.set_yscale('log')
    ax.set_xticks([512,2048,8192,32768,65536],['512','2k','8k','32k','64k'])
    ax.set_xlabel('Observed history (transitions)'); ax.set_ylabel(ylabel)
    ax.grid(alpha=.18,which='major')

def legend(fig, ax, ncol=4, y=1.01):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,y),ncol=ncol,frameon=False)

def save(fig,name,out):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(out/(name+'.png'),bbox_inches='tight')
    plt.close(fig)

def archive_figures(out):
    out.mkdir(parents=True,exist_ok=True)
    survey=rows('survey.csv'); packet=rows('packet.csv'); gate=rows('gate.csv')
    adapt=js('adaptation.json')['metrics']; decay=rows('decay_full_scale/metrics.csv')
    summary=js('decay_full_scale/summary.json'); probe=js('probe.json')
    # Main 1: same survey models and reference cohorts, two training lengths.
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.65),sharey=True)
    for ax,length in zip(axs,[512,4096]):
        for model in MODELS:
            rr=select(survey,model=model,train_length=length,metric='oracle_mse')
            draw(ax,rr,LABEL[model],COLOR[model],x='position',y='estimate',ls='--' if model=='bayes' else '-')
        history_axis(ax); ax.set_title(f'Training history: {length:,}')
    axs[1].set_ylabel(''); legend(fig,axs[0]); fig.tight_layout(rect=(0,0,1,.85))
    save(fig,'history',out)
    # Main 2: natural packets, same original checkpoints throughout.
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.65))
    for ax,metric in zip(axs,['gain','normalized_sse']):
        for model,col,lab in [('original_gdn',COLOR['gated_deltanet'],'GDN'),('transformer',COLOR['transformer'],'Transformer')]:
            draw(ax,select(packet,model=model,prefix=8192,metric=metric),lab,col,x='lag',y='estimate')
        ax.set_xscale('symlog',linthresh=512,base=2)
        ax.set_xticks([0,512,2048,8192],['Arrival','512','2k','8k'])
        ax.set_xlabel('Observations after the packet'); ax.grid(alpha=.18)
    axs[0].axhline(1,color='#222222',ls='--',lw=1,label='Bayes'); axs[0].set_ylabel('Response gain'); axs[0].set_ylim(-.6,13)
    axs[1].set_yscale('log'); axs[1].axhline(1,color='#777777',ls=':',lw=1,label='Zero-response error')
    axs[1].set_ylabel('Normalized response error'); axs[1].text(.03,.04,'Bayes error = 0',transform=axs[1].transAxes,fontsize=8)
    axs[0].legend(frameon=False); axs[1].legend(frameon=False,loc='upper right')
    fig.text(.5,.98,'Same prefix  →  packet A or B (same endpoint)  →  same continuation',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,0,1,.92)); save(fig,'packet',out)
    # Main 3: two separately controlled studies; never pool their cohorts.
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.65))
    for cond,lab,col in [('original','Parent',COLOR['gated_deltanet']),('keys','Keys only','#8172b3'),('key_alpha',r'Keys + decay','#55a868'),('full','Full fine-tuning','#2c7fb8')]:
        draw(axs[0],select(adapt,condition=cond),lab,col)
    rr=select(decay,section='B',cohort='ar1_comparison_v1',condition='trained_schedule')
    for cond,lab,col in [('trained_base','Retrained base',COLOR['gated_deltanet']),('trained_coupled_train','Coupled schedule','#55a868'),('trained_rls','Write decay, no fading','#8172b3')]:
        draw(axs[1],select(rr,model=cond),lab,col)
    axs[1].plot(H,summary['transformer_mean_mse'],color=COLOR['transformer'],ls=':',label='Transformer reference')
    axs[1].plot(H,summary['bayes_mse'],color='#222222',ls='--',label='Bayes')
    for ax in axs: history_axis(ax); ax.legend(frameon=False,fontsize=7,loc='lower left')
    axs[0].set_title('Fine-tuning on 16k histories'); axs[1].set_title('Training on 512-step histories'); axs[1].set_ylabel('')
    fig.tight_layout(); save(fig,'updates',out)
    # Main 4: paired original rows from the gate study, not the natural-packet study.
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.65))
    for seed,marker,col,offset in [(185,'o','#2c7fb8',-.08),(186,'s','#c44e52',.08)]:
        for i,model in enumerate(['native','B','D']):
            r=select(gate,seed=seed,model=model,position=0,metric='attenuation_ratio')[0]
            v=100*(1-float(r['estimate'])); lo=100*(1-float(r['hi95'])); hi=100*(1-float(r['lo95']))
            axs[0].errorbar(i+offset,v,yerr=[[v-lo],[hi-v]],fmt=marker,color=col,capsize=2,label=f'Seed {seed}' if i==0 else None)
        for i,key in enumerate(['current_key_read','fixed_key_read']):
            v=100*probe['per_seed'][str(seed)][key]['single_history_balanced_accuracy']
            axs[1].plot(i+offset,v,marker,color=col,label=f'Seed {seed}' if i==0 else None)
    b=select(gate,seed=185,model='bayes',position=0,metric='attenuation_ratio')[0]
    axs[0].axhline(100*(1-float(b['estimate'])),color='#222222',ls='--',label='Bayes')
    axs[0].set_xticks(range(3),['Original','Current-key\nread','Read + explicit\nevidence']); axs[0].set_ylim(0,57)
    axs[0].set_ylabel('Response reduction (%)'); axs[0].set_title('Stronger prior, same history length')
    axs[0].legend(frameon=False,fontsize=7,loc='upper left',bbox_to_anchor=(0,.88))
    axs[1].set_xticks([0,1],['Current-key read','Fixed-key read']); axs[1].set_xlim(-.45,1.45); axs[1].set_ylim(45,105)
    axs[1].axhline(50,color='#777777',ls=':',lw=1); axs[1].set_ylabel('Single-history accuracy (%)'); axs[1].set_title('Decoding strong versus weak histories')
    axs[1].legend(frameon=False,fontsize=7,loc='center right')
    for ax in axs: ax.grid(axis='y',alpha=.18)
    fig.tight_layout(); save(fig,'memory_access',out)
    # Appendix: visible per-seed architecture curves.
    fig,axs=plt.subplots(2,2,figsize=(7.1,4.5),sharey=True)
    for row,seed in enumerate([185,186]):
        for col,length in enumerate([512,4096]):
            ax=axs[row,col]
            for model in MODELS:
                rr=select(survey,model=model,train_length=length,metric='oracle_mse')
                draw(ax,rr,LABEL[model],COLOR[model],x='position',y='estimate',seed=0 if model=='bayes' else seed,ls='--' if model=='bayes' else '-')
            history_axis(ax); ax.set_title(f'Seed {seed}, training {length:,}')
    legend(fig,axs[0,0]); fig.tight_layout(rect=(0,0,1,.89)); save(fig,'survey_by_seed',out)
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.6),sharey=True)
    for ax,length in zip(axs,[512,4096]):
        for i,model in enumerate(MODELS[:5]):
            for seed,marker,off in [(185,'o',-.08),(186,'s',.08)]:
                r=select(survey,model=model,train_length=length,metric='attenuation_ratio',seed=seed)[0]
                ax.plot(i+off,100*(1-float(r['estimate'])),marker,color=COLOR[model])
        ax.axhline(50.7052284894,color='#222222',ls='--',label='Bayes')
        ax.set_xticks(range(5),['Delta','GDN','KDA','GDN-2','Iso-KDN'],rotation=30,ha='right'); ax.set_ylim(0,57)
        ax.set_title(f'Training history: {length:,}'); ax.set_ylabel('Response reduction (%)'); ax.grid(axis='y',alpha=.18)
    axs[1].set_ylabel(''); fig.tight_layout(); save(fig,'survey_strength',out)
    # Supplementary control ratios keep failed arms from flattening the useful curves.
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.8))
    for ax,key,title in zip(axs,['B_ratio_to_retrained_base','A_ratio_to_alex_baseline'],['Trained schedules','Frozen test-time schedules']):
        conds=['coupled_train','rls','learned2','alpha1_only','split'] if key.startswith('B') else ['coupled_eq','beta_only','alpha_slow_only','alpha1_only','beta_alpha1']
        names=['Coupled','No fade +\nwrite decay','Learned p','No fading','Write only'] if key.startswith('B') else ['Coupled','Write only','Fade only','No fading','No fade +\nwrite decay']
        for i,c in enumerate(conds):
            v=summary[key][c]['65536']['per_seed']
            for j,(seed,mark) in enumerate([(185,'o'),(186,'s'),(188,'^')]):ax.plot(i+(j-1)*.12,v[str(seed)],mark,ms=4,label=f'Seed {seed}' if i==0 else None)
        ax.axhline(1,color='k',ls='--',lw=1); ax.set_yscale('log'); ax.set_ylabel('64k error / paired baseline'); ax.set_xticks(range(5),names,rotation=25,ha='right'); ax.set_title(title); ax.grid(axis='y',alpha=.18)
    axs[0].legend(frameon=False,fontsize=7); fig.tight_layout(); save(fig,'schedule_controls',out)
    shift=[]
    for seed in [185,186,188]: shift+=js(f'decay_full_scale/shift_s{seed}/shift.json')['rows']
    fig,ax=plt.subplots(figsize=(7.1,2.5))
    for model,lab,col in [('trained_base','Retrained base','#c44e52'),('trained_coupled_train','Coupled training','#55a868'),('trained_rls','Write decay, no fading','#8172b3')]:
        draw(ax,[r for r in shift if r['model']==model and int(r['lag_after_switch'])>0],lab,col,x='lag_after_switch')
    ax.set_xscale('log',base=2); ax.set_yscale('log'); ax.set_xticks([256,1024,4096,8192,24576],['256','1k','4k','8k','24k'])
    ax.set_xlabel('Observations after coefficient change'); ax.set_ylabel('Oracle-mean MSE'); ax.grid(alpha=.18); ax.legend(frameon=False,ncol=3,fontsize=8)
    fig.tight_layout(); save(fig,'regime_shift',out)
    # Baseline decomposition: per-seed state and read contributions at the same query.
    mem=rows('memory.csv'); fig,axs=plt.subplots(2,3,figsize=(7.1,4.0),sharex=True)
    for j,seed in enumerate([185,186,188]):
        for i,(metric,ylab) in enumerate([('state_relative_norm','Relative state norm'),('readout_relative_norm','Relative read norm')]):
            ax=axs[i,j]
            for variant,label,col in [('original','Original','#c44e52'),('key_alpha','Adapted','#55a868')]:
                rr=select(mem,seed=seed,query=65536,layer=3,variant=variant)
                if not rr and variant=='key_alpha':
                    rr=select(mem,seed=seed,query=65536,layer=3,variant='adapted')
                if rr:
                    xx,yy,_,_=curve(rr,x='age_low',y=metric)
                    ax.plot(range(len(xx)),yy,'o-',color=col,label=label,ms=3)
                    ax.set_xticks(range(len(xx)),['0','.5k','2k','8k','32k'][:len(xx)],rotation=30)
            ax.set_yscale('log'); ax.grid(alpha=.18); ax.set_title(f'Seed {seed}' if i==0 else '')
            if j==0:ax.set_ylabel(ylab)
            if i==1:ax.set_xlabel('Write age, lower bound')
    axs[0,0].legend(frameon=False,fontsize=7); fig.tight_layout(); save(fig,'memory_bands',out)
    # Logged training objectives and matched checkpoint validation are different measurements.
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.6))
    for arm,label,col in [('base','Retrained base','#c44e52'),('coupled_train','Coupled training','#55a868')]:
        rr=[]
        for seed in [185,186,188]:
            rr += [dict(r,seed=seed) for r in js(f'decay_full_scale/training/{arm}_s{seed}.json')]
        draw(axs[0],rr,label,col,x='step',y='loss')
    axs[0].set_ylim(.249,.275);axs[0].axhline(.25,color='#222222',ls=':',lw=1)
    axs[0].set_ylabel('Noisy-target training MSE');axs[0].set_xlabel('Optimizer step');axs[0].legend(frameon=False,fontsize=7)
    val=js('validation_curves.json')
    for family,label,col in [('gdn','GDN, trained 512','#c44e52'),('transformer','Transformer, trained 512','#2c7fb8')]:
        rr=select(val,family=family,train_length=512,target='noisy',history=65536)
        draw(axs[1],rr,label,col,x='step')
    axs[1].set_yscale('log');axs[1].set_ylabel('64k validation oracle-mean MSE');axs[1].set_xlabel('Optimizer step');axs[1].legend(frameon=False,fontsize=7)
    for ax in axs:ax.grid(alpha=.18)
    fig.tight_layout();save(fig,'learning',out)
    # Every training curve available in the snapshots, plotted by training length.
    if (DATA/'survey_training.json').exists():
        training=js('survey_training.json'); fig,axs=plt.subplots(1,2,figsize=(7.1,2.7))
        for ax,length in zip(axs,[512,4096]):
            for model in MODELS[:5]:
                rr=[r for r in training if r['model']==model and r['train_length']==length]
                draw(ax,rr,LABEL[model],COLOR[model],x='step',y='loss')
            ax.set_xlabel('Optimizer step'); ax.set_ylabel('Training MSE'); ax.set_title(f'Training history: {length:,}'); ax.set_yscale('log'); ax.grid(alpha=.18)
        legend(fig,axs[0],ncol=5);fig.tight_layout(rect=(0,0,1,.85));save(fig,'survey_training',out)


# The paper is 5.5 inches wide. Generate at the final size so labels stay legible.
def paper_style():
    plt.rcParams.update({
        'font.size': 8,
        'axes.labelsize': 8,
        'axes.titlesize': 8,
        'axes.titleweight': 'normal',
        'legend.fontsize': 7.5,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'text.color': '#333333',
        'axes.labelcolor': '#333333',
        'xtick.color': '#444444',
        'ytick.color': '#444444',
        'axes.edgecolor': '#777777',
        'axes.linewidth': 0.65,
        'lines.linewidth': 1.4,
        'axes.labelpad': 1.5,
        'xtick.major.pad': 2,
        'ytick.major.pad': 2,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
    })


def paper_save(fig, name, out):
    # Do not tight-crop: that would change the specified printed width.
    fig.savefig(out/(name+'.pdf'), metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(out/(name+'.png'), dpi=200)
    plt.close(fig)


def paper_curve(ax, rs, label, color, x='history', y='mse', ls='-', marker='o', markevery=None):
    if not rs:
        raise ValueError('No data for '+label)
    xx,yy,lo,hi=curve(rs,x,y)
    ax.fill_between(xx,lo,hi,color=color,alpha=.13,lw=0,zorder=1)
    ax.plot(xx,yy,label=label,color=color,ls=ls,marker=marker,ms=3.4,
            markerfacecolor='white',markeredgewidth=.85,markevery=markevery,zorder=3)


def paper_history_axis(ax, ylabel=True):
    ax.set_xscale('log',base=2); ax.set_yscale('log')
    ax.set_xticks(H,['512','1k','2k','4k','8k','16k','32k','64k'])
    ax.set_xlabel('Observed transitions')
    if ylabel:ax.set_ylabel('Oracle-mean MSE')
    ax.grid(alpha=.16,which='major')
    ax.tick_params(axis='both',which='minor',length=0)
    ax.margins(x=.035)


def panel_legend(ax, ncol=3):
    return ax.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=ncol,
        frameon=False,columnspacing=.45,handlelength=.95,handletextpad=.23,
        borderaxespad=0,labelspacing=.12)


def packet_schematic(fig):
    ax=fig.add_axes([.105,.78,.845,.20],frameon=False)
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.set_axis_off()
    ink='#60656b'
    ax.plot([0,.21],[.45,.45],color=ink,lw=1.1)
    ax.text(.10,.58,'Shared prefix',ha='center',fontsize=7.5)
    for level,name in ((.60,'Packet A'),(.28,'Packet B')):
        ax.plot([.21,.26,.49],[.45,level,level],color=ink,lw=1.1)
        ax.text(.37,level,name,ha='center',va='center',fontsize=7.4,
                backgroundcolor='white')
        ax.plot([.49,.93],[level,level],color=ink,lw=1.1)
        ax.plot([.49,.93],[level,level],'o',ms=3,mfc='white',mec=ink)
    ax.text(.71,.69,'Identical continuation',ha='center',va='bottom',fontsize=7.5)
    ax.text(.49,.075,'Arrival',ha='center',va='center',fontsize=7.1)
    ax.text(.93,.075,'8k later',ha='center',va='center',fontsize=7.1)


def main(out, archive=False):
    out.mkdir(parents=True,exist_ok=True)
    paper_style()
    survey=survey_rows()
    packet=rows('packet_revision/natural.csv')
    adapt=js('adaptation.json')['metrics']; gradient=rows('gradient.csv')
    decay=rows('decay_full_scale/metrics.csv'); summary=js('decay_full_scale/summary.json')
    ordinary_ref=np.load(DATA/'ordinary_reference.npz')
    adaptation_ref=np.load(DATA/'adaptation_reference.npz')

    # 1. Architectural breadth, with a common legend outside the two panels.
    fig,axs=plt.subplots(1,2,figsize=(5.5,1.97),sharey=True)
    fig.subplots_adjust(left=.099,right=.98,bottom=.200,top=.789,wspace=.14)
    for ax,length in zip(axs,[512,4096]):
        for model in MODELS:
            rr=select(survey,model=model,train_length=length,metric='oracle_mse')
            line,mark=SURVEY_STYLES[model]
            # Interleave markers on the four overlapping curves without moving any data.
            markevery=([MODELS.index(model)-1,MODELS.index(model)+3]
                       if model in MODELS[1:5] else None)
            paper_curve(ax,rr,LABEL[model],COLOR[model],x='position',y='estimate',
                        ls=line,marker=mark,markevery=markevery)
        paper_history_axis(ax,ylabel=ax is axs[0])
        ax.set_title(f'{length:,}-step training',pad=2.5)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.53,1.02),
               ncol=7,frameon=False,columnspacing=.55,handlelength=.95,handletextpad=.28)
    paper_save(fig,'history',out)

    # 2. Fixed-state training changes. Each panel uses its own matched reference.
    fig,axs=plt.subplots(1,2,figsize=(5.5,2.10),sharey=True)
    fig.subplots_adjust(left=.099,right=.98,bottom=.191,top=.733,wspace=.14)
    gdn_colors=['#c44e52','#bc7a9a','#9b77b5','#65499a']
    for cond,lab,col in zip(['gdn512','gdn1024','gdn2048','gdn4096'],
                             ['512','1k','2k','4k'],gdn_colors):
        paper_curve(axs[0],select(gradient,condition=cond),lab,col)
    paper_curve(axs[0],select(gradient,condition='transformer'),'Transformer',COLOR['transformer'])
    axs[0].plot(ordinary_ref['histories'],np.mean((ordinary_ref['bayes']-ordinary_ref['oracle'])**2,axis=0),
                color=COLOR['bayes'],ls='--',label='Bayes')
    for cond,lab,col,ls,mark,markevery in [('original','Parent',COLOR['gated_deltanet'],'-','o',None),
            ('key_alpha','Keys + decay','#26966f','-','D',(0,2)),
            ('full','Full','#bd6d15','--','s',(1,2)),
            ('transformer','Transformer',COLOR['transformer'],'-','v',None)]:
        paper_curve(axs[1],select(adapt,condition=cond),lab,col,ls=ls,marker=mark,markevery=markevery)
    axs[1].plot(adaptation_ref['histories'],np.mean((adaptation_ref['bayes']-adaptation_ref['oracle'])**2,axis=0),
                color=COLOR['bayes'],ls='--',label='Bayes')
    for ax in axs:
        paper_history_axis(ax,ylabel=ax is axs[0]);panel_legend(ax)
        ax.set_ylim(3e-6,9e-4)
    fig.text(axs[0].get_position().x0 + axs[0].get_position().width / 2, .986,
             'GDN training length', ha='center', va='top', fontsize=8)
    fig.text(axs[1].get_position().x0 + axs[1].get_position().width / 2, .986,
             'Fine-tuning on 16k histories', ha='center', va='top', fontsize=8)
    paper_save(fig,'capacity',out)

    # 3. Two different questions: how influence lasts; how evidence changes it.
    # Native fixed-strength scores are not replaced by the FP32 gate-study baseline.
    strength=rows('packet_revision/strength.csv')
    fig,axs=plt.subplots(1,2,figsize=(5.5,2.60))
    fig.subplots_adjust(left=.080,right=.975,bottom=.16,top=.591,wspace=.51)
    packet_schematic(fig)
    models=[('original_gdn',COLOR['gated_deltanet'],'GDN','-','o'),
            ('transformer',COLOR['transformer'],'Transformer','-.','s'),
            ('bayes',COLOR['bayes'],'Bayes','--','')]
    for model,col,lab,ls,mark in models[:2]:
        per_seed=[r for r in select(packet,model=model,prefix=8192,metric='gain')
                  if r['seed'] in ('185','186','187')]
        paper_curve(axs[0],per_seed,lab,col,x='lag',y='estimate',ls=ls,marker=mark)
    axs[0].axhline(1,color=COLOR['bayes'],ls='--',lw=1.5,label='Bayes')
    axs[0].set_xscale('symlog',linthresh=512,base=2)
    axs[0].set_xlim(-50,9500)
    axs[0].set_xticks([0,512,2048,8192],['Arrival','512','2k','8k'])
    axs[0].set_ylim(-.4,12);axs[0].set_yticks([0,4,8,12])
    axs[0].set_xlabel('Observations after packet');axs[0].set_ylabel('Response gain')
    axs[0].set_title('After an 8k prefix',pad=2.5)
    for model,col,lab,ls,mark in models:
        per_seed=[r for r in select(strength,model=model,metric='relative_arrival',delay=0)
                  if r['seed'] in ('185','186','187','reference')]
        energy=sorted({float(r['median_series_sxx_relative_to_scale_1']) for r in per_seed})
        responses=[[float(r['estimate']) for r in per_seed
                    if float(r['median_series_sxx_relative_to_scale_1'])==x] for x in energy]
        axs[1].fill_between(energy,np.min(responses,axis=1),np.max(responses,axis=1),
                            color=col,alpha=.13,lw=0)
        axs[1].plot(energy,np.mean(responses,axis=1),color=col,ls=ls,marker=mark,
                    ms=3.4,mfc='white',mew=.85,label=lab)
    axs[1].set_xticks([.663,1.,1.412],['0.66','1.00','1.41'])
    axs[1].set_yticks([.75,1,1.25,1.5])
    axs[1].set_xlabel('Relative prior regressor energy');axs[1].set_ylabel('Relative response')
    axs[1].set_title('At arrival, same length',pad=2.5)
    for ax in axs:ax.grid(alpha=.16)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.53,.773),ncol=3,frameon=False,
               handlelength=1.35,columnspacing=.9)
    paper_save(fig,'packet',out)

    # 4. Full-scale trained schedules, with their matched retrained control.
    fig,axs=plt.subplots(1,2,figsize=(5.5,2.28))
    fig.subplots_adjust(left=.097,right=.974,bottom=.18,top=.708,wspace=.32)
    rr=select(decay,section='B',cohort='ar1_comparison_v1',condition='trained_schedule')
    models=[('trained_base','Baseline',COLOR['gated_deltanet'],'-','o'),
            ('trained_coupled_train','Coupled','#18815f','--','s'),
            ('trained_rls','Write decay, no fading','#795aa1','-.','^')]
    for model,lab,col,ls,mark in models:
        paper_curve(axs[0],select(rr,model=model),lab,col,ls=ls,marker=mark)
    axs[0].plot(H,summary['transformer_mean_mse'],color=COLOR['transformer'],ls=':',label='Transformer')
    axs[0].plot(H,summary['bayes_mse'],color=COLOR['bayes'],ls='--',label='Bayes')
    paper_history_axis(axs[0]);axs[0].set_ylim(3e-6,9e-4)
    shift=[]
    for seed in [185,186,188]:
        shift += [dict(r,seed=seed) for r in js(f'decay_full_scale/shift_s{seed}/shift.json')['rows']]
    for model,lab,col,ls,mark in models:
        paper_curve(axs[1],[r for r in shift if r['model']==model and int(r['lag_after_switch'])>0],
                    lab,col,x='lag_after_switch',ls=ls,marker=mark)
    axs[1].set_xscale('log',base=2);axs[1].set_yscale('log')
    axs[1].set_xticks([256,1024,4096,8192,24576],['256','1k','4k','8k','24k'])
    axs[1].set_xlabel('Observations after change');axs[1].grid(alpha=.16)
    axs[1].set_ylim(2e-4,.4);axs[1].tick_params(which='minor',length=0)
    for ax,title in zip(axs,['Stationary coefficient','After the coefficient changes']):
        ax.set_title(title,fontsize=8,y=1.40,pad=0)
        panel_legend(ax,ncol=2)
    paper_save(fig,'schedules',out)

    # One supplementary plot retains training and validation trajectories.
    fig,axs=plt.subplots(1,2,figsize=(5.5,1.93))
    fig.subplots_adjust(left=.095,right=.976,bottom=.205,top=.766,wspace=.46)
    for arm,label,col,ls in [('base','Baseline',COLOR['gated_deltanet'],'-'),('coupled_train','Coupled','#26966f','--')]:
        rr=[]
        for seed in [185,186,188]:
            rr += [dict(r,seed=seed) for r in js(f'decay_full_scale/training/{arm}_s{seed}.json')]
        paper_curve(axs[0],rr,label,col,x='step',y='loss',marker='',ls=ls)
    axs[0].set_yscale('log')
    axs[0].set_ylim(.245,.73)
    axs[0].axhline(.25,color=COLOR['bayes'],ls=':',lw=.9)
    axs[0].set_yticks([.25,.4,.65],['0.25','0.40','0.65'])
    axs[0].set_yticks([], minor=True)
    axs[0].set_ylabel('Noisy-target MSE');axs[0].set_xlabel('Optimizer step')
    axs[0].set_title('Schedule training',pad=2.5)
    val=js('validation_curves.json')
    for family,label,col in [('gdn','GDN',COLOR['gated_deltanet']),('transformer','Transformer',COLOR['transformer'])]:
        paper_curve(axs[1],select(val,family=family,train_length=512,target='noisy',history=65536),label,col,x='step')
    axs[1].set_yscale('log');axs[1].set_ylabel('64k oracle-mean MSE');axs[1].set_xlabel('Optimizer step')
    axs[1].set_title('Baseline validation',pad=2.5)
    axs[1].set_xticks([625,1250,1875,2500],['625','1250','1875','2500'])
    for ax in axs:
        ax.grid(alpha=.16);ax.legend(loc='lower center',bbox_to_anchor=(.5,1.12),ncol=2,frameon=False,
                                    handlelength=1.5,columnspacing=.6,handletextpad=.3)
    paper_save(fig,'learning',out)
    if archive:
        archive_figures(out/'archive')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'figures')
    parser.add_argument('--archive',action='store_true',help='Also regenerate the extended figure archive in OUTPUT/archive/.')
    args=parser.parse_args()
    main(args.output,archive=args.archive)
