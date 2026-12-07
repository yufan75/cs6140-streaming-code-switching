"""Render only measured diagnostics; titles identify cohort and sample size."""
import csv
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/switchlingua-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
HERE=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
COLORS=['#2878A0','#E59B38','#74569C']
PAIRS=['yue_en','philippines_en','ms_en']; LABELS=['yue','ph','ms']
def read(name): return list(csv.DictReader((HERE/'results'/name).open()))
def save(fig,name):
    fig.savefig(HERE/'figures'/name,bbox_inches='tight',facecolor='white');plt.close(fig)
def percent(ax): ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
s=read('language_pair_summary.csv'); m={r['pair']:r for r in s if r['model']=='mbert_multitask'}
fig,ax=plt.subplots(figsize=(9,4.8));x=np.arange(3)
for i,key in enumerate(['precision','recall','switch_f1']):
 ax.bar(x+(i-1)*.23,[float(m[p][key+'_mean']) for p in PAIRS],.23,yerr=[float(m[p][key+'_sd']) for p in PAIRS],capsize=4,color=COLORS[i],label=key.replace('switch_f1','Switch F1').title())
ax.set_xticks(x);ax.set_xticklabels([f'{l}\nN={int(float(m[p]["positions_mean"])):,}; switches={int(float(m[p]["gold_switches_mean"]))}' for p,l in zip(PAIRS,LABELS)])
ax.set_ylim(0,.85);percent(ax);ax.legend(ncol=3,frameon=False);ax.set_title('Difficult pairs: precision and recall both matter\nmBERT multitask · final test · 3 seeds, mean ± sample SD',pad=15)
save(fig,'01_difficult_pairs.png')
fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True);pairs=sorted([p for p in m if p not in ['overall','remaining_11']],key=lambda p:float(m[p]['switch_f1_mean']))
for ax,key,label in zip(axes,['fpr','fnr'],['False-positive rate: FP / all gold negatives','False-negative rate: FN / all gold switches']):
 vals=[float(m[p][key+'_mean']) for p in pairs];err=[float(m[p][key+'_sd']) for p in pairs]
 ax.barh(range(len(pairs)),vals,xerr=err,capsize=2,color=[COLORS[1] if p in PAIRS else COLORS[0] for p in pairs]);ax.set_yticks(range(len(pairs)));ax.set_yticklabels([p.replace('philippines','ph').replace('_en','') for p in pairs]);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_title(label);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
axes[0].invert_yaxis();fig.suptitle('Error rates use different denominators\nmBERT multitask · final test · 3 seeds, mean ± sample SD',y=1.04)
fig.text(.1,-.04,'N per pair is in language_pair_summary.csv; gold switches range from 176 to 580. Orange: focus pairs.',fontsize=10)
save(fig,'02_error_rates.png')
p=read('punctuation_summary.csv');p=[r for r in p if r['model']=='mbert_multitask']
fig,axes=plt.subplots(1,4,figsize=(14,4),sharey=True)
for ax,pair,label in zip(axes,PAIRS+['overall'],LABELS+['Overall']):
 rr={r['punctuation']:r for r in p if r['pair']==pair};ks=['none','sentence_end','other']
 vals=[float(rr[k]['recall_mean']) for k in ks];errs=[float(rr[k]['recall_sd']) for k in ks]
 ax.bar(range(3),vals,yerr=errs,capsize=3,color=COLORS);ax.set_xticks(range(3));ax.set_xticklabels(['None','Sentence\nend','Other']);ax.set_title(label);percent(ax);ax.set_ylim(0,1.18)
 for j,k in enumerate(ks): ax.text(j,vals[j]+errs[j]+.025,f'n={int(float(rr[k]["gold_switches_mean"]))}',ha='center',fontsize=9)
axes[0].set_ylabel('Switch recall');fig.suptitle('Switches without punctuation have lower recall\nmBERT multitask · final test · 3 seeds, mean ± sample SD · n = gold switches',y=1.08)
save(fig,'03_punctuation_recall.png')
d=read('direction_summary.csv');d=[r for r in d if r['model']=='mbert_multitask'];fig,ax=plt.subplots(figsize=(10,5));ps=PAIRS+['overall'];x=np.arange(4)
for i,k in enumerate(['into_English','back_to_original']):
 rr=[next(r for r in d if r['pair']==p and r['direction']==k) for p in ps];vals=[float(r['recall_mean']) for r in rr];errs=[float(r['recall_sd']) for r in rr]
 ax.bar(x+(i-.5)*.34,vals,.34,yerr=errs,capsize=3,color=COLORS[i],label=k.replace('_',' '))
 for j,r in enumerate(rr): ax.text(j+(i-.5)*.34,vals[j]+errs[j]+.015,f'n={int(float(r["gold_switches_mean"]))}',ha='center',fontsize=9)
ax.set_xticks(x);ax.set_xticklabels(LABELS+['Overall']);ax.set_ylim(0,.98);percent(ax);ax.legend(frameon=False,ncol=2);ax.set_ylabel('Recall on gold switches');ax.set_title('Returning to the original language is not always easier\nmBERT multitask · final test · 3 seeds, mean ± sample SD · n = gold switches',pad=15)
save(fig,'04_direction_recall.png')
c=read('model_comparison.csv');fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
for ax,bb in zip(axes,['mbert','xlmr']):
 for i,key in enumerate(['fp','fn']):
  vals=[];errs=[]
  for pair in PAIRS:
   v=[float(r[key+'_delta_switch_only_minus_multitask']) for r in c if r['backbone']==bb and r['pair']==pair];vals.append(np.mean(v));errs.append(np.std(v,ddof=1))
  ax.bar(np.arange(3)+(i-.5)*.34,vals,.34,yerr=errs,capsize=4,color=COLORS[i],label=key.upper())
 ax.axhline(0,color='#555',lw=1);ax.set_xticks(range(3));ax.set_xticklabels(LABELS);ax.set_title(bb);ax.legend(frameon=False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
axes[0].set_ylabel('Change in error count (switch-only − multitask)');fig.suptitle('Switch-only changes false positives and false negatives differently\nFinal test · 3 paired seeds, mean ± sample SD',y=1.06)
fig.text(.1,-.04,'Negative = fewer errors. Each backbone uses its own subwords; these are count changes, not matched-error overlaps.',fontsize=10)
save(fig,'05_model_error_changes.png')
print('Saved 5 figures')
