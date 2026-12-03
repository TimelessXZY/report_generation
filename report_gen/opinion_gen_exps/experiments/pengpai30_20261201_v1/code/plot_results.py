"""Standalone scientific figure from completed held-out summary; no API calls."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'analysis/test'
if json.loads((out/'pending.json').read_text()):raise RuntimeError('Incomplete test comparison')
s=json.loads((out/'summary.json').read_text());styles={'Ours_native':('Native','#7B3294','*'),'B0':('B0: direct','#0072B2','o'),'B1':('B1: self-revision','#009E73','s'),'B2':('B2: experts','#8C564B','^'),'Ours_v2':('Ours v2','#E69F00','D'),'Ours_v3':('Ours v3','#CC79A7','P')}
fig,ax=plt.subplots(figsize=(9,5.4));points=[]
for method,values in s.items():
 label,color,marker=styles[method];x,y=values['ASD'],values['Q'];assert x is not None and y is not None
 ax.scatter(x,y,s=170 if method=='Ours_native' else 95,c=color,marker=marker,label=label,edgecolors='white',linewidths=.7,zorder=3)
 points.append({'method':method,'ASD':x,'Q':y,'n':values['expected']})
xs=[p['ASD'] for p in points];ys=[p['Q'] for p in points];px=max(.008,(max(xs)-min(xs))*.22);py=max(.06,(max(ys)-min(ys))*.22)
ax.set_xlim(min(xs)-px,max(xs)+px);ax.set_ylim(min(ys)-py,max(ys)+py)
ax.set_xlabel('ASD: mean semantic distance (higher = more different)',fontsize=10);ax.set_ylabel('Q: mean quality score / 5 (model judges)',fontsize=10)
ax.grid(alpha=.2,zorder=0);ax.spines[['top','right']].set_visible(False);ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False)
fig.suptitle('Quality and semantic diversity',fontsize=15,y=.98);ax.set_title(f"{points[0]['n']} held-out questions; mean values; axes zoomed",fontsize=10,pad=12)
fig.text(.08,.035,'ASD is not coverage or correctness. See paired bootstrap intervals and opinion counts in the report.',fontsize=8)
fig.text(.08,.008,'Source: analysis/test/rows.csv. Two external model judges; no independent human calibration.',fontsize=8,color='#555555')
fig.subplots_adjust(left=.10,right=.76,bottom=.17,top=.84)
for suffix in ['png','svg']:fig.savefig(out/('quality_diversity.'+suffix),dpi=180,bbox_inches='tight',facecolor='white')
(out/'figure_data.json').write_text(json.dumps(points,indent=2)+'\n');print(out/'quality_diversity.png')
