"""Reuse the manuscript's plotting layout with all-Optimus scientific source data."""
import importlib.util,json,sys,shutil
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score,roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scrdti_20261116_all_optimus_kernels import ROOT,OUT
PAPER=ROOT/'outputs/reports/scrdti_revision_20261114/manuscript_optimuskg_v25_20261116'
SOURCE=ROOT/'outputs/reports/scrdti_revision_20261114/manuscript_minimal_v17'
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
def module(path,name):
 sys.path.insert(0,str(path.parent));spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def figure2():
 old=SOURCE/'manuscript/figs/fig2_current_model.pdf'
 df=pd.read_csv(OUT/'summary.csv').set_index(['regime','arm'])
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
 fig=plt.figure(figsize=(7.25,6.45));colors=['#b9bbb7','#d7cfb8','#7bbeb8','#087d77'];arms=['P','K-','R','F'];labels=['Pair only','No KG kernels + KGE','No KGE','Full']
 fig.text(.58,.974,'b',fontsize=10,weight='bold');fig.text(.795,.974,'Shared-backbone graph controls',ha='center',fontsize=8,weight='bold');fig.text(.795,.947,'Hetionet · separately refitted decision heads',ha='center',fontsize=6,color='#626c73')
 from matplotlib.patches import Patch
 fig.legend([Patch(color=c) for c in colors],labels,loc='upper center',bbox_to_anchor=(.795,.927),ncol=2,fontsize=6,frameon=False)
 for i,(reg,title) in enumerate(zip(['warm_start','drug_coldstart','protein_coldstart'],['Warm-start','Compound-disjoint','Target-disjoint'])):
  ax=fig.add_axes([.581,.635-i*.267,.405,.185]);x=np.arange(4);width=.18
  ax.axvspan(-.6,.6,color='#f2f7f7');ax.set_axisbelow(True);ax.grid(axis='y',lw=.45,color='#e7eded')
  for j,arm in enumerate(arms):
   r=df.loc[(reg,arm)];y=100*r[[m+'_mean' for m in ['auprc','auroc','f1','accuracy']]].to_numpy(float);s=100*r[[m+'_std' for m in ['auprc','auroc','f1','accuracy']]].to_numpy(float)
   ax.bar(x+(j-1.5)*width,y,width,color=colors[j],yerr=s,error_kw={'lw':.55,'capsize':1.1,'capthick':.55})
  ax.set(ylim=(0,105),xticks=x,xticklabels=['AUPRC','AUROC','F1','Accuracy']);ax.set_yticks([0,25,50,75,100]);ax.tick_params(axis='y',labelleft=False);ax.set_title(title,loc='left',fontsize=8,weight='bold',pad=9)
  if i==2:ax.text(1,1.07,'Full = No KGE (fixed recipe)',transform=ax.transAxes,ha='right',fontsize=5.6,color='#626c73')
 fig.savefig(FIG/'figure2_right.pdf');plt.close(fig)

def figure5(base_only=False):
 m=module(SOURCE/'figure5_source_data/plot_ad.py','adplot');m.OUT=FIG;m.SRC=OUT/'panels/ad/figure_source';m.SRC.mkdir(exist_ok=True)
 df=pd.read_csv(OUT/'panels/ad/scores.csv').rename(columns={'target_symbol':'target'});df['final_logit']=df.full_logit;df['pair_score']=df.pair_prob;df['final_score']=df.prob;df['final_rank']=df.rank_all;df['pair_rank']=df.rank_all_z_only;df['scrdti_score']=df.final_score.combine_first(df.pair_score)
 if base_only:
  m.OUT=FIG/'ad_base';m.SRC=OUT/'panels/ad/base_figure_source';df['final_logit']=df.b;df['final_score']=df.base_prob;df['final_rank']=df.base_rank;df['scrdti_score']=df.base_prob.combine_first(df.pair_score)
 curated=pd.read_csv(m.ORIGINAL/'figure5b_curated_pairs_source.csv').drop(columns='SCR-DTI score').merge(df.rename(columns={'drug':'Drug','target':'Target','scrdti_score':'SCR-DTI score'}),on=['Drug','Target'],validate='1:1')
 hypo=pd.read_csv(m.ORIGINAL/'figure5c_evidence_annotations_source.csv')
 m.render_v7(df,curated,hypo);shutil.copy2(m.OUT/'Figure5_current_SCR_DTI.pdf',FIG/('figS10_ad_earlier.pdf' if base_only else 'fig5_current_scr_dti.pdf'))

def disease_panels():
 for panel,title in [('ra','Rheumatoid arthritis'),('breast','Breast cancer')]:
  df=pd.read_csv(OUT/f'panels/{panel}/scores.csv');drugs=list(dict.fromkeys(df.drug));targets=list(dict.fromkeys(df.target_symbol));df['display_prob']=df.prob.combine_first(df.pair_prob);mat=df.pivot(index='drug',columns='target_symbol',values='display_prob').reindex(index=drugs,columns=targets)
  fig,axs=plt.subplots(1,3,figsize=(10.5,3.6),gridspec_kw={'width_ratios':[1.2,1.25,1]});plt.subplots_adjust(left=.13,right=.98,bottom=.25,top=.88,wspace=.7)
  cmap=plt.get_cmap('YlGnBu').copy();cmap.set_bad('#f0f1f1');im=axs[0].imshow(mat,vmin=0,vmax=1,cmap=cmap,aspect='auto');axs[0].set(xticks=range(len(targets)),xticklabels=targets,yticks=range(len(drugs)),yticklabels=drugs,title='Candidate scores');axs[0].tick_params(axis='x',rotation=45);fig.colorbar(im,ax=axs[0],fraction=.04,pad=.03)
  from matplotlib.patches import Rectangle
  for row_i,drug in enumerate(drugs):
   for col_i,target in enumerate(targets):
    if df.loc[df.drug.eq(drug)&df.target_symbol.eq(target),'prob'].isna().all():axs[0].add_patch(Rectangle((col_i-.5,row_i-.5),1,1,fill=False,hatch='////',edgecolor='#627f85',lw=.25))
  if 'curated_known_pair' in df:
   q=df[df.curated_known_pair.fillna(False).astype(str).str.lower().isin(['true','1','1.0'])].copy()
  else:q=df.head(0)
  if q.empty:q=df.nlargest(8,'prob')
  q=q.sort_values(['rank_all','rank_all_z_only']);q['plot_prob']=q.prob.combine_first(q.pair_prob);y=np.arange(len(q));axs[1].hlines(y,0,q.plot_prob,color='#cdd6d5');axs[1].scatter(q.plot_prob,y,color='#126e68',s=15);axs[1].set(yticks=y,yticklabels=[f'{int(r.rank_all):02d} {r.drug}–{r.target_symbol}' if pd.notna(r.rank_all) else f'{int(r.rank_all_z_only):02d}* {r.drug}–{r.target_symbol}' for r in q.itertuples()],xlim=(0,1),xlabel='SCR-DTI score',title='Reference-pair ranking');axs[1].invert_yaxis()
  sc=df[df.prob.notna()];axs[2].scatter(sc.base_prob,sc.prob,s=18,c='#126e68',alpha=.7);axs[2].plot([0,1],[0,1],ls='--',c='#a5afaf',lw=.7);axs[2].set(xlim=(0,1),ylim=(0,1),xlabel='Pair + neighborhood',ylabel='Complete SCR-DTI',title='KGE refinement')
  for ax,letter in zip(axs,'abc'):ax.text(-.15,1.1,letter,transform=ax.transAxes,weight='bold',fontsize=11);ax.tick_params(labelsize=7)
  fig.suptitle(title+' · OptimusKG',fontsize=11,y=.99);fig.savefig(FIG/('si_ra_retrospective.pdf' if panel=='ra' else 'si_breast_cancer_retrospective.pdf'));plt.close(fig)

def main():
 figure2();figure5();disease_panels();print('FIGURES 2, 5 AND DISEASE PANELS COMPLETE')
if __name__=='__main__':main()

