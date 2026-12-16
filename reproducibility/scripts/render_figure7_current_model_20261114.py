#!/usr/bin/env python3
"""Native-coordinate PyMOL plate and complete fixed-case quantitative panels."""
from pathlib import Path
import json, sys, hashlib
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/reports/residue_attribution/figure7_current_model_20261114'
sys.path.insert(0,str(OUT/'pymol_runtime'))
import pymol2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'svg.fonttype':'none',
                     'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def render():
    cases=pd.read_csv(ROOT/'configs/analysis/residue_attribution_expanded_screened_cases.csv')
    top=pd.read_csv(OUT/'top10_residues.csv')
    met=pd.read_csv(OUT/'case_metrics.csv')
    met=met[(met.method=='integrated_gradients')&(met.cutoff_angstrom==5.0)].set_index('case_id').loc[cases.case_id]
    out=OUT/'pymol_panels';out.mkdir(exist_ok=True)
    audit=[]; paths=[]; label_rows=[]
    rotations=[(20,-15,5),(18,-28,10),(18,20,-5),(20,15,0),(15,-20,5),(24,-18,-10),(28,16,12),(34,22,-16)]
    with pymol2.PyMOL() as pm:
        cmd=pm.cmd
        for i,(_,case) in enumerate(cases.iterrows()):
            cmd.reinitialize();cmd.set('retain_order',1);cmd.set('orthoscopic',1)
            cmd.set('ray_shadows',0);cmd.set('antialias',2);cmd.set('ambient',.5)
            cmd.set('specular',.15);cmd.set('depth_cue',0);cmd.bg_color('white')
            cmd.load(str(ROOT/str(case.structure_path)),'complex')
            lig=f'complex and chain {case.ligand_chain} and resn {case.ligand_resname} and resi {int(case.ligand_resseq)}'
            cmd.select('ligand',lig);cmd.remove('solvent');cmd.hide('everything','all')
            assert cmd.count_atoms('ligand')>0
            cmd.select('context',f'complex and polymer.protein and chain {case.protein_chain} and byres (ligand around 12)')
            cmd.show('cartoon','context');cmd.color('gray75','context');cmd.set('cartoon_transparency',.2,'context')
            cmd.select('pocket',f'complex and polymer.protein and chain {case.protein_chain} and byres (ligand around 5)')
            cmd.create('pocket_surface','pocket');cmd.show('surface','pocket_surface')
            cmd.color('gray90','pocket_surface');cmd.set('transparency',.62,'pocket_surface')
            cmd.set_color('ligand_cyan',[0.0,.68,.74]);cmd.show('sticks','ligand');cmd.color('ligand_cyan','ligand');cmd.set('stick_radius',.18,'ligand')
            hits=top[(top.case_id==case.case_id)&(top.min_ligand_distance<=5)].sort_values('attribution_rank')
            for j,(_,r) in enumerate(hits.iterrows()):
                sel=f'complex and chain {r.chain_id} and resi {int(r.resseq)}'
                assert cmd.count_atoms(sel)>0
                cmd.set_color('signal_red',[.83,.24,.13]);cmd.show('sticks',sel);cmd.color('signal_red',sel)
                cmd.color('signal_red',f'pocket_surface and chain {r.chain_id} and resi {int(r.resseq)}')
                cmd.set('stick_radius',.13,sel)
                # Recalculate nearest-heavy-atom distance independently from
                # native PDB coordinates; no image-based distance measurement.
                ra=cmd.get_coords(sel+' and not hydro');la=cmd.get_coords('ligand and not hydro')
                dist=float(np.linalg.norm(ra[:,None,:]-la[None,:,:],axis=-1).min())
                assert abs(dist-float(r.min_ligand_distance))<.015
                audit.append(dict(case_id=case.case_id,resseq=int(r.resseq),rank=int(r.attribution_rank),distance=dist))
            cmd.orient('pocket or ligand');cmd.zoom('pocket or ligand',2.3)
            for axis,angle in zip('xyz',rotations[i]):cmd.turn(axis,angle)
            path=out/f'{i+1:02d}_{case.pdb_id}.png'
            if not path.exists():
                cmd.png(str(path),width=1000,height=820,dpi=300,ray=1)
            cmd.save(str(out/f'{case.pdb_id}.pse'))
            paths.append(path)
            print('RENDERED',case.pdb_id,'top10 contacts',len(hits),flush=True)
            label_rows.append(hits.head(2))
    pd.DataFrame(audit).to_csv(OUT/'figure7_native_distance_audit.csv',index=False)
    fig=plt.figure(figsize=(7.25,6.6),facecolor='white')
    gs=fig.add_gridspec(3,4,height_ratios=[1,1,.65],left=.085,right=.985,top=.91,bottom=.09,hspace=.50,wspace=.16)
    fig.text(.035,.975,'Residue attribution in co-crystal binding pockets',fontsize=10,weight='bold',va='top')
    fig.legend(handles=[Patch(facecolor='#00ADB8',label='Co-crystal ligand'),Patch(facecolor='#D43D21',label='Top-10 contact hits'),Patch(facecolor='#d5d9dd',label='Protein pocket')],
        ncol=3,loc='upper left',bbox_to_anchor=(.025,.955),fontsize=5.8,frameon=False,handlelength=1)
    for i,(_,c) in enumerate(cases.iterrows()):
        ax=fig.add_subplot(gs[i//4,i%4]);ax.imshow(Image.open(paths[i]));ax.axis('off')
        ax.text(0,1.10,f'{chr(97+i)}',weight='bold',fontsize=10,transform=ax.transAxes)
        ax.text(.13,1.10,f'{c.target_name} · {c.pdb_id}',weight='bold',fontsize=7,transform=ax.transAxes)
        ax.text(0,1.00,str(c.drug_name),fontsize=6.3,color='#56616c',transform=ax.transAxes)
        m=met.loc[c.case_id]
        ax.text(.5,-.02,f'{int(m.top10_hits)}/10 contacts\n{float(m.enrichment_at_10):.2f}× enrichment',
            ha='center',va='top',fontsize=6.0,color='#334155',transform=ax.transAxes,linespacing=1.25)
        hits=label_rows[i]
        labs=[f'{r.resname}{int(r.resseq)}  {float(r.min_ligand_distance):.2f} Å  (rank {int(r.attribution_rank)})' for r in hits.itertuples()]
        if not labs:labs=['No contact among the top 10 residues']
        ax.text(.5,-.22,'\n'.join(labs),ha='center',va='top',fontsize=5.6,color='#8f3322' if len(hits) else '#777777',transform=ax.transAxes,linespacing=1.45)
    ax=fig.add_subplot(gs[2,:2]);x=np.arange(8)
    ax.bar(x,met.enrichment_at_10,color=['#788FA5']*8,width=.65)
    ax.axhline(1,color='#9a9a9a',lw=.7,ls='--');ax.set_xticks(x,met.pdb_id,rotation=40,ha='right',fontsize=6)
    ax.set_ylabel('Contact enrichment@10',fontsize=7);ax.set_title('i  All eight fixed structures',loc='left',weight='bold',fontsize=7)
    ax.tick_params(axis='y',labelsize=6)
    ax2=fig.add_subplot(gs[2,2:]);ax2.bar(x,met.contact_auroc,color='#3a919b',width=.65)
    ax2.axhline(.5,color='#9a9a9a',lw=.7,ls='--');ax2.set_ylim(0,1);ax2.set_xticks(x,met.pdb_id,rotation=40,ha='right',fontsize=6)
    ax2.set_ylabel('Contact AUROC',fontsize=7);ax2.set_title('j  Contact ranking of mapped residues',loc='left',weight='bold',fontsize=7);ax2.tick_params(axis='y',labelsize=6)
    fig.text(.035,.015,'Mapped, encoder-covered residues · 5 Å contacts · 3 seeds · 8 structures / 4 drug–target pairs',fontsize=6,color='#56616c')
    for ext in ['png','pdf','svg','tiff']:
        kwargs={'dpi':600}
        if ext=='tiff':kwargs['pil_kwargs']={'compression':'tiff_lzw'}
        fig.savefig(OUT/f'Figure7_current_model.{ext}',facecolor='white',**kwargs)
    fig.savefig(OUT/'Figure7_current_model_preview.jpg',dpi=180,facecolor='white',pil_kwargs={'quality':82,'optimize':True})
    plt.close(fig)
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('Figure7_current_model.*')}
    (OUT/'figure_verification.json').write_text(json.dumps(dict(status='PASS',panel_count=10,structure_panels=8,
        all_fixed_cases_included=True,contact_cutoff=5,displayed_contact_count=len(audit),distance_audit_passed=True,
        structure_geometry='unaltered PDB coordinates',selection='Top10 among scored resolved residues; all Top10 contacts highlighted, up to two named by rank',
        files=files),indent=2)+'\n')

if __name__=='__main__':render()
