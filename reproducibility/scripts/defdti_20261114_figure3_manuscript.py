#!/usr/bin/env python3
from pathlib import Path
import json, shutil, re, difflib, hashlib, sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/reports/scrdti_figure3_current_20261114"
BASE=ROOT/"outputs/reports/scrdti_revision_20261113"
W=OUT/"manuscript"; S=OUT/"supplement"
REFRESH='--refresh' in sys.argv
def unwrap(s):
    # Historical Change wrappers are formatting only.
    while "\\Change{" in s:
        start=s.index("\\Change{"); i=start+8; depth=1; j=i
        while depth:
            if s[j]=="{" and s[j-1]!="\\": depth+=1
            elif s[j]=="}" and s[j-1]!="\\": depth-=1
            j+=1
        s=s[:start]+s[i:j-1]+s[j:]
    return s
def ch(s): return "\\Change{"+s+"}"
def copytree(src,dst):
    if not dst.exists() or REFRESH:
        shutil.copytree(src,dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns("*.log","*.aux","*.out","*.pag","compile*","marked_source"))
copytree(BASE/"wiley_original_format",W)
copytree(BASE/"sept13_aligned_manuscript",S)
oldfig=ROOT/"outputs/reports/manuscript_figure_table_bundle_v1/figures/figure4_strict_hetionet.pdf"
shutil.copy2(oldfig,S/"figs/figS4_legacy_strict_hetionet.pdf")
shutil.copy2(BASE/"wiley_original_format/figs/fig3_edge_removal_calibration.pdf",S/"figs/figS5_previous_revision_figure3.pdf")
shutil.copy2(OUT/"figures/Figure3_current_SCR_DTI.pdf",W/"figs/fig3_edge_removal_calibration.pdf")
shutil.copy2(OUT/"figures/Figure3_current_SCR_DTI.pdf",S/"figs/fig3_edge_removal_calibration.pdf")
diffs=[]; changed=[]
def edit(p,new):
    old=p.read_text()
    if old==new: return
    diffs.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile=str(p.relative_to(OUT))+".before",tofile=str(p.relative_to(OUT))))
    p.write_text(new); changed.append(str(p.relative_to(OUT)))
if (OUT/'manuscript_change_audit.json').exists() and not REFRESH:
    raise SystemExit('Manuscript changes already applied. Recompile the existing revision or use a fresh output directory; frozen sources are not overwritten.')
oldpara=None
for directory,name in [(W,"results_inline.tex"),(W,"b2_results.tex"),(S,"b2_results.tex")]:
    p=directory/name; txt=p.read_text(); lines=txt.splitlines(True); hits=0
    for i,l in enumerate(lines):
        plain=unwrap(l)
        if "We compared the reference graph-context configuration" in plain:
            if oldpara is None: oldpara=plain.strip()
            current=r"The complete SCR-DTI system, whose graph-derived inputs exclude direct compound--protein relations, was evaluated on the same five Hetionet test folds (274,682 pairs; 25,069 positives). It reached a pooled AUPRC of 0.842 and AUROC of 0.978 (the pair-level predictor alone 0.817 and 0.975; Figure~\ref{fig:edge}a), with enrichment of 10.7, 9.9 and 8.0 at the top 1\%, 5\% and 10\% of the ranking (Figure~\ref{fig:edge}b; adjusted $P=0.003$, based on 1,000 one-sided label permutations and Holm correction across three depths). These results demonstrate strong interaction prioritization using graph-derived inputs without direct compound--protein relations. The matched before-and-after direct-edge-removal comparison of the reference graph-context configuration is retained in Supporting Figures~S4 and S5."
            lines[i]=ch(current)+"\n"; hits+=1
    assert hits==1,(name,hits)
    newtext="".join(lines).replace('0.0050 pooled','0.0051 pooled').replace('pooled 0.0050 to 0.0033','pooled 0.0051 to 0.0042').replace(r'relative change $\leq 0.2\%$',r'relative change $\leq 0.21\%$')
    edit(p,newtext)
caption=r"Ranking and probability calibration of SCR-DTI with DTI-free graph inputs on Hetionet (five test folds; 274,682 pairs, 25,069 positives). (a) Five-fold precision--recall profiles and pooled raw-score ranking; the dashed line denotes prevalence. (b) Continuous early enrichment across screening depths; diamonds mark the pooled values at 1\%, 5\% and 10\%, and the dashed line denotes chance. (c) Pooled reliability before and after validation-fitted temperature scaling, with faint fold-level traces and probability-bin counts below (logarithmic scale). ECE uses 15 equal-width bins; reliability points with fewer than 30 pairs are omitted from the plotted lines, while all bins are retained for ECE and histograms. (d) Fold-level percentage reductions in Brier score, ECE and NLL (circles, folds; open triangle, a fold with higher error; diamonds and horizontal bars, the mean and percentile 95\% interval from 10,000 fold-bootstrap resamples). Row labels show raw and calibrated fold means. Temperature was fitted on each fold's validation logits and applied to its pair-disjoint test predictions. Panels (a,b) use raw scores; fold-specific temperature scaling preserves within-fold ranking."
caption=caption.replace('reliability points with fewer','pooled reliability points with fewer')
figtex="\\begin{figure*}[tb]\\centering\n\\includegraphics[width=\\textwidth]{figs/fig3_edge_removal_calibration.pdf}\n\\caption{"+ch(caption)+"}\\label{fig:edge}\n\\end{figure*}\n"
edit(W/"figure_3.tex",figtex)
for p in [W/"b7_figures.tex",S/"b7_figures.tex"]:
    txt=p.read_text(); pat=r"\\begin\{figure\*?\}.*?\\label\{fig:edge\}.*?\\end\{figure\*?\}"
    matches=[m for m in re.finditer(pat,txt,flags=re.S) if "fig3_edge_removal_calibration" in m.group()]
    # Match only the Figure 3 block, preserving preceding figures.
    start=txt.rfind("\\begin{figure",0,txt.index("fig3_edge_removal_calibration"))
    end=txt.index("\\end{figure",txt.index("fig3_edge_removal_calibration")); end=txt.index("}",end)+1
    edit(p,txt[:start]+figtex.strip()+txt[end:])
for p in [W/"methods_columns.tex",W/"b4_methods.tex",S/"b4_methods.tex"]:
    txt=p.read_text()
    old=r"The complete revised system and its pair-level predictor were additionally evaluated on the same test pairs, and their graph-input construction followed Section 4.3."
    new=r"The complete revised system and its pair-level predictor were evaluated on the same test pairs (Figure~\ref{fig:edge}); their graph-input construction followed Section 4.3. The legacy before-and-after comparison is retained in Supporting Figures~S4 and S5."
    assert old in txt
    txt=txt.replace(old,new)
    # The historical reference uses 10 bins; current-system analysis uses 15.
    key=r"\Change{, with 15 equal-width bins for the latter}"
    assert key in txt
    txt=txt.replace(key,ch(r", with 15 equal-width bins for the current system and the original 10-bin definition retained for the legacy reference in Supporting Figure~S4"))
    edit(p,txt)
assert oldpara
# Preserve the detailed historical comparison in SI, with its original numeric results.
legacy=oldpara.split("This controlled comparison")[0].replace(r"Figure~\ref{fig:edge}a","Supporting Figures~S4 and S5")
si=r"""\clearpage
\section*{Historical direct-edge-removal controls}
"""+"\n"+legacy+"\n\n"+r"""
\noindent These reference-model controls are retained separately from the current SCR-DTI analysis in main Figure 3. The current model's DTI-free graph construction excludes compound--protein relations throughout graph-embedding training. The current-system results are a re-analysis of registered frozen predictions on the same five test folds; no new independent test set was introduced. Validation logits used to fit the decision combiner were also used to fit the positive temperature, while test pairs remained excluded from both fits.
\begin{figure}[p]\centering
\includegraphics[width=\textwidth]{figs/figS4_legacy_strict_hetionet.pdf}
\caption{Historical reference-model direct-edge-removal and independent probability-calibration results on Hetionet, retaining the figure supplied for this revision. (a) Five-fold and pooled precision--recall profiles after direct-edge removal. (b) Continuous early enrichment at screening depths from 0.1\% to 10\%. (c) Pooled raw and calibrated reliability with fold-level traces and probability histograms, using the original 10-bin definition. (d) Fold-level changes in Brier score, ECE and NLL, with fold means and bootstrap 95\% intervals. This figure retains the historical model and does not represent the current SCR-DTI architecture.}
\label{fig:legacy_edge}
\end{figure}
\clearpage
\begin{figure}[p]\centering
\includegraphics[width=\textwidth]{figs/figS5_previous_revision_figure3.pdf}
\caption{Previous revision's Figure 3, retained as a supplementary comparison. (a) Pooled precision--recall curves of the reference graph-context model before and after removing held-out direct and inverse relations, together with the current SCR-DTI system. (b) Early enrichment of the reference and revised model components. (c,d) The previous revision's current-system calibration displays are retained as archived; panel (c) used 10 bins, whereas panel (d) reported 15-bin ECE. Main Figure 3 now uses a consistent 15-bin definition for both reliability and calibration effects. The original source graphic is preserved unchanged.}
\label{fig:previous_edge}
\end{figure}
\clearpage
"""
(S/"si_figure3_legacy.tex").write_text(si)
p=S/"SI_clean.tex"; txt=p.read_text()
txt=txt.replace("Differences are in AUPRC", "Supporting Figures S4 and S5 retain the historical direct-edge-removal results and the previous revision's Figure 3. Differences are in AUPRC")
assert r"\input{si_kernel_controls}" in txt
txt=txt.replace(r"\input{si_kernel_controls}",r"\input{si_kernel_controls}"+"\n"+r"\input{si_figure3_legacy}")
edit(p,txt)
(OUT/"minimal_manuscript_changes.diff").write_text("".join(diffs))
report=dict(changed_files=changed,historical_S4_sha256=hashlib.sha256(oldfig.read_bytes()).hexdigest(),
    S4_preserved_unchanged=hashlib.sha256(oldfig.read_bytes()).digest()==hashlib.sha256((S/"figs/figS4_legacy_strict_hetionet.pdf").read_bytes()).digest(),
    S5_preserved_unchanged=(BASE/"wiley_original_format/figs/fig3_edge_removal_calibration.pdf").read_bytes()==(S/"figs/figS5_previous_revision_figure3.pdf").read_bytes(),
    unchanged_sections=["abstract","introduction","conclusion","other experimental sections","Tables 1-7","Figures 1,2,4-7"],
    note="Wiley publisher class and original source revision are preserved; updates isolated in this Figure 3 revision.")
(OUT/"manuscript_change_audit.json").write_text(json.dumps(report,indent=2))
(OUT/"LATEST_FIGURE3_REVISION.json").write_text(json.dumps(dict(manuscript=str(W),supplement=str(S),main_figure=str(OUT/"figures/Figure3_current_SCR_DTI.pdf")),indent=2))
print(json.dumps(report,indent=2))

