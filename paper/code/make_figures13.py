"""Figures 1 and 3 of the paper (thirteenth revision), one figure per page. Same style as make_figures.py.
Fig. 1: survival function and excess (main case from tests_main_case.json, one polarization from field_comparison.json).  Fig. 3: conversion probability and mock spectrum of example sightlines, and the detected fraction for 2-10 keV.
Usage: python make_figures13.py field_comparison.json tests_band_linked_compact.json tests_main_case.json example_spectra.json figures13.tex;  then pdflatex figures13.tex; pdftoppm -r 400 -png figures13.pdf fig"""
import sys, json, re, os, numpy as np
A=sys.argv[1:6]; H=os.path.dirname(os.path.abspath(__file__)); s=open(H+'/make_figures.py').read(); a=s.index("F=json.load"); b=s.index("def schematic"); c=s.index("HEAD=r"); d=s.index("O=[HEAD]")
exec(s[a:b].replace("X=json.load(open(sys.argv[5])); FM=json.load(open(sys.argv[6])); ","")); exec(s[c:d]); R=json.load(open(A[2])); X=json.load(open(A[3])); EK=np.array(EK)
f=lambda v:('%.3g'%round(float(v),3 if abs(v)>=.01 else 7)).replace('e-0','e-').replace('e+0','e')
sty={0:('figblue','*'),6:('figorange','square*')}
def fig1():
    k=np.array(R['T']); g=k<=12; i=5; L=axes('3 by 1','horizontal sep=9.5mm',.36,.4)+[r'\nextgroupplot[xmin=0,xmax=12,ymode=log,ymin=1e-5,ymax=1.6,ytick={1,1e-2,1e-4},xtick={0,5,10},xlabel={Threshold $t$},title={$\Pr(x>t)$, unpolarized},legend pos=north east,legend image post style={xscale=0.55}]']
    t,u=np.array(R['surv']['tng'])[i],np.array(R['surv']['gauss'])[i]; lo,hi=(np.maximum(np.array(v[i]),1e-5) for v in R['surv_ci']); L+=[band(k[g],lo[g],hi[g],'figblue'),line(k[g],t[g],'figblue'),leg('TNG'),line(k[g],u[g],'figorange,dashed'),leg('Gaussian fields')]
    for n,ttl in enumerate((r'$\mathcal{E}$, unpolarized',r'$\mathcal{E}$, one polarization')):
        L+=[r'\nextgroupplot['+EA+r'ymin=0,ymax=4,ytick={0,1,2,3,4},title={'+ttl+'}'+(',legend to name=lgone,legend columns=2,legend style={/tikz/every even column/.append style={column sep=4mm}}' if n else '')+']',one(.85,11.8),shade(.85,1.4,4)]
        for j,(a_,(col,mk)) in enumerate(sty.items()):
            for th,op in ((('5',OPEN),) if n==0 else (('10',''),('5',OPEN))):
                e=R['main']['u5'] if n==0 else m['plasma']['C'+th]; L+=[pts(EK*(1/1.025,1.025)[j],*get(e,a_,a_+6),col,mk,op)]+([leg((M1,M2)[j]+f', $x>{th}$')] if n else [])
    return L+close(r'\node at ($(group c2r1.south)!0.5!(group c3r1.south)+(0,-16mm)$) {\pgfplotslegendfromname{lgone}};')
def fig3():
    E=np.array(X['E']); t,h=X['typical'],X['strong']; E2=E[10:]; EL='xmin=1,xmax=10,xtick={1,2,4,6,8,10},xlabel={Energy [keV]},'
    L=axes('3 by 1','horizontal sep=12.5mm',.352,.42)+[r'\nextgroupplot['+EL+r'ymin=0,ymax=9,ytick={0,2,4,6,8},title={$P_{\gamma\to a}$ [\%]},legend pos=north east,legend image post style={xscale=0.6}]',rf'\fill[figgray,fill opacity=0.13] (axis cs:1,0) rectangle (axis cs:2,9);',line(E,100*np.array(t['P']),'figblue'),leg('Typical'),line(E,100*np.array(h['P']),'figteal,densely dashed'),leg('Strong')]
    y,er=np.array(h['ratio']),np.array(h['err']); d4=lambda v:'%g'%round(float(v),3); L+=[r'\nextgroupplot['+EL.replace('xmin=1','xmin=1.7').replace('{1,2,','{2,')+r'ymin=0.93,ymax=1.08,ytick={0.94,0.98,1.02,1.06},yticklabel style={/pgf/number format/.cd,fixed,fixed zerofill,precision=2},title={Counts / best power law},legend pos=north west,legend columns=1,legend image post style={xscale=0.6}]',one(1.7,10),
        r'\addplot[only marks,mark=*,mark size=0.7pt,black!65,error bars/.cd,y dir=both,y explicit,error bar style={line width=0.35pt,black!45},error mark=none] coordinates {'+''.join(f'({f(p)},{d4(q)}) +- (0,{d4(r)})' for p,q,r in zip(E2,y,er))+'};',leg('Mock data'),r'\addplot[figteal,line width=1.1pt] coordinates {'+''.join(f'({f(p)},{d4(q)})' for p,q in zip(E2,h['expected']))+'};',leg('ALP signal')]
    c=R['curves']; g=np.array(c['g'])*1e13; k=np.unique(np.round(np.linspace(0,len(g)-1,25)).astype(int)); G=json.load(open(A[1]))['2-10_nu88_1e+06']; gg=np.array(G['g'])*1e13; w=(gg>=4.7)&(gg<=21); L+=[r'\nextgroupplot[xmode=log,xmin=5,xmax=20,ymin=0,ymax=100,xtick={5,7,10,14,20},xticklabels={5,7,10,14,20},minor tick style={draw=none},xlabel={$g_{a\gamma}$ [$10^{-13}\,$GeV$^{-1}$]},title={Detected sightlines [\%]},legend to name=lgsp,legend columns=4,legend style={/tikz/every even column/.append style={column sep=3mm}}]',r'\addplot[ref] coordinates {(5,50)(20,50)};']
    for q,st,nm in (('tng','figblue','TNG'),('G','figorange,dashed','Gaussian fields'),('kol_large','figgray,dash dot','Kolmogorov, 14--34 kpc'),('kol','figred,densely dotted','Kolmogorov, 2--34 kpc')): L+=[line(gg[w],np.array(G['gauss'])[w],st) if q=='G' else line(g[k],np.array(c[q])[k],st),leg(nm)]
    return L+close(r'\node at ($(group c1r1.south)!0.5!(group c3r1.south)+(0,-14.5mm)$) {\pgfplotslegendfromname{lgsp}};')
O=[HEAD]
for L in (fig1(),fig3()): O+=[r'\begin{preview}%',*L,r'\end{preview}']
open(A[4],'w').write('\n'.join(O)+'\n\\end{document}\n')
