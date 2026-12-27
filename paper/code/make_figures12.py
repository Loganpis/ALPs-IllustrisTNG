"""Figures 1 and 3 of the paper (twelfth revision), one figure per page. Same style as make_figures.py.
Usage: python make_figures12.py field_comparison.json spectra_unpolarized.json tests_original_field.json figures12.tex;  then pdflatex figures12.tex; pdftoppm -r 400 -png figures12.pdf fig"""
import sys, json, re, os, numpy as np
A=sys.argv[1:5]; H=os.path.dirname(os.path.abspath(__file__)); s=open(H+'/make_figures.py').read(); a=s.index("F=json.load"); b=s.index("def schematic"); c=s.index("HEAD=r"); d=s.index("O=[HEAD]")
exec(s[a:b].replace("X=json.load(open(sys.argv[5])); FM=json.load(open(sys.argv[6])); ","")); exec(s[c:d]); R=json.load(open(sys.argv[3])); EK=np.array(EK)
f=lambda v:('%.3g'%round(float(v),3 if abs(v)>=.01 else 7)).replace('e-0','e-').replace('e+0','e')
sty={0:('figblue','*'),6:('figorange','square*')}
def fig1():
    k=np.array(R['T']); g=k<=12; i=5; L=axes('3 by 1','horizontal sep=9.5mm',.36,.4)+[r'\nextgroupplot[xmin=0,xmax=12,ymode=log,ymin=1e-5,ymax=1.6,ytick={1,1e-2,1e-4},xtick={0,5,10},xlabel={Threshold $t$},title={$\Pr(x>t)$, unpolarized},legend pos=north east,legend image post style={xscale=0.55}]']
    t,u=np.array(R['surv']['tng'][i]),np.array(R['surv']['gauss'][i]); lo,hi=(np.maximum(np.array(v[i]),1e-5) for v in R['surv_ci']); L+=[band(k[g],lo[g],hi[g],'figblue'),line(k[g],t[g],'figblue'),leg('TNG'),line(k[g],u[g],'figorange,dashed'),leg('Gaussian fields')]
    for n,ttl in enumerate((r'$\mathcal{E}$, unpolarized',r'$\mathcal{E}$, one polarization')):
        L+=[r'\nextgroupplot['+EA+r'ymin=0,ymax=4,ytick={0,1,2,3,4},title={'+ttl+'}'+(',legend to name=lgone,legend columns=2,legend style={/tikz/every even column/.append style={column sep=4mm}}' if n else '')+']',one(.85,11.8),shade(.85,1.4,4)]
        for j,(a_,(col,mk)) in enumerate(sty.items()):
            for th,op in ((('5',OPEN),) if n==0 else (('10',''),('5',OPEN))):
                e=R['o4_u5']['tng'] if n==0 else m['plasma']['C'+th]; L+=[pts(EK*(1/1.025,1.025)[j],*get(e,a_,a_+6),col,mk,op)]+([leg((M1,M2)[j]+f', $x>{th}$')] if n else [])
    return L+close(r'\node at ($(group c2r1.south)!0.5!(group c3r1.south)+(0,-16mm)$) {\pgfplotslegendfromname{lgone}};')
def fig3():
    c=R['curves']; g=np.array(c['g'])*1e13; k=np.unique(np.round(np.linspace(0,len(g)-1,21)).astype(int)); G=S['1e+06']; gg=np.array(G['g'])*1e13; w=(gg>=2.7)&(gg<=23)
    L=axes('2 by 1','horizontal sep=19mm',.505,.4)+[r'\nextgroupplot[xmode=log,xmin=3,xmax=20,ymin=0,ymax=100,xtick={3,5,10,20},xticklabels={3,5,10,20},minor tick style={draw=none},xlabel={$g_{a\gamma}$ [$10^{-13}\,$GeV$^{-1}$]},ylabel={Detected sightlines [\%]},title={$10^6$ counts},legend pos=north west]']
    L+=[line(g[k],np.array(c['tng'])[k],'figblue'),leg('TNG'),line(gg[w],np.array(G['gauss'])[w],'figorange,dashed'),leg('Gaussian fields'),line(g[k],np.array(c['kol_large'])[k],'figgray,dash dot'),leg('Kolmogorov, 14--34 kpc'),line(g[k],np.array(c['kol'])[k],'figred,densely dotted'),leg('Kolmogorov, 2--34 kpc')]
    L+=[r'\nextgroupplot[xmode=log,xmin=1,xmax=30,ymin=-3,ymax=1,ytick={-3,-2,-1,0,1},xtick={1,3,10,30},xticklabels={1,3,10,30},minor tick style={draw=none},xlabel={$g_{a\gamma}$ [$10^{-13}\,$GeV$^{-1}$]},ylabel={Difference [percentage points]},title={TNG $-$ Gaussian fields},legend pos=north west,legend columns=3,legend image post style={xscale=0.5}]',one(1,30,0)]
    for N,col,st,nm in (('1e+07','figred','','$10^7$'),('1e+06','figblue',',dashed','$10^6$'),('100000','figteal',',dash dot','$10^5$ counts')): q=S[N]; h=np.array(q['g'])*1e13; L+=[band(h,*q['diff_ci'],col),line(h,q['diff'],col+st),leg(nm)]
    return L+close()
O=[HEAD]
for L in (fig1(),fig3()): O+=[r'\begin{preview}%',*L,r'\end{preview}']
open(sys.argv[4],'w').write('\n'.join(O)+'\n\\end{document}\n')
