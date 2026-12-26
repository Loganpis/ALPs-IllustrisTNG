"""Write the source of the paper's figures (one figure per page). Usage: python make_figures.py field_comparison.json spectra_unpolarized.json alpro_points.txt figures.tex tests.json field_maps.json
Then: pdflatex figures.tex; pdftoppm -r 400 -png figures.pdf fig"""
import sys, json, re, numpy as np
F=json.load(open(sys.argv[1])); S=json.load(open(sys.argv[2])); X=json.load(open(sys.argv[5])); FM=json.load(open(sys.argv[6])); EK=[1,2,3,5,7,10]; f=lambda v:('%.3g'%v).replace('e-0','e-').replace('e+0','e')
P=lambda x,y:''.join(f'({f(a)},{f(b)})' for a,b in zip(x,y)); EB=lambda x,y,lo,hi:''.join(f'({f(a)},{f(b)}) += (0,{f(d-b)}) -= (0,{f(b-c)})' for a,b,c,d in zip(x,y,lo,hi))
def band(x,lo,hi,c,op=.2): return rf'\addplot[draw=none,fill={c},fill opacity={op},forget plot] coordinates {{'+P(list(x)+list(x)[::-1],list(lo)+list(hi)[::-1])+r'} \closedcycle;'
def pts(x,y,ci,c,mk,opt=''): return rf'\addplot[{c},mark={mk},{opt}EB] coordinates {{'.replace('EB','eb')+EB(x,y,ci[0],ci[1])+'};'
def line(x,y,st): return rf'\addplot[{st}] coordinates {{'+P(x,y)+'};'
def one(a,b,v=1): return rf'\addplot[ref] coordinates {{({a},{v})({b},{v})}};'
leg=lambda s: rf'\addlegendentry{{{s}}}'; OPEN='dashed,mark options={solid,fill=white},'
EA='xmode=log,xmin=0.85,xmax=11.8,xtick={1,2,3,5,7,10},xticklabels={1,2,3,5,7,10},minor tick style={draw=none},xlabel={Energy [keV]},'
shade=lambda a,b,y: rf'\fill[figgray,fill opacity=0.13] (axis cs:{a},0) rectangle (axis cs:{b},{y});'
M1,M2=r'$m_a=10^{-12}\,\mathrm{eV}$',r'$m_a=2\times10^{-12}\,\mathrm{eV}$'; LAM=np.r_[[80.4*e for e in EK],[80.4*e/4 for e in EK]]; m=F['main']; T=np.array(F['T'])
get=lambda q,a,b:(q['X'][a:b],[q['ci'][0][a:b],q['ci'][1][a:b]])
def axes(n,sep,w,h,extra=''): return [r'\begin{tikzpicture}',rf'\begin{{groupplot}}[group style={{group size={n},{sep}}},width={w}\textwidth,height={h}\textwidth{extra}]']
def close(*x): return [r'\end{groupplot}',*x,r'\end{tikzpicture}']
def schematic():
    return [r'\begin{tikzpicture}[x=1mm,y=1mm,font=\footnotesize,box/.style={draw=#1,fill=#1!7,line width=0.7pt,rounded corners=1.2pt,align=center,inner sep=1.5mm},ar/.style={-{Stealth[length=2mm]},line width=0.7pt,black!70}]',
    r'\foreach \k in {1,...,5}\draw[black!75,line width=0.6pt] (12,0) circle ({11.5*sqrt(\k/5)});',
    r'\foreach \x/\y in {'+','.join(f'{12+10.9*np.sqrt(a)*np.cos(b):.1f}/{10.9*np.sqrt(a)*np.sin(b):.1f}' for a,b in zip(np.random.default_rng(4).random(26),2*np.pi*np.random.default_rng(8).random(26)))+r'}\fill[figblue] (\x,\y) circle (0.42);',
    r'\node[align=center,anchor=north,font=\scriptsize] at (12,-13) {4,000 sightlines,\\5 rings of equal area};',
    r'\node[box=figblue,minimum width=34mm,minimum height=14mm] (a) at (46,13) {TNG field\\$B(z)$ on each sightline};',
    r'\node[box=figorange,minimum width=34mm,minimum height=14mm] (b) at (46,-13) {Gaussian fields\\on the same sightlines};',
    r'\node[box=figgray,minimum width=35mm,minimum height=40mm] (c) at (98,0) {Same calculation\\[1.5mm]simulated gas $n_e(z)$\\[1mm]$\downarrow$\\[1mm]amplitude $\mathcal{B}_p$\\[1mm]$\downarrow$\\[1mm]$x=|\mathcal{B}_p|^2/\langle|\mathcal{B}_p|^2\rangle$};',
    r'\node[box=black,minimum width=25mm,minimum height=40mm] (d) at (138.5,0) {Survival ratio\\[1mm]$\displaystyle\mathcal{R}=\frac{\mathcal{S}_{\rm TNG}}{\mathcal{S}_{\rm Gauss}}$\\[2.5mm]Excess\\[1mm]$\displaystyle\mathcal{C}=\frac{\mathcal{R}}{\mathcal{R}_0}$};',
    r'\draw[ar] (24,5)--(a.west); \draw[ar] (a)--(b) node[midway,right=0.5mm,font=\scriptsize,align=left] {mean and covariance\\in each ring, correlation\\between sightlines};',
    r'\draw[ar] (a)--(a-|c.west); \draw[ar] (b)--(b-|c.west); \draw[ar] (a-|c.east)--(a-|d.west) node[midway,above,font=\scriptsize] {$\mathcal{S}(t)$}; \draw[ar] (b-|c.east)--(b-|d.west) node[midway,above,font=\scriptsize] {$\mathcal{S}(t)$};',r'\end{tikzpicture}']
def excess():
    p=m['plasma']; k=T<=16; i=5; L=axes('3 by 1','horizontal sep=9mm',.365,.4)+[r'\nextgroupplot[xmin=0,xmax=16,ymode=log,ymin=5e-6,ymax=1.6,ytick={1,1e-2,1e-4},xtick={0,5,10,15},xlabel={Threshold $t$},title={$\Pr(x>t)$, 10 keV, lighter ALP},legend pos=north east,legend image post style={xscale=0.55}]',band(T[k],np.maximum(np.array(p['surv_ci'][0])[i][k],5e-6),np.array(p['surv_ci'][1])[i][k],'figblue')]
    for y,st,nm in ((p['surv'][i],'figblue','TNG'),(p['surv_gauss'][i],'figorange,dashed','Gaussian fields'),(np.exp(-T),'black!60,densely dotted,line width=0.6pt','Exponential')): y=np.array(y); g=k&(y>5e-6); L+=[line(T[g],y[g],st),leg(nm)]
    L+=[r'\nextgroupplot['+EA+r'ymin=0,ymax=4,title={$\mathcal{C}$, plasma phase},legend to name=lgexc,legend columns=2,legend style={/tikz/every even column/.append style={column sep=4mm}}]',one(.85,11.8),shade(.85,1.4,4)]
    for j,(a,c,mk,nm) in enumerate(((0,'figblue','*',M1),(6,'figorange','square*',M2))):
        for t,op in (('10',''),('5',OPEN)): L+=[pts(np.array(EK)*(1/1.025,1.025)[j],*get(p['C'+t],a,a+6),c,mk,op),leg(nm+f', $x>{t}$')]
    L+=[r'\nextgroupplot[ymin=0,ymax=10,xmode=log,xmin=17,xmax=950,xtick={20,50,100,200,400,800},xticklabels={20,50,100,200,400,800},minor tick style={draw=none},xlabel={Phase wavelength $\lambda_a$ [kpc]},title={$\mathcal{C}$, constant phase}]',one(17,950),shade(17,70,10)]
    q=m['constant']; o=np.argsort(LAM)
    for a,c,mk in ((0,'figblue','*'),(6,'figorange','square*')):
        for t,op in (('10','only marks,'),('5','only marks,mark options={solid,fill=white},')): L.append(pts(LAM[a:a+6],*get(q['C'+t],a,a+6),c,mk,op))
    for t,st in (('10',''),('5',',dashed')): L.append(line(LAM[o],np.array(q['C'+t]['X'])[o],'black!45,line width=0.5pt,forget plot'+st))
    return L+close(r'\node at ($(group c2r1.south)!0.5!(group c3r1.south)+(0,-16mm)$) {\pgfplotslegendfromname{lgexc}};')
def fieldmap():
    g=FM['grid_kpc']; al=FM['alphabet']; e,t=FM['extreme'],FM['typical']; z=[-199+2*k for k in range(200)]
    L=[r'\begin{tikzpicture}',r'\begin{groupplot}[group style={group size=2 by 1,horizontal sep=17mm},width=47.3mm,height=47.3mm,scale only axis,xmin=-205,xmax=205,ymin=-205,ymax=205,xtick={-200,-100,0,100,200},ytick={-200,-100,0,100,200},xlabel={Offset [kpc]},colormap/viridis,point meta min=0,point meta max=3]']
    for n,(k,nm) in enumerate((('tng','TNG'),('gauss','Gaussian field'))):
        L+=[r'\nextgroupplot[title={'+nm+'}'+(',ylabel={Offset [kpc]}' if n==0 else r',colorbar,colorbar style={width=2.5mm,height=47.3mm,ytick={0,1,2,3},ylabel={$\sigma_s^2$ / ring mean},ylabel style={font=\small}}')+']',r'\begin{scope}\clip (axis cs:0,0) circle [radius=200];',
        r'\addplot[surf,shader=interp,mesh/cols='+str(len(g))+r',mesh/ordering=x varies,point meta=explicit,forget plot] coordinates {'+''.join(f'({g[i]:.0f},{g[j]:.0f}) [{max(al.find(c),0)*FM["step"]:.2f}]' for j,row in enumerate(FM[k]) for i,c in enumerate(row))+'};',r'\end{scope}',r'\draw[black,line width=0.5pt] (axis cs:0,0) circle [radius=200];']
        if n==0: L+=[rf'\draw[white,line width=0.9pt] (axis cs:{q["x"]:.0f},{q["y"]:.0f}) circle [radius=9]; \node[white,font=\scriptsize\bfseries,anchor={a}] at (axis cs:{q["x"]+d:.0f},{q["y"]:.0f}) {{{l}}};' for q,l,a,d in ((e,'A','east',-9),(t,'B','west',9))]
    L+=[r'\end{groupplot}',r'\begin{axis}[at={($(group c1r1.south west)+(0,-17mm)$)},anchor=north west,width=\textwidth-6mm,height=0.3\textwidth,xmin=-200,xmax=200,ymin=-8,ymax=13,xlabel={Position along the path [kpc]},ylabel={$B_y^{\rm flat}$ [$\mu$G]},legend pos=north west,legend columns=2,legend style={/tikz/every even column/.append style={column sep=3mm}}]',r'\addplot[ref] coordinates {(-200,0)(200,0)};']
    for q,c,l in ((e,'figblue',f'A, $x={e["conv"]:.1f}$'),(t,'figorange,dashed',f'B, $x={t["conv"]:.1f}$')): L+=[line(z,[b/10 for b in q['B10']],c),leg(l)]
    return L+[r'\end{axis}',r'\end{tikzpicture}']
def origin():
    L=axes('2 by 2','horizontal sep=17mm,vertical sep=25mm',.505,.36); p=X['plasma_10']; col=('figblue','figgray','figorange')
    for n,(a,nm) in enumerate(((0,M1),(6,M2))):
        L+=[r'\nextgroupplot['+EA+'ymin=0,ymax=5,title={'+nm+', plasma phase}'+(r',ylabel={Excess $\mathcal{C}(10)$}' if n==0 else ',legend to name=lgor,legend columns=3,legend style={/tikz/every even column/.append style={column sep=3mm}}')+']',one(.85,11.8),shade(.85,1.4,5)]
        for q,c,mk,lb,dx,op in ((p['C1'],'figblue','*','TNG',1,''),(p['scr1'],'figgray','triangle*','TNG, scrambled phases',.97,'densely dotted,'),(X['inj']['1_10']['recovered'],'figorange','square*','Patchy Gaussian fields',1.03,OPEN)): L+=[pts(np.array(EK)*dx,*get(q,a,a+6),c,mk,op)]+([leg(lb)] if n else [])
    L+=[r'\nextgroupplot['+EA+r'ymin=0.4,ymax=1.4,ytick={0.4,0.6,0.8,1,1.2,1.4},ylabel={Excess $\mathcal{C}$},title={At fixed field strength, plasma phase},legend pos=south east,legend columns=2,legend image post style={xscale=0.6},legend style={/tikz/every even column/.append style={column sep=1.5mm}}]',one(.85,11.8),shade(.85,1.4,1.4)]
    for a,c,mk,nm in ((0,'figblue','*','Lighter'),(6,'figorange','square*','Heavier')):
        for t,op in (('5',''),('3',OPEN)): L+=[pts(np.array(EK)*(1/1.025 if a==0 else 1.025),*get(m['plasma']['fix'+t],a,a+6),c,mk,op),leg(nm+f', $x>{t}$')]
    r=np.array(X['r']); k=r<=200; L+=[r'\nextgroupplot[xmin=0,xmax=200,ymin=-0.05,ymax=0.25,xtick={0,50,100,150,200},ytick={0,0.1,0.2},yticklabel style={/pgf/number format/fixed},scaled y ticks=false,xlabel={Separation $d$ [kpc]},ylabel={$\xi(d)$},title={Correlation of field strength},legend pos=north east]',one(0,200,0)]
    for q,c,st,nm in ((X['xi1'],'figblue','','TNG300-1'),(X['xi2'],'figred',',dashed','TNG300-2')): y,l,h=(np.array(v)[k] for v in (q['median'],*q['ci'])); L+=[band(r[k],l,h,c),line(r[k],y,c+st),leg(nm)]
    return L+close(r'\node at ($(group c1r1.south)!0.5!(group c2r1.south)+(0,-14.5mm)$) {\pgfplotslegendfromname{lgor}};')
def trends():
    D=F['trend']; L=axes('4 by 1','horizontal sep=3.5mm,yticklabels at=edge left',.3,.36,',ymin=0,ymax=4.5')
    for i,(k,xl,a,b,o) in enumerate((('mass',r'$\log_{10}(M_{200{\rm c}}/M_\odot)$',14.2,14.75,'xtick={14.3,14.5,14.7}'),('offset',r'Gas offset$/R_{200{\rm c}}$',.02,1.6,'xmode=log,xtick={0.03,0.1,0.3,1},xticklabels={0.03,0.1,0.3,1}'),('core',r'Core $n_e$ [cm$^{-3}$]',.0015,.018,'xmode=log,xtick={0.002,0.005,0.01},xticklabels={0.002,0.005,0.01}'))):
        L+=[rf'\nextgroupplot[xmin={a},xmax={b},{o},minor tick style={{draw=none}},xlabel={{{xl}}}'+(r',ylabel={Excess $\mathcal{C}$}' if i==0 else '')+(',legend to name=lgtr,legend columns=4,legend style={/tikz/every even column/.append style={column sep=2mm}}' if i==0 else '')+']',one(a,b)]
        for c,col,mk,nm in (('main','figblue','*','200 kpc'),('scaled','figorange','square*',r'$0.15R_{200{\rm c}}$')):
            for t,op in (('10',''),('5',OPEN)): y=np.array(D[c+'_'+k][t]); L+=[pts(D[c+'_'+k]['med'],y[:,0],[y[:,1],y[:,2]],col,mk,op+('' if t=='10' else 'forget plot,'))]+([leg(nm)] if i==0 and t=='10' else [])
    L+=[r'\nextgroupplot['+EA.replace('{1,2,3,5,7,10}','{1,2,3,5,10}')+'legend to name=lgtb,legend columns=4,legend style={/tikz/every even column/.append style={column sep=2mm}}]',one(.85,11.8),shade(.85,1.4,4.5)]
    for k,c,mk,nm in (('1','figteal','diamond*','TNG300-1'),('2','figred','triangle*','TNG300-2')):
        for t,op in (('10',''),('5',OPEN)): L+=[pts(EK,*get(X['plasma_'+t]['C'+k],0,6),c,mk,op+('' if t=='10' else 'forget plot,'))]+([leg(nm)] if t=='10' else [])
    return L+close(r'\node at ($(group c2r1.south)+(0,-14mm)$) {\pgfplotslegendfromname{lgtr}};',r'\node at ($(group c4r1.south)+(-2mm,-14mm)$) {\pgfplotslegendfromname{lgtb}};')
def spectra():
    L=axes('2 by 1','horizontal sep=19mm',.505,.4)+[r'\nextgroupplot[xmode=log,xmin=1e-13,xmax=3e-12,ymin=0,ymax=100,xlabel={$g_{a\gamma}$ [GeV$^{-1}$]},ylabel={Detected sightlines [\%]},legend pos=north west]']; C=(('1e+07','figred',r'$10^{7}$ counts'),('1e+06','figblue',r'$10^{6}$ counts'),('100000','figorange',r'$10^{5}$ counts'))
    for N,c,nm in C: g=S[N]['g']; L+=[line(g,S[N]['tng'],c),leg(nm),line(g,S[N]['gauss'],c+',dashed,forget plot')]
    L+=[r'\addlegendimage{black}',leg('TNG'),r'\addlegendimage{black,dashed}',leg('Gaussian fields')]
    L+=[r'\nextgroupplot[xmode=log,xmin=1e-13,xmax=3e-12,ymin=-3,ymax=1,ytick={-3,-2,-1,0,1},xlabel={$g_{a\gamma}$ [GeV$^{-1}$]},ylabel={Difference [percentage points]}]',one(1e-13,3e-12,0).replace('(1e-13,0)(3e-12,0)','(1e-13,0)(3e-12,0)')]
    for N,c,nm in C: g=S[N]['g']; L+=[band(g,*S[N]['diff_ci'],c),line(g,S[N]['diff'],c)]
    return L+close()
HEAD=r'''\documentclass[a4paper,11pt]{article}\usepackage[textwidth=151mm]{geometry}\usepackage{amsmath,amssymb,pgfplots}\usepgfplotslibrary{groupplots}\usetikzlibrary{calc,arrows.meta}\pgfplotsset{compat=1.17}
\usepackage[active,tightpage]{preview}\setlength\PreviewBorder{1pt}
\definecolor{figblue}{HTML}{0B5F94}\definecolor{figorange}{HTML}{C45A00}\definecolor{figred}{HTML}{B3263A}\definecolor{figteal}{HTML}{1B7F79}\definecolor{figgray}{HTML}{6B6B6B}
\pgfplotsset{every axis/.append style={tick align=outside,tick pos=left,tick label style={font=\scriptsize},label style={font=\small},title style={font=\small,yshift=-1.5mm},every axis plot/.append style={line width=0.9pt},legend style={draw=none,fill=none,font=\scriptsize},legend cell align=left},
ref/.style={black!60,densely dotted,line width=0.6pt,forget plot},eb/.style={mark size=1.6pt,error bars/.cd,y dir=both,y explicit,error bar style={line width=0.6pt,solid},error mark options={mark size=1.2pt}}}
\begin{document}'''
O=[HEAD]; al=open(sys.argv[3]).read()
for n,L in (('schematic',schematic()),('alpro',[al]),('excess',excess()),('fieldmap',fieldmap()),('origin',origin()),('trends',trends()),('spectra',spectra())): O+=[f'% {n}',r'\begin{preview}%',*L,r'\end{preview}']
open(sys.argv[4],'w').write('\n'.join(O)+'\n\\end{document}\n')
