// Exact photon-ALP propagation of unpolarized light: three states, both photon polarizations. In each cell the photon component along the transverse field mixes with the ALP.
#include <math.h>
#define NE 512
void prop3(int n,int nz,int nE,int nav,const double*F1,const double*F2,const double*ne,double g,double m,const double*EkeV,double dz,double*P){
#pragma GCC ivdep
  for(int k=0;k<n;k++){ double s[2][6][NE]; double t[NE];
    for(int p=0;p<2;p++)for(int q=0;q<6;q++)for(int e=0;e<nE;e++)s[p][q][e]=(q==2*p);
    for(int i=0;i<nz;i++){ double b1=F1[k*nz+i],b2=F2[k*nz+i],b=sqrt(b1*b1+b2*b2),cx=b>0?b1/b:1,sx=b>0?b2/b:0,hx=.5*g*b*1.95e-2,w=3.69e-11*sqrt(ne[k*nz+i]>0?ne[k*nz+i]:0); w=.5*(m*m-w*w)/2e3;
      double h[NE],c[NE],sn[NE],cp[NE],sp[NE];
      for(int e=0;e<nE;e++){ h[e]=w/EkeV[e]; double o=sqrt(h[e]*h[e]+hx*hx)+1e-300; c[e]=cos(o*dz); sn[e]=sin(o*dz)/o; cp[e]=cos(h[e]*dz); sp[e]=sin(h[e]*dz); }
      for(int p=0;p<2;p++){ double (*u)[NE]=s[p]; for(int e=0;e<nE;e++){
        double lr=cx*u[0][e]+sx*u[2][e],li=cx*u[1][e]+sx*u[3][e],tr=-sx*u[0][e]+cx*u[2][e],ti=-sx*u[1][e]+cx*u[3][e],ar=u[4][e],ai=u[5][e];
        double ur=h[e]*lr+hx*ar,ui=h[e]*li+hx*ai,vr=hx*lr-h[e]*ar,vi=hx*li-h[e]*ai;
        double Lr=c[e]*lr+sn[e]*ui,Li=c[e]*li-sn[e]*ur; u[4][e]=c[e]*ar+sn[e]*vi; u[5][e]=c[e]*ai-sn[e]*vr;
        double Tr=cp[e]*tr+sp[e]*ti,Ti=cp[e]*ti-sp[e]*tr; u[0][e]=cx*Lr-sx*Tr; u[1][e]=cx*Li-sx*Ti; u[2][e]=sx*Lr+cx*Tr; u[3][e]=sx*Li+cx*Ti; } } }
    for(int e=0;e<nE;e++)t[e]=.5*(s[0][4][e]*s[0][4][e]+s[0][5][e]*s[0][5][e]+s[1][4][e]*s[1][4][e]+s[1][5][e]*s[1][5][e]);
    for(int b=0;b<nE/nav;b++){double z=0;for(int e=0;e<nav;e++)z+=t[b*nav+e];P[k*(nE/nav)+b]=z/nav;} }}
