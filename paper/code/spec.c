// Exact two-state photon-ALP propagation and the two-sample Anderson-Darling statistic.
#include <math.h>
#include <stdlib.h>
#define NEMAX 512
void prop(int n,int nz,int nE,const double*F,const double*ne,double g,double m,const double*EkeV,double dz,double*P){
  double*hz=malloc(sizeof(double)*nz*nE);
  for(int i=0;i<nz;i++){double w=3.69e-11*sqrt(ne[i]>0?ne[i]:0);w*=w;for(int e=0;e<nE;e++)hz[i*nE+e]=.5*(m*m-w)/(2e3*EkeV[e]);}
  for(int k=0;k<n;k++){double pr[NEMAX],pi[NEMAX],ar[NEMAX],ai[NEMAX];for(int e=0;e<nE;e++){pr[e]=1;pi[e]=ar[e]=ai[e]=0;}
    for(int i=0;i<nz;i++){double hx=.5*g*F[k*nz+i]*1.95e-2;const double*h=hz+i*nE;
      for(int e=0;e<nE;e++){double o=sqrt(h[e]*h[e]+hx*hx)+1e-300,ph=o*dz,c=cos(ph),s=sin(ph)/o;
        double ur=h[e]*pr[e]+hx*ar[e],ui=h[e]*pi[e]+hx*ai[e],vr=hx*pr[e]-h[e]*ar[e],vi=hx*pi[e]-h[e]*ai[e];
        double a=c*pr[e]+s*ui,b=c*pi[e]-s*ur,d=c*ar[e]+s*vi,f=c*ai[e]-s*vr;pr[e]=a;pi[e]=b;ar[e]=d;ai[e]=f;}}
    for(int e=0;e<nE;e++)P[k*nE+e]=ar[e]*ar[e]+ai[e]*ai[e];}
  free(hz);}
double ad(const double*s,int n,const double*r,int m){double N=n+m,A=0;int i=0,j=0;
  for(int k=1;k<n+m;k++){if(j>=m||(i<n&&s[i]<=r[j]))i++;else j++;double q=N*i-(double)k*n;A+=q*q/((double)k*(N-k));}
  return A/((double)n*m);}

// as prop, with one density profile per sightline; energies are averaged in groups of nav
void propn(int n,int nz,int nE,int nav,const double*F,const double*ne,double g,double m,const double*EkeV,double dz,double*P){double t[NEMAX];
  for(int k=0;k<n;k++){prop(1,nz,nE,F+k*nz,ne+k*nz,g,m,EkeV,dz,t);for(int b=0;b<nE/nav;b++){double s=0;for(int e=0;e<nav;e++)s+=t[b*nav+e];P[k*(nE/nav)+b]=s/nav;}}}
