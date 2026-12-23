#include <cmath>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif
#include <algorithm>
#include <vector>
// Compute the last column of the unitary propagation matrix, then
// (1-|Uaa|^2)/2 = (|Uxa|^2+|Uya|^2)/2, for an unpolarized input.
// Subtract the common photon diagonal. Rotate into the local coupled
// polarization, propagate the 2 by 2 block analytically, and rotate back.
extern "C" double run(const double* fields,const double* ne,const double* energy,const double* couplings,
 int n,int nz,int m,int ng,int nbase,double* out) {
 std::vector<double> mem(m*(ng*6+6),0.);
 const double gc=1.e-9*1.95e-2*1.5637e26; // includes dz/2 at dz = 2 kpc
 const double eta=1.e-24*1.5637e26/2000.; // includes dz/2
 double maxerr=0.;
 auto *p=mem.data(),*cr=p+m,*si=p+2*m,*co=p+3*m,*sn=p+4*m;
 for(int k=0;k<n;k++){
  std::fill(p+5*m,p+mem.size(),0.);
  for(int l=0;l<ng;l++)std::fill(p+(9+l*6)*m,p+(10+l*6)*m,1.);
  for(int z=0;z<nz;z++){
   double a=fields[(k*nz+z)*2],b=fields[(k*nz+z)*2+1],B=std::sqrt(a*a+b*b);
   double x=B>0?a/B:1.,y=B>0?b/B:0.;
   double t=eta*(1.-36.9*36.9*ne[(k%nbase)*nz+z]);
   for(int j=0;j<m;j++)p[j]=t/energy[j];
#ifdef __APPLE__
   vvsincos(si,cr,p,&m);
#else
   for(int j=0;j<m;j++){cr[j]=std::cos(p[j]);si[j]=std::sin(p[j]);}
#endif
   for(int l=0;l<ng;l++){
    double d=gc*couplings[l]*B;
    auto *xr=p+(5+l*6)*m,*xi=xr+m,*yr=xi+m,*yi=yr+m,*ar=yi+m,*ai=ar+m;
#ifdef __APPLE__
    auto *theta=p+(5+ng*6)*m;
    for(int j=0;j<m;j++)theta[j]=std::sqrt(p[j]*p[j]+d*d);
    vvsincos(sn,co,theta,&m);
    for(int j=0;j<m;j++)sn[j]=theta[j]>0?sn[j]/theta[j]:1.;
#else
    for(int j=0;j<m;j++){
     double u=std::sqrt(p[j]*p[j]+d*d);
     co[j]=std::cos(u);sn[j]=u>0?std::sin(u)/u:1.;
    }
#endif
    for(int j=0;j<m;j++){
     double r=x*xr[j]+y*yr[j],i=x*xi[j]+y*yi[j];
     double aa=ar[j],bb=ai[j],c=co[j],u=sn[j]*p[j],v=sn[j]*d;
     double pr=r*c+u*i+v*bb,pi=i*c-u*r-v*aa;
     double br=aa*c-u*bb+v*i,bi=bb*c+u*aa-v*r;
     double dr=cr[j]*pr-si[j]*pi-r,di=si[j]*pr+cr[j]*pi-i;
     xr[j]+=x*dr;xi[j]+=x*di;yr[j]+=y*dr;yi[j]+=y*di;
     ar[j]=cr[j]*br-si[j]*bi;ai[j]=si[j]*br+cr[j]*bi;
    }
   }
  }
  for(int l=0;l<ng;l++){
   auto *xr=p+(5+l*6)*m,*xi=xr+m,*yr=xi+m,*yi=yr+m,*ar=yi+m,*ai=ar+m;
   for(int j=0;j<m;j++){
    double pr=xr[j]*xr[j]+xi[j]*xi[j]+yr[j]*yr[j]+yi[j]*yi[j];
    out[(k*ng+l)*m+j]=pr/2;
    maxerr=std::max(maxerr,std::abs(pr+ar[j]*ar[j]+ai[j]*ai[j]-1));
   }
  }
 }
 return maxerr;
}
// Two-sample Anderson-Darling continuous rank statistic. Samples are sorted.
extern "C" void compare(const double *v,const double *ref,int rows,int n,int m,double *out) {
 int N=n+m;
 std::vector<double> weights(N);
 for(int j=1;j<N;j++)weights[j]=1./(double(j)*(N-j)*n*m);
 for(int k=0;k<rows;k++){
  int x=0,y=0;
  double s=0.;
  for(int j=1;j<N;j++){
   if(x<n && (y>=m || v[x]<ref[y]))x++;else y++;
   double a=double(N)*x-double(j)*n;
   s+=a*a*weights[j];
  }
  out[k]=s;v+=n;
 }
}
