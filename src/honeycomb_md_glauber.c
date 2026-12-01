// Scaling-limit model near H_c: honeycomb monomer-dimer, Glauber link toggles (d in {0,1} only).
// usage: honeycomb_md_glauber x L tmax dt K seed
//   x = (H - H_c)/T; L = linear size (L*L A vertices, 3L^2/2 links, brick representation)
//   time unit tau0 = one attempt per link; K = number of lags (lag step dt)
// output: line 1 "p <dimer density>"; then "t C_M(t) C_link(t)" (normalised autocorrelations)
// Glauber dynamics of honeycomb monomer-dimer (scaling limit of [111] spin ice near Hc)
// move: toggle link whose both ends are free (on, cost bE=2x/3) or which is a dimer (off, cost -2x/3)
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static uint64_t s[2]={0x12345678abcdefULL,0x9e3779b97f4a7c15ULL};
static inline uint64_t nx(void){uint64_t s1=s[0];const uint64_t s0=s[1];s[0]=s0;s1^=s1<<23;s[1]=s1^s0^(s1>>17)^(s0>>26);return s[1]+s0;}
static inline double ur(void){return (nx()>>11)*(1.0/9007199254740992.0);}
int main(int argc,char**argv){
  double x=atof(argv[1]); int L=atoi(argv[2]); double tmax=atof(argv[3]), dt=atof(argv[4]); int K=atoi(argv[5]); s[0]^=atoi(argv[6])*0x9E3779B97F4A7C15ULL;
  int N=L*L, NL=0; int (*lk)[2]=malloc(sizeof(int[2])*3*N/2);
  for(int r=0;r<L;r++)for(int c=0;c<L;c++){int v=r*L+c; lk[NL][0]=v; lk[NL][1]=r*L+(c+1)%L; NL++;
    if((r+c)%2==0){lk[NL][0]=v; lk[NL][1]=((r+1)%L)*L+c; NL++;}}
  char*d=calloc(N,1),*n=calloc(NL,1);
  double won=1/(1+exp(2*x/3)), woff=1/(1+exp(-2*x/3)); // Glauber
  int ns=(int)(tmax/dt); int teq=ns/10;
  double *Ms=malloc(sizeof(double)*ns); char*hist=malloc((size_t)K*NL);
  double *Cl=calloc(K,sizeof(double)); long cnt[4096]={0}; double psum=0; long nd=0;
  for(int k=0;k<ns+teq;k++){
    long att=(long)(dt*NL);
    for(long a=0;a<att;a++){int l=nx()%NL; int v=lk[l][0],w=lk[l][1];
      if(n[l]){ if(ur()<woff){n[l]=0;d[v]=0;d[w]=0;nd--;} }
      else if(!d[v]&&!d[w]){ if(ur()<won){n[l]=1;d[v]=1;d[w]=1;nd++;} } }
    if(k<teq) continue; int t=k-teq;
    Ms[t]=(double)nd/NL; psum+=Ms[t];
    char*cur=hist+(size_t)(t%K)*NL; for(int l=0;l<NL;l++)cur[l]=n[l];
    for(int g=0;g<K && g<=t;g++){char*old=hist+(size_t)((t-g)%K)*NL; long c=0; for(int l=0;l<NL;l++)c+=cur[l]&old[l]; Cl[g]+=c; cnt[g]++;}
  }
  double p=psum/ns; printf("p %.6f\n",p);
  // global autocorr
  double var=0; for(int t=0;t<ns;t++)var+=(Ms[t]-p)*(Ms[t]-p); var/=ns;
  for(int g=0;g<K;g++){double c=0; for(int t=0;t+g<ns;t++)c+=(Ms[t]-p)*(Ms[t+g]-p); c/=(ns-g);
    double cl=(Cl[g]/cnt[g]/NL-p*p)/(p*(1-p)); printf("%g %.6f %.6f\n",g*dt,c/var,cl);}
}
