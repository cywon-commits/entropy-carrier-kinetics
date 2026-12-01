// usage: pyrochlore_111_glauber H T L tmax dt K seed
//   J = 1, field along [111]; L^3 FCC primitive cells (N = 4 L^3 spins); single-spin-flip Glauber
//   time unit tau0 = one attempt per spin; samples every dt, K lags
// output: line 1 "m <magnetisation per spin along [111]> rho <monopole density per tetrahedron>";
//   then "t C_M(t) C_N(t)" (autocorrelations of magnetisation and monopole number)
// nn spin ice on pyrochlore, field || [111], single-spin-flip Glauber. J=1.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static uint64_t s[2]={0x2545F4914F6CDD1DULL,0x9e3779b97f4a7c15ULL};
static inline uint64_t nx(void){uint64_t s1=s[0];const uint64_t s0=s[1];s[0]=s0;s1^=s1<<23;s[1]=s1^s0^(s1>>17)^(s0>>26);return s[1]+s0;}
static inline double ur(void){return (nx()>>11)*(1.0/9007199254740992.0);}
static inline int w(int q){q=abs(q);return q==2?1:(q==4?2:0);}
int L; static inline int cell(int a,int b,int c){a=(a%L+L)%L;b=(b%L+L)%L;c=(c%L+L)%L;return (a*L+b)*L+c;}
int main(int argc,char**argv){
  double H=atof(argv[1]),T=atof(argv[2]); L=atoi(argv[3]); double tmax=atof(argv[4]),dt=atof(argv[5]); int K=atoi(argv[6]);
  s[0]^=(uint64_t)atoll(argv[7])*0x9E3779B97F4A7C15ULL; for(int i=0;i<20;i++)nx();
  int C=L*L*L, N=4*C;
  // site index = 4*cell+k ; up tet index = cell ; down tet index = C+cell
  int *up=malloc(sizeof(int)*N),*dn=malloc(sizeof(int)*N); double p[4]={-1,1./3,1./3,1./3};
  int sh[4][3]={{0,0,0},{1,0,0},{0,1,0},{0,0,1}}; // a_k shifts in primitive coords
  for(int a=0;a<L;a++)for(int b=0;b<L;b++)for(int c=0;c<L;c++)for(int k=0;k<4;k++){
    int i=4*cell(a,b,c)+k; up[i]=cell(a,b,c);
    dn[i]=C+cell(a+sh[k][0],b+sh[k][1],c+sh[k][2]); } // down tet R' contains (R'-a_k)+b_k
  signed char*sp=malloc(N); int*Q=calloc((size_t)2*(size_t)C,sizeof(int));
  // start in kagome-ice-like state? random start then equilibrate
  for(int i=0;i<N;i++){sp[i]=(nx()&1)?1:-1;}
  for(int i=0;i<N;i++){Q[up[i]]+=-sp[i]; Q[dn[i]]+=sp[i];}
  double b=1/T; double M=0; for(int i=0;i<N;i++)M+=p[i&3]*sp[i];
  // precompute rates: dE = 2(s*Qu+1) + 2(-s*Qd+1) + 2H p s ; s*Qu in[-4,4], s*Qd in[-4,4], sublattice type 0/1, s=+-1
  int ns=(int)(tmax/dt), teq=ns/5; double*Ms=malloc(sizeof(double)*ns),*Ns=malloc(sizeof(double)*ns);
  long nm=0; for(int t=0;t<2*C;t++) nm+=abs(Q[t])/2==1?1:(abs(Q[t])==4?2:0);
  for(int k=0;k<ns+teq;k++){
    long att=(long)(dt*N);
    for(long a=0;a<att;a++){int i=nx()%N; int si=sp[i]; int qu=Q[up[i]],qd=Q[dn[i]];
      double dE=2*(si*qu+1)+2*(-si*qd+1)+2*H*p[i&3]*si;
      if(ur()*(1+exp(b*dE))<1){int u=up[i],d=dn[i]; nm-=w(Q[u])+w(Q[d]); sp[i]=-si; Q[u]+=2*si; Q[d]-=2*si; nm+=w(Q[u])+w(Q[d]); M-=2*p[i&3]*si;}}
    if(k>=teq){Ms[k-teq]=M/N; Ns[k-teq]=(double)nm/(2*C);}
  }
  double m=0,v=0; for(int t=0;t<ns;t++)m+=Ms[t]; m/=ns; for(int t=0;t<ns;t++)v+=(Ms[t]-m)*(Ms[t]-m); v/=ns;
  double rn=0,vn=0; for(int t=0;t<ns;t++)rn+=Ns[t]; rn/=ns; for(int t=0;t<ns;t++)vn+=(Ns[t]-rn)*(Ns[t]-rn); vn/=ns;
  printf("m %.6f rho %.6f\n",m,rn);
  for(int g=0;g<K;g++){double c=0,cn=0; for(int t=0;t+g<ns;t++){c+=(Ms[t]-m)*(Ms[t+g]-m); cn+=(Ns[t]-rn)*(Ns[t+g]-rn);} printf("%g %.6f %.6f\n",g*dt,c/(ns-g)/v,cn/(ns-g)/vn);}
}
