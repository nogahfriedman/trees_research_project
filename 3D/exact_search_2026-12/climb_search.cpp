// Search for 2-hypertrees with the largest average path length.
// 1. random hypertree  2. climb torsion: swap at the largest |T[s,t]| > 1  3. anneal on the number of zeros in T = B^-1 G
// Zeros are counted modulo 2^31-1. The double-precision tableau only guides the search and is rebuilt every 200 swaps.
// Build: g++ -O3 -march=native -ffast-math -o climb_search climb_search.cpp
// Run:   ./climb_search n seed seconds stop_after_k_hits [climb]     ("climb" = skip step 3)
// Output line: n  restart  zeros_after_climb  ln(torsion)  best_zeros  ln(torsion)  time [F face indices]
// Face indices follow itertools.combinations(range(n), 3). best_zeros = 0 means every path has the maximal length C(n-1,2).
#include <bits/stdc++.h>
using namespace std; typedef uint64_t u; const u P=2147483647ULL;
static inline u red(u x){x=(x&P)+(x>>31);x=(x&P)+(x>>31);return x>=P?x-P:x;}
u pw(u a,u e){u r=1;for(;e;e>>=1,a=red(a*a))if(e&1)r=red(r*a);return r;}
int n,r,N; vector<array<int,3>> F; vector<int> bas,non; vector<double> D; vector<u> M;
mt19937_64 g; double U(){return (g()>>11)*0x1.0p-53;}
void init(){F.clear();bas.clear();non.clear();for(int a=0;a<n;a++)for(int b=a+1;b<n;b++)for(int c=b+1;c<n;c++){(a==0?bas:non).push_back(F.size());F.push_back({a,b,c});}
 r=bas.size();N=non.size();D.assign((size_t)r*N,0);M.assign((size_t)r*N,0);map<pair<int,int>,int> id;for(int i=0;i<r;i++)id[{F[bas[i]][1],F[bas[i]][2]}]=i;
 for(int j=0;j<N;j++){auto f=F[non[j]];int a=id[{f[1],f[2]}],b=id[{f[0],f[2]}],c=id[{f[0],f[1]}];D[a*N+j]=1;D[b*N+j]=-1;D[c*N+j]=1;M[a*N+j]=1;M[b*N+j]=P-1;M[c*N+j]=1;}}
// zeros after pivot (s,t)
int trial(int s,int t){u iv=pw(M[s*N+t],P-2);static vector<u> q;q.resize(N);u*S=&M[s*N];for(int j=0;j<N;j++)q[j]=red(S[j]*iv);
 q[t]=P-iv; long z=0; for(int j=0;j<N;j++)z+=(q[j]==0);
 for(int i=0;i<r;i++)if(i!=s){u m=P-M[i*N+t];if(m==P)m=0;u*R=&M[i*N];u sv=R[t];R[t]=0;u c=0;for(int j=0;j<N;j++){u x=R[j]+m*q[j];x=(x&P)+(x>>31);x=(x&P)+(x>>31);c+=(x==0)|(x==P);}R[t]=sv;z+=c;}
 return z;}
void piv(int s,int t){u iv=pw(M[s*N+t],P-2);u*S=&M[s*N];double*E=&D[s*N];double di=1/E[t];
 for(int j=0;j<N;j++){S[j]=red(S[j]*iv);E[j]*=di;} S[t]=iv;E[t]=di;
 for(int i=0;i<r;i++)if(i!=s){u*R=&M[i*N];double*G=&D[i*N];u m=R[t]?P-R[t]:0;double d=G[t];R[t]=0;G[t]=0;if(!m)continue;
  for(int j=0;j<N;j++){u x=R[j]+m*S[j];x=(x&P)+(x>>31);x=(x&P)+(x>>31);R[j]=x==P?0:x;}
  for(int j=0;j<N;j++)G[j]-=d*E[j];}
 swap(bas[s],non[t]);}
void pivM(int s,int t){u iv=pw(M[s*N+t],P-2);u*S=&M[s*N];for(int j=0;j<N;j++)S[j]=red(S[j]*iv);S[t]=iv;
 for(int i=0;i<r;i++)if(i!=s){u*R=&M[i*N];u m=R[t]?P-R[t]:0;R[t]=0;if(!m)continue;for(int j=0;j<N;j++){u x=R[j]+m*S[j];x=(x&P)+(x>>31);x=(x&P)+(x>>31);R[j]=x==P?0:x;}}swap(bas[s],non[t]);}
void pivD(int s,int t){double*E=&D[s*N];double di=1/E[t];for(int j=0;j<N;j++)E[j]*=di;E[t]=di;
 for(int i=0;i<r;i++)if(i!=s){double*G=&D[i*N];double d=G[t];G[t]=0;if(d==0)continue;for(int j=0;j<N;j++)G[j]-=d*E[j];}swap(bas[s],non[t]);}
// rebuild from the star with complete pivoting inside the target block; returns log torsion
double refac(bool both){vector<char> in(F.size(),0);for(int x:bas)in[x]=1;init();double l=0;
 while(1){int bs=-1,bt=-1;double m=1e-7;for(int i=0;i<r;i++)if(!in[bas[i]])for(int j=0;j<N;j++)if(in[non[j]]&&fabs(D[i*N+j])>m){m=fabs(D[i*N+j]);bs=i;bt=j;}
  if(bs<0)break;l+=log(m);if(both)piv(bs,bt);else pivD(bs,bt);}
 for(int x:bas)if(!in[x]){fprintf(stderr,"refac fail\n");exit(1);}return l;}
int zeros(){int z=0;for(u x:M)z+=x==0;return z;}
int main(int c,char**v){n=atoi(v[1]);g.seed(atoi(v[2]));double T=atof(v[3]);int stop=atoi(v[4]);bool climbOnly=c>5;auto t0=chrono::steady_clock::now();
 auto el=[&]{return chrono::duration<double>(chrono::steady_clock::now()-t0).count();};int best=1e9,found=0;
 for(int rs=0;el()<T;rs++){init();double lt=0;
  for(int k=0;k<3*r;){int s=g()%r,t=g()%N;if(M[s*N+t]){pivM(s,t);k++;}}
  lt=refac(false);int since=0;
  while(1){vector<int> cand;double mx=0;for(int i=0;i<r*N;i++)mx=max(mx,fabs(D[i]));if(mx<1+1e-6)break;
   for(int i=0;i<r*N;i++)if(fabs(D[i])>mx*0.9999&&fabs(D[i])>1+1e-6)cand.push_back(i);int k=cand[g()%cand.size()];pivD(k/N,k%N);if(++since%200==0)refac(false);}
  lt=refac(true);
  int z0=zeros(),z=z0,bz=z;double lt0=lt;vector<int> bb=bas;double blt=lt;
  double temp=max(1.0,z0*0.02);double tstart=el(),bud=T/3;
  while(bz>0&&!climbOnly){double f=(el()-tstart)/bud;if(f>1||el()>T)break;double te=temp*pow(0.15/temp,f);
   int s,t;do{s=g()%r;t=g()%N;}while(!M[s*N+t]||fabs(D[s*N+t])<0.05+0.6*U());
   int y=trial(s,t);if(y<=z||U()<exp((z-y)/te)){lt+=log(fabs(D[s*N+t]));piv(s,t);z=y;if(++since%200==0)lt=refac(true);if(z<bz){bz=z;bb=bas;blt=lt;}}}
  bool rec=climbOnly||bz<best||bz==0;best=min(best,bz);
  printf("%d %d %d %.4f %d %.4f %.1f",n,rs,z0,lt0,bz,blt,el());if(rec){printf(" F");sort(bb.begin(),bb.end());for(int x:bb)printf(" %d",x);}puts("");fflush(stdout);
  if(bz==0&&++found>=stop)break;}
}