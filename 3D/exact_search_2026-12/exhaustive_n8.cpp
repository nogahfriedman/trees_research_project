// Exhaustive: all sets of r=C(n-1,2) triangles with vertex 0 having a GIVEN link (n-1 edges) and at most one free edge.
#include <bits/stdc++.h>
using namespace std; extern int FS; typedef uint64_t u; const u P=131071; // > 3^{10.5}, so nonzero minors never vanish mod P
static inline u red(u x){x=(x&P)+(x>>17);x=(x&P)+(x>>17);return x>=P?x-P:x;}
u pw(u a,u e){u r=1;for(;e;e>>=1,a=red(a*a))if(e&1)r=red(r*a);return r;}
int n,m,E,T,need,cut; int eid[10][10]; vector<array<int,3>> tr,te; vector<pair<int,int>> ed; 
int deg0[40],deg[40],rem_[60][40],vd[10]; vector<int> star; int pick[60];
long leaves=0; map<array<int,4>,long> H; // (free, hypertree?, zeros, #vertices of degree n-1)->count
void leaf(){leaves++;int f=0;for(int e=0;e<E;e++)f+=deg[e]==1;
 int c[10]={0};c[0]=n-1;for(int s:star){c[ed[s].first]++;c[ed[s].second]++;}for(int i=0;i<need;i++)for(int x:tr[pick[i]])c[x]++;
 int w=0;for(int v=0;v<n;v++){ if(v&&0)continue; w+=c[v]==n-1;}
 static u M[24][64];int W=T+E;bool B[64]={0};for(int i=0;i<E;i++)for(int j=0;j<W;j++)M[i][j]=0;
 for(int j=0;j<T;j++){M[te[j][0]][j]=1;M[te[j][1]][j]=P-1;M[te[j][2]][j]=1;}for(int i=0;i<E;i++)M[i][T+i]=1;
 bool ur[24]={0};for(int s:star){ur[s]=1;B[T+s]=1;}for(int i=0;i<need;i++)B[pick[i]]=1;bool ok=1;
 for(int i=0;i<need&&ok;i++){int j=pick[i],p=-1;for(int q=0;q<E;q++)if(!ur[q]&&M[q][j]){p=q;break;}if(p<0){ok=0;break;}ur[p]=1;
  u iv=pw(M[p][j],P-2);for(int k=0;k<W;k++)M[p][k]=red(M[p][k]*iv);
  for(int q=0;q<E;q++)if(q!=p&&M[q][j]){u a=P-M[q][j];for(int k=0;k<W;k++){u x=M[q][k]+a*M[p][k];x=(x&P)+(x>>17);x=(x&P)+(x>>17);M[q][k]=x>=P?x-P:x;}}}
 int z=-1;if(ok){z=0;for(int k=0;k<W;k++)if(!B[k])for(int q=0;q<E;q++)z+=M[q][k]==0;}
 H[{f,ok,z,w}]++;
 if(ok&&z<=cut){printf("X %d %d",f+FS,z);for(int s:star)printf(" 0,%d,%d",ed[s].first,ed[s].second);for(int i=0;i<need;i++)printf(" %d,%d,%d",tr[pick[i]][0],tr[pick[i]][1],tr[pick[i]][2]);puts("");}}
void dfs(int i,int k){ if(k==need){int f=0;for(int e=0;e<E;e++){if(!deg[e])return;f+=deg[e]==1;}if(f+FS<=1)leaf();return;}
 if(T-i<need-k)return;int d=0,f=0;for(int e=0;e<E;e++){int mx=deg[e]+rem_[i][e];if(mx==0)return;if(mx==1&&++f+FS>1)return;if(deg[e]<2)d+=2-deg[e];}
 if(d>3*(need-k)+1)return;
 for(int q=0;q<3;q++)deg[te[i][q]]++;pick[k]=i;dfs(i+1,k+1);for(int q=0;q<3;q++)deg[te[i][q]]--;dfs(i+1,k);}
int main(int c,char**v){n=atoi(v[1]);cut=atoi(v[2]);for(int a=1;a<n;a++)for(int b=a+1;b<n;b++){eid[a][b]=ed.size();ed.push_back({a,b});}E=ed.size();
 for(int a=1;a<n;a++)for(int b=a+1;b<n;b++)for(int d=b+1;d<n;d++){tr.push_back({a,b,d});te.push_back({eid[b][d],eid[a][d],eid[a][b]});}T=tr.size();need=E-(n-1);
 int fs=0,sd[10]={0};for(int i=3;i<c;i++){int a=v[i][0]-'0',b=v[i][1]-'0';star.push_back(eid[a][b]);deg[eid[a][b]]++;sd[a]++;sd[b]++;}
 // edges 0-v: free iff v has degree 1 in the link; then no other free edge is allowed
 for(int a=1;a<n;a++)fs+=sd[a]==1; 
 for(int i=T-1;i>=0;i--){for(int e=0;e<E;e++)rem_[i][e]=rem_[i+1][e];for(int q=0;q<3;q++)rem_[i][te[i][q]]++;}
 FS=fs;dfs(0,0);for(auto&h:H)printf("H %d %d %d %d %ld\n",h.first[0]+fs,h.first[1],h.first[2],h.first[3],h.second);}
int FS;
