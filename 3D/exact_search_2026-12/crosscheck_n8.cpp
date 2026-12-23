// n=8, no free edges: plain search over ALL 21-subsets of the 56 triangles, no vertex-link shortcut; exact rank mod a prime.
// Run the two halves:  ./crosscheck_n8 0  and  ./crosscheck_n8 1  (about 20 minutes each), then add the counts.
#include <bits/stdc++.h>
using namespace std;const long P=1000003;int id[8][8],T[56][3],deg[28],rm_[57][28],pk[21];int tri[56][3];int PART,CN;map<array<int,4>,long>H;
long pw(long a,long e){long r=1;for(;e;e>>=1,a=a*a%P)if(e&1)r=r*a%P;return r;}
int rk(){long M[28][21]={};for(int k=0;k<21;k++){M[T[pk[k]][0]][k]=1;M[T[pk[k]][1]][k]=P-1;M[T[pk[k]][2]][k]=1;}int r=0;for(int c=0;c<21;c++){int p=-1;for(int i=r;i<28;i++)if(M[i][c]){p=i;break;}if(p<0)continue;swap_ranges(M[p],M[p]+21,M[r]);long iv=pw(M[r][c],P-2);for(int i=r+1;i<28;i++)if(M[i][c]){long a=M[i][c]*iv%P;for(int k=c;k<21;k++)M[i][k]=((M[i][k]-a*M[r][k])%P+P)%P;}r++;}return r;}
void go(int i,int k){if(i==12&&(CN++&1)!=PART)return;if(k==21){int f=0;for(int e=0;e<28;e++){if(!deg[e])return;f+=deg[e]==1;}if(f>0)return;
  H[{f,rk(),0,0}]++;return;}
 if(56-i<21-k)return;int f=0,d=0;for(int e=0;e<28;e++){int m=deg[e]+rm_[i][e];if(!m)return;if(m==1&&++f>0)return;if(deg[e]<2)d+=2-deg[e];}if(d>3*(21-k))return;
 pk[k]=i;for(int q=0;q<3;q++)deg[T[i][q]]++;go(i+1,k+1);for(int q=0;q<3;q++)deg[T[i][q]]--;go(i+1,k);}
int main(int ac,char**av){PART=atoi(av[1]);int c=0;for(int a=0;a<8;a++)for(int b=a+1;b<8;b++)id[a][b]=c++;c=0;for(int a=0;a<8;a++)for(int b=a+1;b<8;b++)for(int d=b+1;d<8;d++){tri[c][0]=a;tri[c][1]=b;tri[c][2]=d;T[c][0]=id[b][d];T[c][1]=id[a][d];T[c][2]=id[a][b];c++;}
 for(int i=55;i>=0;i--){for(int e=0;e<28;e++)rm_[i][e]=rm_[i+1][e];for(int q=0;q<3;q++)rm_[i][T[i][q]]++;}go(0,0);for(auto&h:H)printf("free=%d rank=%d disconnected_link=%d count=%ld\n",h.first[0],h.first[1],h.first[2],h.second);}
