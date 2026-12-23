// n=7: plain search over ALL 15-subsets of the 35 triangles, no vertex-link shortcut; exact integer rank test mod prime
#include <bits/stdc++.h>
using namespace std;const long P=1000003;int id[7][7],T[35][3],deg[21],rm_[36][21],pk[15];int tri[35][3];map<array<int,4>,long>H;
long pw(long a,long e){long r=1;for(;e;e>>=1,a=a*a%P)if(e&1)r=r*a%P;return r;}
int rk(){long M[21][15]={};for(int k=0;k<15;k++){M[T[pk[k]][0]][k]=1;M[T[pk[k]][1]][k]=P-1;M[T[pk[k]][2]][k]=1;}int r=0;for(int c=0;c<15;c++){int p=-1;for(int i=r;i<21;i++)if(M[i][c]){p=i;break;}if(p<0)continue;swap_ranges(M[p],M[p]+15,M[r]);long iv=pw(M[r][c],P-2);for(int i=r+1;i<21;i++)if(M[i][c]){long a=M[i][c]*iv%P;for(int k=c;k<15;k++)M[i][k]=((M[i][k]-a*M[r][k])%P+P)%P;}r++;}return r;}
void go(int i,int k){if(k==15){int f=0;for(int e=0;e<21;e++){if(!deg[e])return;f+=deg[e]==1;}if(f>1)return;
  // disconnected link?
  int dis=0;for(int v=0;v<7;v++){int c[7];iota(c,c+7,0);for(int j=0;j<15;j++){int*t=tri[pk[j]];int o[2],m=0,in=0;for(int q=0;q<3;q++)if(t[q]==v)in=1;else if(m<2)o[m++]=t[q];if(in){int a=c[o[0]],b=c[o[1]];for(int&x:c)if(x==a)x=b;}}set<int>s;for(int x=0;x<7;x++)if(x!=v)s.insert(c[x]);dis|=s.size()>1;}
  H[{f,rk(),dis,0}]++;return;}
 if(35-i<15-k)return;int f=0,d=0;for(int e=0;e<21;e++){int m=deg[e]+rm_[i][e];if(!m)return;if(m==1&&++f>1)return;if(deg[e]<2)d+=2-deg[e];}if(d>3*(15-k)+1)return;
 pk[k]=i;for(int q=0;q<3;q++)deg[T[i][q]]++;go(i+1,k+1);for(int q=0;q<3;q++)deg[T[i][q]]--;go(i+1,k);}
int main(){int c=0;for(int a=0;a<7;a++)for(int b=a+1;b<7;b++)id[a][b]=c++;c=0;for(int a=0;a<7;a++)for(int b=a+1;b<7;b++)for(int d=b+1;d<7;d++){tri[c][0]=a;tri[c][1]=b;tri[c][2]=d;T[c][0]=id[b][d];T[c][1]=id[a][d];T[c][2]=id[a][b];c++;}
 for(int i=34;i>=0;i--){for(int e=0;e<21;e++)rm_[i][e]=rm_[i+1][e];for(int q=0;q<3;q++)rm_[i][T[i][q]]++;}go(0,0);for(auto&h:H)printf("free=%d rank=%d disconnected_link=%d count=%ld\n",h.first[0],h.first[1],h.first[2],h.second);}
