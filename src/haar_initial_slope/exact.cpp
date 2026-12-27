#include <complex>
#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
using C=std::complex<double>; using V=std::array<C,3>; using I=std::array<int,3>;
C dot(I k,V v){return double(k[0])*v[0]+double(k[1])*v[1]+double(k[2])*v[2];}
C dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
V conjv(V v){for(auto&x:v)x=std::conj(x);return v;}
V B(I k,V x,V y){C a=dot(k,x),b=dot(k,y);V z;for(int i=0;i<3;i++)z[i]=x[i]*b+y[i]*a;double d=k[0]*k[0]+k[1]*k[1]+k[2]*k[2];C c=dot(k,z)/d;for(int i=0;i<3;i++)z[i]-=double(k[i])*c;return z;}
int band(int r){return 1+(r>4)+(r>16)+(r>64)+(r>256);}
extern "C" void exact(int n,int radius,C* u,double* out){
 struct M{I k; V v; int b; double g[2];};
 std::vector<M> modes;int cut=(n-1)/3;
 auto id=[&](I k){return ((k[0]+n)%n*n+(k[1]+n)%n)*n+(k[2]+n)%n;};
 int m=n*n*n;
 std::vector<int> lookup(m,-1);
 for(int x=-cut;x<=cut;x++)for(int y=-cut;y<=cut;y++)for(int z=-cut;z<=cut;z++){
 int r=x*x+y*y+z*z;if(r==0||r>radius*radius)continue; I k{x,y,z};
 M a{k,{},band(r),{}};for(int i=0;i<3;i++)a.v[i]=u[i*m+id(k)];
 for(int s=0;s<2;s++){int w=n/(s?8:16);double g=1;for(int i:k)if(i)g*=sin(M_PI*i*w/n)/(w*sin(M_PI*i/n));a.g[s]=g*g;}
 lookup[id(k)]=modes.size();modes.push_back(a);
 }
 for(auto&p:modes)for(auto&q:modes){
 I k{p.k[0]+q.k[0],p.k[1]+q.k[1],p.k[2]+q.k[2]};
 if(abs(k[0])>cut||abs(k[1])>cut||abs(k[2])>cut)continue;
 int ix=lookup[id(k)];if(ix<0)continue;
 auto&a=modes[ix];auto uk=a.v;auto up=p.v;auto uq=q.v;
 auto first=B(k,B(p.k,uk,conjv(uq)),uq);
 auto sec=B(k,up,uq);
 double cpq=(p.k==q.k?.5:1);I nq{-q.k[0],-q.k[1],-q.k[2]};double ckq=(k==nq?.5:1);
 double val=(ckq*dot(conjv(uk),first)-.5*cpq*dot(conjv(sec),sec)).real();
 std::array<int,3> bs{a.b,p.b,q.b};std::sort(bs.begin(),bs.end());int code=100*bs[0]+10*bs[1]+bs[2];
 int target=code==233?1:code==122?2:code==112?3:0;
 for(int s=0;s<2;s++){out[s]+=a.g[s]*val;if(target)out[2*target+s]+=a.g[s]*val;}
 }
}
