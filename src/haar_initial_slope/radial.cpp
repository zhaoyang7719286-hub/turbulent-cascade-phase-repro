#include "exact.cpp"
extern "C" void radial(int n,int radius,C* u,double* out){
 int m=n*n*n,cut=(n-1)/3;
 auto id=[&](I k){return ((k[0]+n)%n*n+(k[1]+n)%n)*n+(k[2]+n)%n;};
 auto U=[&](I k){V v;for(int i=0;i<3;i++)v[i]=u[i*m+id(k)];return v;};
 auto neg=[](I k){return I{-k[0],-k[1],-k[2]};};
 auto r2=[](I k){return k[0]*k[0]+k[1]*k[1]+k[2]*k[2];};
 auto norm=[](V v){return std::norm(v[0])+std::norm(v[1])+std::norm(v[2]);};
 auto G=[&](I k,int s){int w=n/(s?8:16);double g=1;for(int i:k)if(i)g*=sin(M_PI*i*w/n)/(w*sin(M_PI*i/n));return g*g;};
 std::vector<I> modes;
 for(int x=-cut;x<=cut;x++)for(int y=-cut;y<=cut;y++)for(int z=-cut;z<=cut;z++){
 I k{x,y,z};int r=r2(k);if(r&&r<=radius*radius)modes.push_back(k);
 }
 for(auto&a:modes)for(auto&b:modes){
 if(!(a<b))continue;I c{-a[0]-b[0],-a[1]-b[1],-a[2]-b[2]};
 if(!(b<c)||r2(c)>radius*radius||!r2(c)||abs(c[0])>cut||abs(c[1])>cut||abs(c[2])>cut)continue;
 if(neg(c)<a)continue; // canonical among opposite signed triangles
 auto ua=U(a),ub=U(b),uc=U(c);
 // collinear repeated wavevectors omitted; their solenoidal B terms vanish identically.
 double na=norm(ua),nb=norm(ub),nc=norm(uc);if(!na||!nb||!nc)continue;
 C ca=dot(ua,B(neg(a),ub,uc)),cb=dot(ub,B(neg(b),ua,uc)),cc=dot(uc,B(neg(c),ua,ub));
 C d=ca/na+cb/nb+cc/nc;
 std::array<int,3> bs{band(r2(a)),band(r2(b)),band(r2(c))};std::sort(bs.begin(),bs.end());int code=100*bs[0]+10*bs[1]+bs[2];int target=code==233?1:code==122?2:code==112?3:0;
 for(int s=0;s<2;s++){double val=-((G(a,s)*ca+G(b,s)*cb+G(c,s)*cc)*std::conj(d)).real();out[s]+=val;if(target)out[2*target+s]+=val;}
 }
}
