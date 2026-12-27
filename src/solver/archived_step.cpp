// Single-threaded real FFTW rotational DNS, normalised half-spectrum.
// Only the strict two-thirds cube is stored between transforms.
#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>
using Z=std::complex<double>;
extern "C" {
void* fftw_plan_dft_r2c_3d(int,int,int,double*,Z*,unsigned);
void* fftw_plan_dft_c2r_3d(int,int,int,Z*,double*,unsigned);
void fftw_execute_dft_c2r(void*,Z*,double*);
void fftw_execute_dft_r2c(void*,double*,Z*);
void fftw_destroy_plan(void*);
}
struct Mode {int id; double x,y,z,r2;};
struct Vec {Z x,y,z;};
struct Solver {
    int n,m,h;
    std::vector<Mode> modes;
    std::vector<Vec> state,initial;
    std::vector<Z> spec;
    std::vector<double> real;
    void *inverse,*forward;
    Solver(int N):n(N),m(n*n*n),h(n*n*(n/2+1)),spec(h),real(6*m) {
        int cut=(n-1)/3;
        for(int i=-cut;i<=cut;i++) for(int j=-cut;j<=cut;j++)
            for(int k=0;k<=cut;k++) {
                int r=i*i+j*j+k*k;
                if(r) modes.push_back({((i+n)%n*n+(j+n)%n)*(n/2+1)+k,double(i),double(j),double(k),double(r)});
            }
        inverse=fftw_plan_dft_c2r_3d(n,n,n,spec.data(),real.data(),64);
        forward=fftw_plan_dft_r2c_3d(n,n,n,real.data(),spec.data(),64);
        state.resize(modes.size());
        initial.resize(modes.size());
    }
    ~Solver(){fftw_destroy_plan(inverse);fftw_destroy_plan(forward);}
    void run(Z* data,int steps,double dt,double nu,bool nonlinear){
        for(size_t l=0;l<modes.size();l++) {
            int i=modes[l].id;
            state[l]={data[i],data[h+i],data[2*h+i]};
        }
        const double weights[]={1.,.25,2./3.};
        const Z I(0,1);
        std::vector<Vec> rhs(modes.size());
        for(int step=0;step<steps;step++){
            initial=state;
            for(double b:weights) {
                double power_norm=0;
                if(nonlinear){
                    for(int d=0;d<6;d++) {
                        std::fill(spec.begin(),spec.end(),Z{});
                        for(size_t l=0;l<modes.size();l++) {
                            auto k=modes[l];auto u=state[l];
                            switch(d){
                                case 0:spec[k.id]=u.x;break;
                                case 1:spec[k.id]=u.y;break;
                                case 2:spec[k.id]=u.z;break;
                                case 3:spec[k.id]=I*(k.y*u.z-k.z*u.y);break;
                                case 4:spec[k.id]=I*(k.z*u.x-k.x*u.z);break;
                                case 5:spec[k.id]=I*(k.x*u.y-k.y*u.x);break;
                            }
                        }
                        fftw_execute_dft_c2r(inverse,spec.data(),real.data()+d*m);
                    }
                    double *p=real.data();
                    for(int i=0;i<m;i++){
                        double x=p[i],y=p[i+m],z=p[i+2*m],a=p[i+3*m],c=p[i+4*m],e=p[i+5*m];
                        p[i]=y*e-z*c;p[i+m]=z*a-x*e;p[i+2*m]=x*c-y*a;
                    }
                    for(int d=0;d<3;d++) {
                        fftw_execute_dft_r2c(forward,real.data()+d*m,spec.data());
                        for(size_t l=0;l<modes.size();l++){
                            Z value=spec[modes[l].id]/double(m);
                            if(d==0)rhs[l].x=value;
                            if(d==1)rhs[l].y=value;
                            if(d==2)rhs[l].z=value;
                        }
                    }
                }
                for(size_t l=0;l<modes.size();l++) if(modes[l].r2<=4){
                    auto u=state[l];
                    power_norm+=(modes[l].z?2.:1.)*(norm(u.x)+norm(u.y)+norm(u.z));
                }
                for(size_t l=0;l<modes.size();l++){
                    auto k=modes[l];auto u=state[l];auto v=initial[l];auto a=rhs[l];
                    double f=1.+dt*((k.r2<=4?.1/power_norm:0.)-nu*k.r2);
                    Vec w{(1-b)*v.x+b*(f*u.x+dt*a.x),(1-b)*v.y+b*(f*u.y+dt*a.y),(1-b)*v.z+b*(f*u.z+dt*a.z)};
                    Z dot=(w.x*k.x+w.y*k.y+w.z*k.z)/k.r2;
                    state[l]={w.x-k.x*dot,w.y-k.y*dot,w.z-k.z*dot};
                }
            }
        }
        std::fill(data,data+3*h,Z{});
        for(size_t l=0;l<modes.size();l++){
            int i=modes[l].id;
            data[i]=state[l].x;data[h+i]=state[l].y;data[2*h+i]=state[l].z;
        }
    }
};
extern "C" Solver* make_solver(int n){return new Solver(n);}
extern "C" void advance(Solver* s,Z* u,int steps,double dt,double nu,int nl){s->run(u,steps,dt,nu,nl);}
