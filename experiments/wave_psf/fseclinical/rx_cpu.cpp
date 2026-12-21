// CPU test harness for two fixed Wave readouts at rank two or three.
// FFTW single precision C ABI. Unnormalized transforms in both directions.
#include <complex>
#include <vector>
#include <algorithm>
#include <cmath>
using C=std::complex<float>;
extern "C" {
void* fftwf_plan_dft_2d(int,int,C*,C*,int,unsigned);
void* fftwf_plan_dft_1d(int,C*,C*,int,unsigned);
void fftwf_execute_dft(void*,C*,C*);
}
#ifdef RANK_TWO
constexpr int K=2;
#else
constexpr int K=3;
#endif
constexpr int L=176*256;
extern "C" int rx_rank(){return K;}
#ifdef MPRAGE
#ifndef MPRAGE_LINES
#define MPRAGE_LINES 5632
#endif
constexpr int N=1200,M=MPRAGE_LINES;
#else
constexpr int N=420,M=9216;
#endif
extern "C" int rx_readout(){return N;}
extern "C" int rx_lines(){return M;}
constexpr float scl=1.0/std::sqrt(double(L)*N);
static void *fx,*hx,*fy,*hy;
extern "C" void init_rx(){
    alignas(64) C a[L];
    fx=fftwf_plan_dft_1d(N,a,a,-1,64);
    hx=fftwf_plan_dft_1d(N,a,a,1,64);
    fy=fftwf_plan_dft_2d(176,256,a,a,-1,64);
    hy=fftwf_plan_dft_2d(176,256,a,a,1,64);
}
// 0 normal, 1 adjoint, 2 forward, 3 Fourier-mode normal. v and out are compact arrays on the support.
extern "C" void rx(int mode,int nc,int threads,const int *bounds,const int *ix,const int *idx,
                   const C* u,const C* ramp,const C* wave,const C* maps,
                   const C* v, C* data,C* out, C* work){
    const int P=bounds[L];

    #pragma omp parallel num_threads(threads)
    {
        alignas(64) C buf[K*L];
        for(int coil=0;coil<nc;coil++){
            auto s=maps+size_t(coil)*P;
            auto dat=data+size_t(coil)*M*N;
            if(mode!=1){
                #pragma omp for schedule(static,32)
                for(int l=0;l<L;l++){
                    
                    for(int j=0;j<K;j++){
                        C *b=work+(j*L+l)*N;
                        std::fill_n(b,N,C(0,0));
                        for(int p=bounds[l];p<bounds[l+1];p++)
                            b[ix[p]]=v[j*P+p]*s[p]*ramp[ix[p]];
                        fftwf_execute_dft(fx,b,b);
                    }
                }
            }
            #pragma omp for schedule(static)
            for(int q=0;q<N;q++){
                const C *w=wave+q*L;
                if(mode!=1){
                    for(int j=0;j<K;j++){
                        C *b=buf+j*L;
                        auto a=work+j*L*N+q;
                        for(int l=0;l<L;l++)b[l]=w[l]*a[l*N];
                        fftwf_execute_dft(fy,b,b);
                    }
                }
                if constexpr(K==3) if(mode==3){
                    // Exact normal operator for the older phase-only Fourier modes.
                    const float *g=reinterpret_cast<const float*>(data);
                    for(int l=0;l<L;l++){
                        const C a=buf[l],b=buf[L+l],c=buf[2*L+l];
                        for(int j=0;j<K;j++)
                            buf[j*L+l]=a*g[(3*j)*L+l]+b*g[(3*j+1)*L+l]+c*g[(3*j+2)*L+l];
                    }
                    for(int j=0;j<K;j++){
                        C *b=buf+j*L;
                        fftwf_execute_dft(hy,b,b);
                        auto a=work+j*L*N+q;
                        for(int l=0;l<L;l++)a[l*N]=b[l]*std::conj(w[l])*(scl*scl);
                    }
                    continue;
                }
                alignas(64) C line[M];
                if(mode==1){
                    std::copy_n(dat+q*M,M,line);
                }else{
                    for(int i=0;i<M;i++){
                        const int l=idx[i];
                        if constexpr(K==2) line[i]=(buf[l]*u[i]+buf[L+l]*u[M+i])*scl;
                        else line[i]=(buf[l]*u[i]+buf[L+l]*u[M+i]+buf[2*L+l]*u[2*M+i])*scl;
                    }
                }
                if(mode==2){
                    std::copy_n(line,M,dat+q*M);
                }else{
                    for(int j=0;j<K;j++){
                        C *b=buf+j*L;
                        std::fill_n(b,L,C(0,0));
                        for(int i=0;i<M;i++)b[idx[i]]=line[i]*(scl*std::conj(u[j*M+i]));
                        fftwf_execute_dft(hy,b,b);
                        auto a=work+j*L*N+q;
                        for(int l=0;l<L;l++)a[l*N]=b[l]*std::conj(w[l]);
                    }
                }
            }
            if(mode!=2){
                #pragma omp for schedule(static,32)
                for(int l=0;l<L;l++){
                    if(bounds[l]==bounds[l+1])continue;
                    for(int j=0;j<K;j++){
                        C *b=work+(j*L+l)*N;
                        fftwf_execute_dft(hx,b,b);
                        for(int p=bounds[l];p<bounds[l+1];p++)
                            out[j*P+p]+=b[ix[p]]*std::conj(s[p]*ramp[ix[p]]);
                    }
                }
            }
        }
    }
}
