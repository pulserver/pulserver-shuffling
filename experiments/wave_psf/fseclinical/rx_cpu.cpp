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
#ifndef WAVE_NZ
#define WAVE_NZ 176
#endif
#ifndef WAVE_NY
#define WAVE_NY 256
#endif
constexpr int L=WAVE_NZ*WAVE_NY;
extern "C" int rx_ny(){return WAVE_NY;}
extern "C" int rx_nz(){return WAVE_NZ;}
extern "C" int rx_compact(){return 1;}
extern "C" int rx_rank(){return K;}
#ifdef MPRAGE
#ifndef MPRAGE_LINES
#define MPRAGE_LINES 5632
#endif
#ifndef WAVE_NX
#define WAVE_NX 1200
#endif
constexpr int N=WAVE_NX,M=MPRAGE_LINES;
#else
constexpr int N=420,M=9216;
#endif
extern "C" int rx_readout(){return N;}
extern "C" int rx_lines(){return M;}
constexpr float scl=1.0/std::sqrt(double(L)*N);
static void *fx,*hx,*fy,*hy;
extern "C" void init_rx(){
    alignas(64) C a[L]{};
    // The full 256 x 256 FFT is repeated thousands of times. Plan on a
    // throwaway array before the first solve. Other fixtures keep ESTIMATE.
#ifdef WAVE_MEASURE
    constexpr unsigned plan_flags=0;
#else
    constexpr unsigned plan_flags=64;
#endif
    fx=fftwf_plan_dft_1d(N,a,a,-1,plan_flags);
    hx=fftwf_plan_dft_1d(N,a,a,1,plan_flags);
    fy=fftwf_plan_dft_2d(WAVE_NZ,WAVE_NY,a,a,-1,plan_flags);
    hy=fftwf_plan_dft_2d(WAVE_NZ,WAVE_NY,a,a,1,plan_flags);
}
// 0 normal, 1 adjoint, 2 forward, 3 Fourier-mode normal. v and out are compact arrays on the support.
extern "C" void rx(int mode,int nc,int threads,const int *bounds,const int *ix,const int *idx,
                   const C* u,const C* ramp,const C* wave,const C* maps,
                   const C* v, C* data,C* out, C* work){
    const int P=bounds[L];

    // Store only nonempty readout rows. The phase FFT still spans the full encoded FOV.
    std::vector<int> active;
    for(int l=0;l<L;l++) if(bounds[l]<bounds[l+1]) active.push_back(l);
    const int A=active.size();
    constexpr int tile=16;
    #pragma omp parallel num_threads(threads)
    {
        alignas(64) C buf[K*L], block[tile*N];
        for(int coil=0;coil<nc;coil++){
            auto s=maps+size_t(coil)*P;
            auto dat=data+size_t(coil)*M*N;
            if(mode!=1){
                #pragma omp for schedule(static)
                for(int start=0;start<A;start+=tile){
                    const int count=std::min(tile,A-start);
                    for(int j=0;j<K;j++){
                        for(int r=0;r<count;r++){
                            const int l=active[start+r];
                            C *b=block+r*N;
                            std::fill_n(b,N,C(0,0));
                            for(int p=bounds[l];p<bounds[l+1];p++)
                                b[ix[p]]=v[j*P+p]*s[p]*ramp[ix[p]];
                            fftwf_execute_dft(fx,b,b);
                        }
                        auto a=work+j*A*N+start;
                        for(int q=0;q<N;q++)for(int r=0;r<count;r++)
                            a[q*A+r]=block[r*N+q];
                    }
                }
            }
            #pragma omp for schedule(static)
            for(int q=0;q<N;q++){
                const C *w=wave+q*L;
                if(mode!=1){
                    for(int j=0;j<K;j++){
                        C *b=buf+j*L;
                        auto a=work+(j*N+q)*A;
                        std::fill_n(b,L,C(0,0));
                        for(int r=0;r<A;r++)b[active[r]]=w[active[r]]*a[r];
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
                        auto a=work+(j*N+q)*A;
                        for(int r=0;r<A;r++)a[r]=b[active[r]]*std::conj(w[active[r]])*(scl*scl);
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
                        auto a=work+(j*N+q)*A;
                        for(int r=0;r<A;r++)a[r]=b[active[r]]*std::conj(w[active[r]]);
                    }
                }
            }
            if(mode!=2){
                #pragma omp for schedule(static)
                for(int start=0;start<A;start+=tile){
                    const int count=std::min(tile,A-start);
                    for(int j=0;j<K;j++){
                        auto a=work+j*A*N+start;
                        for(int q=0;q<N;q++)for(int r=0;r<count;r++)
                            block[r*N+q]=a[q*A+r];
                        for(int r=0;r<count;r++){
                            const int l=active[start+r];
                            C *b=block+r*N;
                            fftwf_execute_dft(hx,b,b);
                            for(int p=bounds[l];p<bounds[l+1];p++)
                                out[j*P+p]+=b[ix[p]]*std::conj(s[p]*ramp[ix[p]]);
                        }
                    }
                }
            }
        }
    }
}
