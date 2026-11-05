// GPU-free independent check of the two-pass interval and cutoff proof.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
struct V { std::array<float,128> x; std::array<int8_t,128> q; float scale,norm,qnorm,err,amax; };
static V quant(std::array<float,128> x) {
    V v{}; v.x=x;
    for (float f:x) v.amax=std::max(v.amax,std::abs(f));
    int ex=0; std::frexp(v.amax,&ex); const bool normal=std::isfinite(v.amax) && (!v.amax || (ex>=-24 && ex<=24));
    v.scale=normal && v.amax>0 ? std::ldexp(1.f,ex-7) : 1.f;
    double n2=0,qn2=0,er2=0;
    for (int j=0;j<128;++j) {
        const int q=normal ? std::max(-127,std::min(127,(int)std::rint(x[j]/v.scale))) : 0;
        v.q[j]=(int8_t)q; const double xv=x[j], qv=(double)q*v.scale, er=xv-qv;
        n2+=xv*xv; qn2+=qv*qv; er2+=er*er;
    }
    v.norm=(float)(std::sqrt(n2)*1.001+1e-30); v.qnorm=(float)(std::sqrt(qn2)*1.001+1e-30);
    v.err=normal?(float)(std::sqrt(er2)*1.001+1e-30):INFINITY; return v;
}
struct Score { float exact,approx,eps; };
static Score score(const std::array<V,4>& q,const V& k) {
    float exact=0,approx=0; double er=0;
    for (int h=0;h<4;++h) {
        int idot=0; float f=0;
        for (int j=0;j<128;++j) { idot+=(int)q[h].q[j]*k.q[j]; f=std::fma(q[h].x[j],k.x[j],f); }
        const float a=(q[h].scale*k.scale)*(float)idot;
        exact+=f>0?f:0; approx+=a>0?a:0;
        er+=(double)q[h].err*k.norm+(double)k.err*q[h].qnorm+0x1p-14*(double)q[h].norm*k.norm+1e-25;
    }
    return {exact,approx,std::isfinite(er)?(float)(er*1.001+1e-25):INFINITY};
}
static std::vector<int> selected(const std::vector<float>& s,int width) {
    std::vector<int> ids((s.size()-1)*4+3); std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b) { return s[a/4]>s[b/4]; });
    ids.resize(width); std::sort(ids.begin(),ids.end()); return ids;
}
int main() {
    std::mt19937 rng(711); std::normal_distribution<float> nd;
    auto vec=[&](int ex) { std::array<float,128>x; for(float& f:x)f=std::ldexp(nd(rng),ex); return quant(x); };
    double ratio=0; size_t checked=0;
    for (int i=0;i<20000;++i) {
        const int ex=(i%39)-19; std::array<V,4> q{vec(ex),vec(ex),vec(ex),vec(ex)}; V k=vec(-ex);
        if (i%4==0) { // max value rounds to +128/-128 before the int8 clamp
            auto x=k.x; x[0]=std::nextafter(std::ldexp(1.f,-ex+3),0.f); x[1]=-x[0]; k=quant(x);
        }
        const auto s=score(q,k); const double d=std::abs((double)s.exact-s.approx);
        if (d>s.eps) { std::fprintf(stderr,"FAIL interval i=%d diff=%.9g eps=%.9g\n",i,d,s.eps); return 1; }
        if (std::isfinite(s.eps)) ratio=std::max(ratio,d/s.eps); ++checked;
    }
    size_t refined=0,total=0;
    for (int run=0;run<64;++run) {
        std::array<V,4> q{vec(0),vec(0),vec(0),vec(0)};
        std::vector<float> ref(257),approx(257),eps(257); V tied=vec(0);
        for (int b=0;b<256;++b) {
            const auto s=score(q,run%4==0?tied:vec(run%3==0?-28:0));
            ref[b]=s.exact; approx[b]=s.approx; eps[b]=s.eps;
        }
        // The real partial tail is scored exactly; three cells, with its bonus.
        ref.back()=approx.back()=1e9f; eps.back()=0;
        const int width=17+(run*29)%800;
        auto all=selected(approx,(int)((approx.size()-1)*4+3));
        // kth weighted cell value; tie order is immaterial to this bound.
        std::vector<float> values;
        for(size_t b=0;b<approx.size();++b)for(int c=0;c<(b+1==approx.size()?3:4);++c)values.push_back(approx[b]);
        std::sort(values.begin(),values.end(),std::greater<float>()); const float t=values[width-1];
        const float e=*std::max_element(eps.begin(),eps.end());
        auto mixed=approx;
        for(size_t b=0;b+1<mixed.size();++b) {
            if (!std::isfinite(e) || !((double)approx[b]-eps[b]>(double)t+e || (double)approx[b]+eps[b]<(double)t-e)) { mixed[b]=ref[b]; ++refined; }
            ++total;
        }
        if(selected(ref,width)!=selected(mixed,width)) { std::fprintf(stderr,"FAIL weighted cutoff run=%d\n",run); return 1; }
    }
    std::printf("PASS %zu power-of-two int8 intervals (incl +/-128 clamp), max observed error/bound %.6f; 64 weighted cutoff/tie/fallback queries, refined %zu/%zu\n",checked,ratio,refined,total);
}
