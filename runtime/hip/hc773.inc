// Warmind 1214 modified HIP implementation. See README.md and LICENSE.
#include <filesystem>
#include "strix/ds41_dense_geometry.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/hip_check.hpp"
#include "core/f16_dense_q8a8.hpp"  // FAST lever ds41-dense-f16-v1 (shared policy dense-q8a8-f16-v1)
#include "core/hc_core.hpp"         // shared HIP hyper-connection core (bound below at hc_spec)
#include "ds41_dense_adapter.hpp"  // shared tiled core route (STRIX_DS41_PF_CORE=1)
#include "strix/env_flags.hpp"
#include "strix/hip_argmax_core.hpp"
#include "strix/ds41_prefill_tuning.hpp"
#include "strix/ds41_fast_profile.hpp"
#include "strix/ds41_prefill_precision.hpp"
#include "strix/hip_ds41_layer.hpp"
#include "strix/hip_ds41_prefill.hpp"
#include "strix/ds41_exact_flags.hpp"
#include "strix/dist/staged_ready_hip.hpp"
#include "strix/hip_ds41_f16_rows.hpp"
#include "strix/hip_ds41_rn_table.hpp"
#include "strix/hip_ds41_rn_wide.hpp"
#include "strix/hip_ds41_f8_rows_fast.hpp"

#include "strix/ds41_attention.hpp"  // q_b's RoPE image (enqueue_q_b_rope_image): RopeRow, rope_pair
#include "strix/hip_ds41_formats.hpp"
#include "engram/hip/inject_kernel.hpp"  // shared Engram injection kernel (folded form)
#include "ops/glu/glu_device.hpp"
#include "ops/a8/a8_group_device.hpp"  // a8g32-v1 group scale / code (shared device steps)
#include "ops/rope/rope_device.hpp"      // shared RoPE op (enqueue_rope binds Round::none)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "strix/levers.hpp"

#include <array>
#include <type_traits>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "strix/lever_cache.hpp"

// Pointers that never alias are declared __restrict__ (kernel parameters, or the parameters of the
// force-inlined bodies of the view kernels, since restrict on struct members is not used by the
// compiler): without it the loads of a later pass cannot move above the stores of an earlier one and
// small kernels serialise on load -> wait -> store round trips.

namespace strix::ds41 {
namespace {

constexpr unsigned wave = 32;
constexpr unsigned max_rows = 8;

__device__ inline float butterfly(float v) {
    for (int d = 16; d; d >>= 1) v = v + __shfl_xor(v, d, wave);
    return v;
}

// ---- hyper-connections: the shared HIP core (src/core/hc_core.hpp) at this model's Spec --------------------------
namespace hcc = strix::core::hc;
// mHC of this model: 4 copies, Sinkhorn comb, F16 fn, FP32 streams, post = 2 * sigmoid (no post eps). hidden, the
// Sinkhorn iterations and the eps values are runtime arguments (HcMixView / HcSiteView).
constexpr strix::hc::Spec hc_spec{.streams = hc_copies, .hidden = 0, .site = strix::hc::Site::sublayer,
                                  .comb = strix::hc::Comb::sinkhorn, .sinkhorn_iters = 0, .fn = strix::hc::FnType::f16,
                                  .store = strix::hc::Store::f32, .post_magnitude = 2.0F};
static_assert(hc_spec.mix_rows() == hc_mix_count && sizeof(HcMix) == sizeof(hcc::MixRow<hc_spec>) && hc_spec.post_eps == 0.0F);
constexpr unsigned chunk = dot_chunk;    // elements per wave chunk of the long dots
constexpr unsigned chunk_k = chunk / 32; // values per lane in a chunk
constexpr unsigned mix_waves = hc_mix_count + 1;
static_assert(chunk == hcc::chunk && mix_waves == hcc::mix_waves<hc_spec> && wave == hcc::wave);

// The sublayer input an expansion reads (HcSiteView::sub_low / sub_high): hcc::SubSum, the canonical rank sum
// (p[i] + low[i]) + high[i] read in place, the expression and order of canonical_sum_kernel.
using HcSub = hcc::SubSum;
using HcCanonicalSub = hcc::CanonicalSubSum;
// Incumbent stored-input site kernels keep constant-null terms; canonical-input non-collapse
// sites use a separate compile-time input policy, avoiding a per-element runtime branch.
__host__ __device__ inline HcSub hc_sub(const HcSiteView& v) { return HcSub{v.sub, v.sub_low, v.sub_high}; }
__host__ __device__ inline HcSub hc_sub_stored(const HcSiteView& v) { return HcSub{v.sub, nullptr, nullptr}; }
template <bool Terms> __host__ __device__ inline auto hc_site_sub(const HcSiteView& v) {
    if constexpr (Terms) return HcCanonicalSub{v.sub, v.sub_low, v.sub_high};
    else return hc_sub_stored(v);
}

// All copies of element i of row r: expanded (sub not null) or read from the stored stream.
__device__ __forceinline__ void site_copies(auto sub, const float* __restrict__ residual,
                                            const HcMix* __restrict__ em, const float* __restrict__ stream, unsigned r, unsigned i,
                                            unsigned hidden, float* e) {
    const std::size_t row = static_cast<std::size_t>(r) * hc_copies * hidden;
    if (!sub) {
#pragma unroll
        for (unsigned k = 0; k < hc_copies; ++k) e[k] = stream[row + k * hidden + i];
        return;
    }
#pragma unroll
    for (unsigned k = 0; k < hc_copies; ++k) e[k] = hcc::copy_value<hc_spec>(sub, residual, em, r, k, i, hidden);
}

// A8 of one 32-value group held one value per lane (quantize_a8 bitwise): the order-free maximum of
// |y| (NaN ignored, from 0), delta = amax / 127 (1 for a zero or tiny group), code = rint(y / delta)
// clamped to +-127 in quantize_a8's max/min form, and the exact integer sum.
__device__ inline void a8_group(float y, unsigned l, std::int8_t* code, float* delta, std::int32_t* sum) {
    float amax = fmaxf(0.0F, fabsf(y));
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, wave));
    const auto scale = strix::ops::a8::group_scale(amax);
    const float dl = scale.delta;
    // the clamp stays in the select form: the min/max form of code_of schedules this kernel differently (same value for every input)
    float rounded = scale.tiny ? 0.0F : __builtin_rintf(y / dl);
    rounded = -127.0F < rounded ? rounded : -127.0F;  // std::max(-127, rounded)
    rounded = rounded < 127.0F ? rounded : 127.0F;    // std::min(127, .)
    const int c = static_cast<int>(rounded);
    int s = c;
    for (int d = 16; d; d >>= 1) s = s + __shfl_xor(s, d, wave);
    *code = static_cast<std::int8_t>(c);
    if (l == 0) { *delta = dl; *sum = s; }
}

// ---- RMSNorm ----------------------------------------------------------------------------------------
// One block per row, one wave per chunk; every value is read before the barrier and written after it, so
// x == out (in place) is allowed: x and out are not restrict here.
__device__ __forceinline__ float norm_input(const float* x, unsigned x_stride, const float* __restrict__ hc_stream, unsigned n,
                                            unsigned r, unsigned i, const float* pre) {
    if (!hc_stream) return x[static_cast<std::size_t>(r) * x_stride + i];
    const float* s = hc_stream + static_cast<std::size_t>(r) * hc_copies * n + i;
    float v = 0.0F;
#pragma unroll
    for (unsigned j = 0; j < hc_copies; ++j) v = v + pre[j] * s[static_cast<std::size_t>(j) * n];
    return v;
}
// Normalised value i of row r: weight * (x * rr), then the optional RoPE of the tail (pairs on adjacent
// lanes), stored to out and/or quantised (the group of 32 is the wave).
__device__ __forceinline__ void norm_emit_weight(const NormView& v, float* out, std::int8_t* __restrict__ codes, float* __restrict__ deltas,
                                                 std::int32_t* __restrict__ sums, unsigned r, unsigned i, unsigned group, float x, float rr,
                                                 float weight) {
    const unsigned l = threadIdx.x % wave;
    float y = weight * (x * rr);
    if (v.pairs) {
        const float partner = __shfl_xor(y, 1, wave);
        if (i >= v.rope_offset && i < v.rope_offset + 2U * v.pairs) {
            const std::size_t pos = static_cast<std::size_t>(v.positions[r]) * v.pairs;
            const unsigned j = i - v.rope_offset, p = j / 2U;
            const float cs = v.rope_cos[pos + p], sn = v.rope_sin[pos + p];
            y = (j & 1U) ? partner * sn + y * cs : y * cs - partner * sn;
        }
    }
    if (out) out[static_cast<std::size_t>(r) * v.out_stride + i] = y;
    if (v.f16) v.f16[static_cast<std::size_t>(r) * v.f16_stride + i] = __half_as_ushort(__float2half_rn(y));
    if (codes) {
        const std::size_t g = static_cast<std::size_t>(r) * (v.a8_stride / 32U) + group;
        a8_group(y, l, codes + static_cast<std::size_t>(r) * v.a8_stride + i, deltas + g, sums + g);
    }
}
__device__ __forceinline__ void norm_emit(const NormView& v, float* out, std::int8_t* __restrict__ codes, float* __restrict__ deltas,
                                          std::int32_t* __restrict__ sums, unsigned r, unsigned i, unsigned group, float x, float rr) {
    norm_emit_weight(v, out, codes, deltas, sums, r, i, group, x, rr, v.weight[i]);
}
__device__ __forceinline__ void collapse_pre(const HcMix* __restrict__ mixes, unsigned r, float* pre) {
#pragma unroll
    for (unsigned j = 0; j < hc_copies; ++j) pre[j] = mixes ? mixes[r].pre[j] : (j == 0 ? 1.0F : 0.0F);
}

constexpr unsigned long long site_row_sel(unsigned kk) {
    unsigned long long s = 0;
    for (unsigned i = 0; i < 16; ++i) s |= static_cast<unsigned long long>((i & 12U) | kk) << (4U * i);
    return s;
}
constexpr unsigned long long site_col_sel(unsigned jj) {
    unsigned long long s = 0;
    for (unsigned i = 0; i < 16; ++i) s |= static_cast<unsigned long long>(jj * 4U + (i & 3U)) << (4U * i);
    return s;
}
template <unsigned long long S> __device__ __forceinline__ float site_lane16(float x) {
    const unsigned b = __builtin_bit_cast(unsigned, x);
    return __builtin_bit_cast(float, STRIX_HIP_PERMLANE16(b, b, static_cast<unsigned>(S), static_cast<unsigned>(S >> 32U), false, false));
}
template <unsigned K> __device__ __forceinline__ float site_row_at(float x) { return site_lane16<site_row_sel(K)>(x); }
template <unsigned J> __device__ __forceinline__ float site_col_at(float x) { return site_lane16<site_col_sel(J)>(x); }

// mix_final_wave with batched partial loads and permlane16 gathers: the same operations in the same order.
// The whole wave runs it.
__device__ __forceinline__ void mix_final_fast_wave(const float* __restrict__ partial, const float* __restrict__ base,
                                                    const float* __restrict__ scale, unsigned n, unsigned chunks, unsigned iters,
                                                    float hc_eps, float norm_eps, HcMix* __restrict__ out, unsigned r) {
    const unsigned t = threadIdx.x % wave;
    float d = 0.0F;
    if (t < mix_waves) {
        const float* p = partial + (static_cast<std::size_t>(r) * mix_waves + t) * chunks;
        constexpr unsigned batch = 32;
        unsigned c = 0;
        for (; c + batch <= chunks; c += batch) {
            float q[batch];
#pragma unroll
            for (unsigned u = 0; u < batch; ++u) q[u] = p[c + u];
#pragma unroll
            for (unsigned u = 0; u < batch; ++u) d = d + q[u];
        }
        for (; c < chunks; ++c) d = d + p[c];
    }
    constexpr unsigned h = hc_copies;
    const float rr = declared_rsqrt(__shfl(d, static_cast<int>(hc_mix_count), wave) / static_cast<float>(n) + norm_eps);
    const unsigned e = t & 15U;
    HcMix& o = out[r];
    if (t < h) o.pre[t] = declared_sigmoid((d * rr) * scale[0] + base[t]) + hc_eps;
    else if (t < 2 * h) o.post[t - h] = 2.0F * declared_sigmoid((d * rr) * scale[1] + base[t]);
    float v = (__shfl(d, static_cast<int>(2 * h + e), wave) * rr) * scale[2] + base[2 * h + e];
    float mx = site_row_at<0>(v);
    {
        float y = site_row_at<1>(v);
        mx = y > mx ? y : mx;
        y = site_row_at<2>(v);
        mx = y > mx ? y : mx;
        y = site_row_at<3>(v);
        mx = y > mx ? y : mx;
    }
    v = declared_exp(v - mx);
    auto row_sum = [](float x) {
        float s = 0.0F;
        s = s + site_row_at<0>(x);
        s = s + site_row_at<1>(x);
        s = s + site_row_at<2>(x);
        s = s + site_row_at<3>(x);
        return s;
    };
    auto col_sum = [](float x) {
        float s = 0.0F;
        s = s + site_col_at<0>(x);
        s = s + site_col_at<1>(x);
        s = s + site_col_at<2>(x);
        s = s + site_col_at<3>(x);
        return s;
    };
    v = v / row_sum(v) + hc_eps;
    for (unsigned it = 0; it < iters; ++it) {
        if (it) v = v / (row_sum(v) + hc_eps);
        v = v / (col_sum(v) + hc_eps);
    }
    if (t < 16) o.comb[t] = v;
}


__global__ __launch_bounds__(32) void mix419(const float* partial,const float* base,const float* scale,unsigned n,unsigned chunks,unsigned iters,float eps,float norm,HcMix* out){
 mix_final_fast_wave(partial,base,scale,n,chunks,iters,eps,norm,out,blockIdx.x);
}
void direct419(HcMixView v){
 hipLaunchKernelGGL((hcc::mix_partial_kernel<hc_spec>),dim3(32,(v.rows+hcc::mix_tile-1)/hcc::mix_tile),dim3(800),0,0,v.stream,v.fn,v.hidden,v.rows,32,v.partial);
 mix419<<<v.rows,32>>>(v.partial,v.base,v.scale,20480,32,v.iters,v.hc_eps,v.norm_eps,v.out);
}
}}
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
__device__ __forceinline__ float fp8_scale(unsigned e){return __uint_as_float((e-9U)<<23U);}
__global__ void flags287(const unsigned char* w,const unsigned char* ex,unsigned width,unsigned char* dst,unsigned* bad){
    __shared__ unsigned bits;
    const unsigned t=threadIdx.x,r=blockIdx.x/(width/32),c=blockIdx.x%(width/32);
    if(t==0)bits=0;
    __syncthreads();
    unsigned flags=0;
    for(unsigned i=t;i<1024;i+=256){
        const unsigned code=w[(32*r+i/32)*width+32*c+(i%32)]&127U;
        unsigned e=code>>3, m=code&7U;
        unsigned n=e?((8U+m)<<(e-1)):m;
        if(n&7U)flags|=1U<<(4+2*(i/512)+((i/16)&1));
    }
    if(flags)atomicOr(&bits,flags);
    __syncthreads();
    if(t==0){
        unsigned e=ex[blockIdx.x];
        if(e<108 || e>123)atomicOr(bad,1U);
        dst[blockIdx.x]=static_cast<unsigned char>(bits|(e-108));
    }
}
__global__ void planes297(const unsigned char* weights,unsigned width,unsigned char* dst,unsigned* bad){
    unsigned t=threadIdx.x, tile=blockIdx.x/(width/32), g=blockIdx.x%(width/32);
    #pragma unroll
    for(unsigned i=t;i<512;i+=256){
        unsigned raw=weights[(tile*16+i/32)*width+32*g+i%32], code=raw&127;
        unsigned exp=code>>3, mant=code&7;
        int n=exp?((8+mant)<<(exp-1)):mant;
        if(raw&128)n=-n;
        if(code==127 || (n>>3)<-32768 || (n>>3)>32767)atomicOr(bad,2U);
        unsigned off=blockIdx.x*1536+((i/16)&1)*256+(i/32)*16+i%16;
        dst[off]=(n>>3)&255;
        dst[off+512]=(n>>11)&255;
        dst[off+1024]=n&7;
    }
}
template<unsigned E,unsigned Variant,unsigned Mode>
__global__ void packed773(Q8A8View v,unsigned rb,unsigned ob,unsigned shift) {
    __shared__ float sh[8][2*E][32];
    unsigned l=threadIdx.x%32, w=threadIdx.x/32, h=l/16, col=l%16;
    unsigned tile=blockIdx.z*ob+(blockIdx.x>>shift);
    unsigned o=tile*16+col, base=(blockIdx.y*rb+(blockIdx.x&(rb-1)))*(4*E);
    unsigned ar=base+col, groups=v.width/32, full=Mode==1?1280:Mode==2?8192:4096;
    unsigned off=Mode==4096?(tile/64)*4096:0;
    float sum[4][2*E]={};
#pragma unroll 1
    for(unsigned s=0;s<groups;s+=32){
#pragma unroll 8
        for(unsigned j=0;j<4;++j){
            unsigned g=s+w+8*j;
            if(g>=groups)continue;
            unsigned ro=v.first+o;
            unsigned raw=v.scales[(ro/32)*(Mode/32)+v.k_offset/32+g];
            float scale=fp8_scale((raw&15U)+108U);
            const unsigned flags=(raw>>(4U+2U*(tile&1U)))&3U;
            auto ptr=reinterpret_cast<const v4i*>(v.weight)+(tile*(Mode/32)+v.k_offset/32+g)*96+col;
            unsigned xr=ar;
            auto x=reinterpret_cast<const v4i*>(v.codes+size_t(xr)*v.x_stride+off+32*g);
            float dl=v.deltas[(size_t(xr)*v.x_stride+off)/32+g];
            auto x2=x+v.x_stride;
            float dl2=v.deltas[(size_t(xr+16)*v.x_stride+off)/32+g];
            v8i p{},q{},z{},p2{},q2{},z2{};
#pragma unroll
            for(unsigned b=0;b<2;++b){
                auto a=ptr[16*b],m=ptr[32+16*b];
                p=STRIX_HIP_WMMA_IU8(true,x[b],false,a,p,false);
                q=STRIX_HIP_WMMA_IU8(true,x[b],true,m,q,false);

                p2=STRIX_HIP_WMMA_IU8(true,x2[b],false,a,p2,false);
                q2=STRIX_HIP_WMMA_IU8(true,x2[b],true,m,q2,false);
                if(Variant==1 ? (flags & (1U<<b)) : flags){
                    auto t=ptr[64+16*b];
                    z=STRIX_HIP_WMMA_IU8(true,x[b],true,t,z,false);
                    z2=STRIX_HIP_WMMA_IU8(true,x2[b],true,t,z2,false);
                }
            }
#pragma unroll
            for(unsigned e=0;e<E;++e){
                int dot=8*(p[e]+256*q[e])+z[e];
                sum[j][e]+=float(dot)*(scale*__shfl(dl,int(2*e+h),32));
                int dot2=8*(p2[e]+256*q2[e])+z2[e];
                sum[j][e+E]+=float(dot2)*(scale*__shfl(dl2,int(2*e+h),32));
            }
        }
    }
#pragma unroll
    for(unsigned e=0;e<2*E;++e){
        sh[w][e][l]=(sum[0][e]+sum[2][e])+(sum[1][e]+sum[3][e]);
    }
    __syncthreads();
    for(unsigned e=w;e<2*E;e+=8){
        unsigned r=base+2*e+h;
        if(r<v.rows){
            float f=((sh[0][e][l]+sh[4][e][l])+(sh[2][e][l]+sh[6][e][l]))+
                    ((sh[1][e][l]+sh[5][e][l])+(sh[3][e][l]+sh[7][e][l]));
            auto dst=v.out+size_t(r)*v.out_stride+o;
            *dst=v.accumulate?*dst+f:f;
        }
    }
}
