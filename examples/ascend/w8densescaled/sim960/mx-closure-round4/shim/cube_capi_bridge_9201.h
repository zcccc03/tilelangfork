/* Pre-included (-include) bridge for compiling tilelang's dav-9201 Ascend codegen with the
 * CANN 9.2.0-A6 toolkit (the one that ships the Ascend 960 simulator).
 *
 * tilelang's generated Cube code uses 4 C-API pieces that exist in CANN 9.3.0 but not in 9.2.0-A6.
 * Every body below is copied verbatim from CANN 9.3.0-weekly's own implementation
 * (asc/impl/c_api/reg_base_impl/cube_datamove_intf_impl.h and c_api/defs/enum.h); the only change is
 * calling the compiler builtins with 9.2.0-A6's native argument convention
 * (copy_gm_to_cbuf_multi_nd2nz has one extra trailing `false` in 9.2.0-A6, as used by its own wrappers).
 * Nothing here changes arithmetic or data layout: the GEMM instructions are untouched.
 * Compiled only for __NPU_ARCH__ 9201/9202; guarded so a CANN that already defines these wins. */
#ifndef TL_SIMSHIM_CUBE_CAPI_BRIDGE_H
#define TL_SIMSHIM_CUBE_CAPI_BRIDGE_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)

/* Pull the 9.2.0-A6 C-API in the same way tl_templates/ascend/common.h does (asc_simd.h first,
 * before acl/acl.h): provides the existing overloads, the l2-cache-mode enums and ASC_IS_AIC. */
#include "c_api/asc_simd.h"

#ifndef ASC_UNIT_FLAG_MODE_TL_BRIDGE
#define ASC_UNIT_FLAG_MODE_TL_BRIDGE
enum class asc_unit_flag_mode : uint8_t { DISABLE = 0, ENABLE_KEEP = 2, ENABLE_UPDATE = 3 };
enum class asc_relu_pre_mode : uint8_t { NONE = 0, NORMAL = 1, SCALAR = 2, VECTOR = 3 };
using asc_quant_mode = QuantMode_t;
#endif

#ifndef QUANT_POST_DEFAULT
constexpr uint64_t QUANT_POST_DEFAULT = 0;
constexpr uint8_t RELU_POST_DEFAULT = 0;
constexpr bool CLIP_RELU_POST_DEFAULT = false;
constexpr uint8_t ELTWISE_OP_DEFAULT = 0;
#endif

#ifndef ASC_L0C_COPY_NZ_PARA_DST_SHIFT
#define ASC_L0C_COPY_NZ_PARA_DST_SHIFT 32
#define ASC_L0C_COPY_NZ_PARA_SRC_SHIFT 16
#endif

#ifndef TL_SIMSHIM_ASC_SET_L0C_COPY_NZ_PARA
#define TL_SIMSHIM_ASC_SET_L0C_COPY_NZ_PARA
__aicore__ inline void asc_set_l0c_copy_nz_para(
    uint16_t matrix_num, uint16_t src_nz_matrix_stride, uint32_t dst_matrix_stride)
{
    if ASC_IS_AIC {
        uint64_t config = (static_cast<uint64_t>(dst_matrix_stride) << ASC_L0C_COPY_NZ_PARA_DST_SHIFT) |
                          (static_cast<uint64_t>(src_nz_matrix_stride) << ASC_L0C_COPY_NZ_PARA_SRC_SHIFT) | matrix_num;
        set_loop3_para(config);
    }
}
#endif

#ifndef TL_SIMSHIM_ASC_SET_GM2L1_NZ_PARA4
#define TL_SIMSHIM_ASC_SET_GM2L1_NZ_PARA4
__aicore__ inline void asc_set_gm2l1_nz_para(
    uint16_t matrix_num, uint16_t dst_nz_n_stride, uint16_t dst_nz_c0_stride, uint16_t dst_nz_matrix_stride)
{
    if ASC_IS_AIC {
        uint64_t config = (static_cast<uint64_t>(dst_nz_matrix_stride) << 48) |
                          (static_cast<uint64_t>(dst_nz_c0_stride) << 32) |
                          (static_cast<uint64_t>(dst_nz_n_stride) << 16) | static_cast<uint64_t>(matrix_num);
        set_mte2_nz_para(config);
    }
}
#endif

#ifndef TL_SIMSHIM_ASC_COPY_GM2L1_ND2NZ8
#define TL_SIMSHIM_ASC_COPY_GM2L1_ND2NZ8
template <typename D, typename S>
__aicore__ inline void asc_copy_gm2l1_nd2nz(__cbuf__ D* dst, __gm__ S* src, uint64_t src_d_value,
                                            asc_load_l2_cache_mode l2_cache_mode, uint16_t n_value, uint32_t d_value,
                                            uint64_t src_nd_matrix_stride, bool enable_small_c0)
{
    if ASC_IS_AIC {
        copy_gm_to_cbuf_multi_nd2nz(dst, src, 0, src_d_value, static_cast<uint8_t>(l2_cache_mode), n_value, d_value,
                                    src_nd_matrix_stride, enable_small_c0, false);
    }
}
#endif

#ifndef TL_SIMSHIM_ASC_COPY_L0C2GM14
#define TL_SIMSHIM_ASC_COPY_L0C2GM14
template <typename D>
__aicore__ inline void asc_copy_l0c2gm(__gm__ D* dst, __cc__ float* src, uint16_t n_size, uint16_t m_size,
                                       uint32_t dst_stride, uint16_t src_stride, asc_store_l2_cache_mode l2_cache_mode,
                                       asc_unit_flag_mode unit_flag_mode, asc_quant_mode quant_pre_mode,
                                       asc_relu_pre_mode relu_pre_mode, bool enable_channel_split, bool enable_nz2nd,
                                       bool enable_nz2dn, bool enable_clip_relu_pre)
{
    if ASC_IS_AIC {
        copy_matrix_cc_to_gm(dst, src, 0, n_size, m_size, dst_stride, src_stride, static_cast<uint8_t>(l2_cache_mode),
                             false, enable_clip_relu_pre, static_cast<uint8_t>(unit_flag_mode),
                             static_cast<QuantMode_t>(quant_pre_mode), static_cast<uint8_t>(relu_pre_mode),
                             enable_channel_split, enable_nz2nd, static_cast<QuantMode_post>(QUANT_POST_DEFAULT),
                             RELU_POST_DEFAULT, CLIP_RELU_POST_DEFAULT, false, ELTWISE_OP_DEFAULT, false, false, false,
                             false, false, enable_nz2dn);
    }
}
#endif

#endif /* 9201 / 9202 */
#endif /* TL_SIMSHIM_CUBE_CAPI_BRIDGE_H */
