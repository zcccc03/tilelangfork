#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void l1_block_gemm_kernel(__gm__ float4_e2m1x2_t* a, __gm__ float4_e2m1x2_t* b, __gm__ float* c, __gm__ uint16_t* sa, __gm__ uint16_t* sb) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *z = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(32), 0);
  asc_copy_gm2l1_nd2nz((__cbuf__ int8_t*)(((__cbuf__ float4_e2m1x2_t*)buf_dyn_l1 + 8192)), (__gm__ int8_t*)((&(((__gm__ float4_e2m1x2_t*)a)[0]))), 128, static_cast<asc_load_l2_cache_mode>(0), 32, 128, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(4), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ uint16_t*)buf_dyn_l1 + 6144), (&(sb[0])), 128, static_cast<asc_load_l2_cache_mode>(0), 4, 64, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
  asc_copy_gm2l1_nd2nz((__cbuf__ int8_t*)(((__cbuf__ float4_e2m1x2_t*)buf_dyn_l1)), (__gm__ int8_t*)((&(((__gm__ float4_e2m1x2_t*)b)[0]))), 128, static_cast<asc_load_l2_cache_mode>(0), 64, 128, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(4), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ uint16_t*)buf_dyn_l1 + 6400), (&(sa[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 4, 32, 0, 0);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  ascend_blockscaled_gemm_l1<32, 256, 64, 256, true, 4, float4_e2m1x2_t, uint16_t, float>(((__cc__ float*)z), ((__cbuf__ float4_e2m1x2_t*)buf_dyn_l1 + 8192), ((__cbuf__ float4_e2m1x2_t*)buf_dyn_l1), (__cbuf__ uint16_t*)(((__cbuf__ uint16_t*)buf_dyn_l1 + 6400)), (__cbuf__ uint16_t*)(((__cbuf__ uint16_t*)buf_dyn_l1 + 6144)), (bool)1, 0, 0, 0);
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(c[0])), ((__cc__ float*)z), 64, 32, 64, 32, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}

