// tilelang target: {"kind":"c","tag":"","keys":["cpu"]}
#define TVM_EXPORTS
#include "tvm/runtime/base.h"
#include "tvm/runtime/c_backend_api.h"
#include "tvm/ffi/c_api.h"
#include <math.h>
#include <stdio.h>
#include <stdbool.h>
#if defined(_MSC_VER)
#define TL_ALIGN(N) __declspec(align(N))
#else
#define TL_ALIGN(N) __attribute__((aligned(N)))
#endif
#ifdef __OBJC__
#include "tvm/runtime/device_api.h"
#include "tvm/ffi/function.h"
#include <Metal/Metal.h>
#include <Foundation/Foundation.h>
#include <torch/mps.h>
#endif
void* __tvm_ffi__library_ctx = NULL;
static void* __tvm_set_device_packed = NULL;
static void* kernel_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_kernel(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_kernel(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[12];
  void* stack_ffi_any = stack;
  if (!((num_args == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel: num_args should be 4", (long long)(num_args), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel: args pointer is NULL");
    return -1;
  }
  int32_t gm_a_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((gm_a_handle_type_index == 0) || (gm_a_handle_type_index == 4)) || (gm_a_handle_type_index == 7)) || (64 <= gm_a_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input gm_a expected pointer or tensor handle");
    return -1;
  }
  int32_t gm_b_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((gm_b_handle_type_index == 0) || (gm_b_handle_type_index == 4)) || (gm_b_handle_type_index == 7)) || (64 <= gm_b_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input gm_b expected pointer or tensor handle");
    return -1;
  }
  int32_t gm_d_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((gm_d_handle_type_index == 0) || (gm_d_handle_type_index == 4)) || (gm_d_handle_type_index == 7)) || (64 <= gm_d_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input gm_d expected pointer or tensor handle");
    return -1;
  }
  int32_t grouped_layout_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((grouped_layout_handle_type_index == 0) || (grouped_layout_handle_type_index == 4)) || (grouped_layout_handle_type_index == 7)) || (64 <= grouped_layout_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input grouped_layout expected pointer or tensor handle");
    return -1;
  }
  void* gm_a_handle = ((gm_a_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* gm_b_handle = ((gm_b_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* gm_d_handle = ((gm_d_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* grouped_layout_handle = ((grouped_layout_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  bool kernel_gm_a_is_null = (gm_a_handle == NULL);
  if (!(!kernel_gm_a_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel.gm_a is expected to have non-NULL pointer");
    return -1;
  }
  bool kernel_gm_b_is_null = (gm_b_handle == NULL);
  if (!(!kernel_gm_b_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel.gm_b is expected to have non-NULL pointer");
    return -1;
  }
  bool kernel_gm_d_is_null = (gm_d_handle == NULL);
  if (!(!kernel_gm_d_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel.gm_d is expected to have non-NULL pointer");
    return -1;
  }
  bool kernel_grouped_layout_is_null = (grouped_layout_handle == NULL);
  if (!(!kernel_grouped_layout_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel.grouped_layout is expected to have non-NULL pointer");
    return -1;
  }
  void* kernel_gm_a_shape = (((DLTensor*)gm_a_handle)[0].shape);
  void* kernel_gm_b_shape = (((DLTensor*)gm_b_handle)[0].shape);
  void* kernel_gm_d_shape = (((DLTensor*)gm_d_handle)[0].shape);
  void* kernel_grouped_layout_shape = (((DLTensor*)grouped_layout_handle)[0].shape);
  if (!(((((DLTensor*)gm_a_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_a ndim mismatch, expected 2", (long long)((((DLTensor*)gm_a_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t shape_m = ((int32_t)((int64_t*)kernel_gm_a_shape)[0]);
  void* kernel_gm_a_strides = (((DLTensor*)gm_a_handle)[0].strides);
  int64_t condval;
  if ((kernel_gm_a_strides == NULL)) {
    condval = (int64_t)1;
  } else {
    condval = ((int64_t*)kernel_gm_a_strides)[0];
  }
  int64_t a_outer_stride = condval;
  int32_t dev_id = (((DLTensor*)gm_a_handle)[0].device.device_id);
  void* gm_a = (((DLTensor*)gm_a_handle)[0].data);
  if (!(((((DLTensor*)gm_b_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_b ndim mismatch, expected 3", (long long)((((DLTensor*)gm_b_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_groups requires at least one non-null buffer among: kernel.gm_b, kernel.grouped_layout");
    return -1;
  }
  int32_t num_groups = ((int32_t)((int64_t*)kernel_gm_b_shape)[0]);
  void* kernel_gm_b_strides = (((DLTensor*)gm_b_handle)[0].strides);
  int64_t condval_1;
  if ((kernel_gm_b_strides == NULL)) {
    condval_1 = (int64_t)1;
  } else {
    condval_1 = ((int64_t*)kernel_gm_b_strides)[1];
  }
  int64_t b_outer_stride = condval_1;
  int64_t condval_2;
  if ((kernel_gm_b_strides == NULL)) {
    condval_2 = (int64_t)1;
  } else {
    condval_2 = ((int64_t*)kernel_gm_b_strides)[0];
  }
  int64_t b_group_stride = condval_2;
  void* gm_b = (((DLTensor*)gm_b_handle)[0].data);
  if (!(((((DLTensor*)gm_d_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_d ndim mismatch, expected 2", (long long)((((DLTensor*)gm_d_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* kernel_gm_d_strides = (((DLTensor*)gm_d_handle)[0].strides);
  int64_t condval_3;
  if ((kernel_gm_d_strides == NULL)) {
    condval_3 = (int64_t)1;
  } else {
    condval_3 = ((int64_t*)kernel_gm_d_strides)[0];
  }
  int64_t d_outer_stride = condval_3;
  void* gm_d = (((DLTensor*)gm_d_handle)[0].data);
  if (!(((((DLTensor*)grouped_layout_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input grouped_layout ndim mismatch, expected 1", (long long)((((DLTensor*)grouped_layout_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* kernel_grouped_layout_strides = (((DLTensor*)grouped_layout_handle)[0].strides);
  void* grouped_layout = (((DLTensor*)grouped_layout_handle)[0].data);
  if (!(((((((DLTensor*)gm_a_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)gm_a_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)gm_a_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input gm_a dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)kernel_gm_a_shape)[1]) == 8192))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_a shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)kernel_gm_a_shape)[1])), (long long)(8192));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((kernel_gm_a_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)kernel_gm_a_strides)[1]);
  }
  if (!((condval_4 == 1))) {
    int32_t condval_5;
    if ((kernel_gm_a_strides == NULL)) {
      condval_5 = 1;
    } else {
      condval_5 = ((int32_t)((int64_t*)kernel_gm_a_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_a strides[1] violates packed ABI constraint", (long long)(condval_5), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)gm_a_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_a byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)gm_a_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)gm_a_handle)[0].device.device_type) == 12))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_a device_type mismatch, expected ext_dev", (long long)((((DLTensor*)gm_a_handle)[0].device.device_type)), (long long)(12));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((shape_m == 0) || !(gm_a == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input gm_a data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)gm_b_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)gm_b_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)gm_b_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input gm_b dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)kernel_gm_b_shape)[1]) == 8192))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_b shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)kernel_gm_b_shape)[1])), (long long)(8192));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)kernel_gm_b_shape)[2]) == 8192))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_b shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)kernel_gm_b_shape)[2])), (long long)(8192));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((kernel_gm_b_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)kernel_gm_b_strides)[2]);
  }
  if (!((condval_6 == 1))) {
    int32_t condval_7;
    if ((kernel_gm_b_strides == NULL)) {
      condval_7 = 1;
    } else {
      condval_7 = ((int32_t)((int64_t*)kernel_gm_b_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_b strides[2] violates packed ABI constraint", (long long)(condval_7), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)gm_b_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_b byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)gm_b_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)gm_b_handle)[0].device.device_id) == (((DLTensor*)gm_a_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_b device_id violates packed ABI constraint", (long long)((((DLTensor*)gm_b_handle)[0].device.device_id)), (long long)((((DLTensor*)gm_a_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)gm_b_handle)[0].device.device_type) == 12))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_b device_type mismatch, expected ext_dev", (long long)((((DLTensor*)gm_b_handle)[0].device.device_type)), (long long)(12));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_groups == 0) || !(gm_b == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input gm_b data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)gm_d_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)gm_d_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)gm_d_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input gm_d dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)kernel_gm_a_shape)[0]) == ((int32_t)((int64_t*)kernel_gm_d_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_d shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)kernel_gm_a_shape)[0])), (long long)(((int32_t)((int64_t*)kernel_gm_d_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)kernel_gm_d_shape)[1]) == 8192))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_d shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)kernel_gm_d_shape)[1])), (long long)(8192));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((kernel_gm_d_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)kernel_gm_d_strides)[1]);
  }
  if (!((condval_8 == 1))) {
    int32_t condval_9;
    if ((kernel_gm_d_strides == NULL)) {
      condval_9 = 1;
    } else {
      condval_9 = ((int32_t)((int64_t*)kernel_gm_d_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_d strides[1] violates packed ABI constraint", (long long)(condval_9), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)gm_d_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_d byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)gm_d_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)gm_d_handle)[0].device.device_id) == (((DLTensor*)gm_a_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_d device_id violates packed ABI constraint", (long long)((((DLTensor*)gm_d_handle)[0].device.device_id)), (long long)((((DLTensor*)gm_a_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)gm_d_handle)[0].device.device_type) == 12))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input gm_d device_type mismatch, expected ext_dev", (long long)((((DLTensor*)gm_d_handle)[0].device.device_type)), (long long)(12));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((shape_m == 0) || !(gm_d == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input gm_d data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)grouped_layout_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)grouped_layout_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)grouped_layout_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input grouped_layout dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)kernel_gm_b_shape)[0]) == ((int32_t)((int64_t*)kernel_grouped_layout_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input grouped_layout shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)kernel_gm_b_shape)[0])), (long long)(((int32_t)((int64_t*)kernel_grouped_layout_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((kernel_grouped_layout_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)kernel_grouped_layout_strides)[0]);
  }
  if (!(((condval_10 == 1) || (num_groups == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input grouped_layout strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)grouped_layout_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input grouped_layout byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)grouped_layout_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)grouped_layout_handle)[0].device.device_id) == (((DLTensor*)gm_a_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input grouped_layout device_id violates packed ABI constraint", (long long)((((DLTensor*)grouped_layout_handle)[0].device.device_id)), (long long)((((DLTensor*)gm_a_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)grouped_layout_handle)[0].device.device_type) == 12))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel kernel input grouped_layout device_type mismatch, expected ext_dev", (long long)((((DLTensor*)grouped_layout_handle)[0].device.device_type)), (long long)(12));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_groups == 0) || !(grouped_layout == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel kernel input grouped_layout data pointer is NULL");
    return -1;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = ((int64_t)12);
  (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = ((int64_t)dev_id);
  (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = (int64_t)0;
  if (__tvm_set_device_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "__tvm_set_device", &__tvm_set_device_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_1;
  result_1.type_index = kTVMFFINone;
  result_1.zero_padding = 0;
  result_1.v_int64 = 0;
  if (TVMFFIFunctionCall(__tvm_set_device_packed, (TVMFFIAny*) stack_ffi_any, 2, &result_1) != 0) {
    return -1;
  }
  ((int32_t)result_1.v_int64);
  if (gm_a == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = gm_a;
  if (gm_b == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = gm_b;
  if (gm_d == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = gm_d;
  if (grouped_layout == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = grouped_layout;
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = a_outer_stride;
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = b_group_stride;
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = b_outer_stride;
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = d_outer_stride;
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)num_groups);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)28);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = (int64_t)262144;
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = (int64_t)0;
  if (kernel_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "kernel_kernel", &kernel_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(kernel_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  ((int32_t)result_2.v_int64);
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi_kernel(self, args, num_args, result);
}
