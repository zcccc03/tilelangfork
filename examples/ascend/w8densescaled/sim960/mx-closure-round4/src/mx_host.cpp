// Pure AscendCL host launcher for the native mx_probe kernel (no TileLang / torch_npu).
// usage: mx_host <kernel.aibin> <out.bin> <sA_at0_exp> <sA_atN_exp> <sB_exp>
//   markers are E8M0 exponents: the GM scale blocks are filled with int16 pairs of byte (127 + exp).
#include <acl/acl.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(expr)                                                                    \
    do {                                                                               \
        aclError _r = (expr);                                                          \
        if (_r != ACL_SUCCESS) {                                                       \
            printf("FAIL %s -> aclError %d (line %d)\n", #expr, (int)_r, __LINE__);    \
            return 2;                                                                  \
        }                                                                              \
    } while (0)

static void* gmem[6];
static aclrtStream g_stream = nullptr;

static void fill(void* dev, int exp, size_t bytes) {
    static std::vector<int16_t> host(16384 / 2);
    uint8_t byte = (uint8_t)(127 + exp);
    int16_t pair = (int16_t)((byte << 8) | byte);
    std::fill(host.begin(), host.end(), pair);
    aclError r = aclrtMemcpy(dev, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (r != ACL_SUCCESS) printf("fill: aclrtMemcpy -> %d\n", (int)r);
}

int main(int argc, char** argv) {
    if (argc < 6) {
        printf("usage: %s <bin> <out> <sA0exp> <sANexp> <sBexp>\n", argv[0]);
        return 1;
    }
    const int eA0 = atoi(argv[3]), eAN = atoi(argv[4]), eB = atoi(argv[5]);
    const size_t ABYTES = (size_t)256 * 128, OUTBYTES = (size_t)256 * 256 * 2, SFB = 16384;
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    CHECK(aclrtCreateStream(&g_stream));
    CHECK(aclrtMalloc(&gmem[0], ABYTES, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&gmem[1], ABYTES, ACL_MEM_MALLOC_HUGE_FIRST));
    for (int i = 2; i < 5; ++i) CHECK(aclrtMalloc(&gmem[i], SFB, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&gmem[5], OUTBYTES, ACL_MEM_MALLOC_HUGE_FIRST));
    {
        std::vector<uint8_t> ones(ABYTES, 0x38);  // FP8 E4M3 1.0
        CHECK(aclrtMemcpy(gmem[0], ABYTES, ones.data(), ABYTES, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK(aclrtMemcpy(gmem[1], ABYTES, ones.data(), ABYTES, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    fill(gmem[2], eA0, SFB);
    fill(gmem[3], eAN, SFB);
    fill(gmem[4], eB, SFB);

    aclrtBinHandle bin = nullptr;
    CHECK(aclrtBinaryLoadFromFile(argv[1], nullptr, &bin));
    aclrtFuncHandle fn = nullptr;
    CHECK(aclrtBinaryGetFunction(bin, "mx_probe", &fn));
    /* argument-handle API: each kernel argument is appended as a (pointer to) device buffer */
    aclrtArgsHandle argsHandle = nullptr;
    CHECK(aclrtKernelArgsInit(fn, &argsHandle));
    for (int i = 0; i < 6; ++i) {
        aclrtParamHandle ph = nullptr;
        CHECK(aclrtKernelArgsAppend(argsHandle, &gmem[i], sizeof(void*), &ph));
    }
    /* "host args": one contiguous, 64-byte aligned buffer holding the argument VALUES
     * (device pointers, 8 bytes each) - the same convention TileLang/TVM use. */
    alignas(64) uint64_t hostargs[8] = {};
    for (int i = 0; i < 6; ++i) hostargs[i] = (uint64_t)(uintptr_t)gmem[i];
    CHECK(aclrtLaunchKernelWithHostArgs(fn, 1, g_stream, nullptr, hostargs, sizeof(hostargs), nullptr, 0));
    CHECK(aclrtSynchronizeStream(g_stream));

    std::vector<uint8_t> out(OUTBYTES);
    CHECK(aclrtMemcpy(out.data(), OUTBYTES, gmem[5], OUTBYTES, ACL_MEMCPY_DEVICE_TO_HOST));
    {   /* DUMPRAW: write the raw bf16 accumulator to argv[2] when it is not /dev/null */
        const char* dstp = argv[2];
        if (dstp && strcmp(dstp, "/dev/null") != 0) {
            FILE* f = fopen(dstp, "wb");
            if (f) { fwrite(out.data(), 1, OUTBYTES, f); fclose(f); }
        }
    }
    const uint16_t* bf = reinterpret_cast<const uint16_t*>(out.data());
    if (getenv("DUMP")) {
        printf("DUMP");
        for (size_t i = 0; i < 48; ++i) {
            uint32_t u = (uint32_t)bf[i] << 16;
            float f;
            memcpy(&f, &u, 4);
            printf(" %d", (int)((double)f / 65536.0 + 0.5) - 256);   /* byte encoded as bf16(256+b) */
        }
        printf("\n        host ptrs:");
        for (int i = 0; i < 6; ++i) printf(" %llx", (unsigned long long)(uintptr_t)gmem[i]);
        printf("\n");
    }
    size_t n = OUTBYTES / 2, zeros = 0, nonfinite = 0, eqA0 = 0, eqAN = 0;
    double vmin = 1e30, vmax = -1e30, vsum = 0;
    auto tof = [](uint16_t h) {
        uint32_t u = (uint32_t)h << 16;
        float f;
        memcpy(&f, &u, 4);
        return f;
    };
    double want0 = (double)eA0 + eB, wantN = (double)eAN + eB;
    for (size_t i = 0; i < n; ++i) {
        float v = tof(bf[i]);
        if (v == 0.0f) ++zeros;
        if (!(v == v) || v - v != 0) ++nonfinite;
        vmin = v < vmin ? v : vmin;
        vmax = v > vmax ? v : vmax;
        vsum += v;
        if (fabs(v - 128.0 * exp2(want0)) < 1e-6) ++eqA0;
        if (fabs(v - 128.0 * exp2(wantN)) < 1e-6) ++eqAN;
    }
    printf("MXPROBE sA0=%d sAN=%d sB=%d | elements=%zu zeros=%zu nonfinite=%zu min=%g max=%g mean=%.6g | "
           "count(K*sA0*sB=%g)=%zu count(K*sAN*sB=%g)=%zu\n",
           eA0, eAN, eB, n, zeros, nonfinite, vmin, vmax, vsum / n, 128.0 * exp2(want0), eqA0,
           128.0 * exp2(wantN), eqAN);
    CHECK(aclrtBinaryUnLoad(bin));
    for (void* p : gmem) if (p) aclrtFree(p);
    CHECK(aclrtDestroyStream(g_stream));
    CHECK(aclFinalize());
    return 0;
}
