/* p5000-bench: CUDA Driver API smoke + throughput + bandwidth + clock readback for Pascal sm_61.
 *
 * Needs only libcuda.so.1 (dlopen) and optionally libnvidia-ml.so.1 (dlopen) at run time.
 * Kernels are embedded twice: an sm_61 cubin made offline by ptxas, and the PTX text
 * (JIT-compiled by the driver's libnvidia-ptxjitcompiler). Both paths are tried and reported.
 *
 * Usage: p5000-bench [PCI_BDF]      (no BDF: device 0)
 * Env:   BENCH_FORCE_PTX=1  use the PTX-JIT module for every test
 *        BENCH_NO_NVML=1    skip NVML queries
 *        BENCH_SECONDS=s    target seconds per timed FMA rep (default 0.8)
 *        CORE_SOAK_SECONDS=s  core-clock error test under load (default 5, 0 = skip): every thread's
 *                           checksum is compared, 64-iteration runs against the host FMA model and
 *                           long runs against the first long run
 *        CORE_SOAK_MODE=m   light (default): the exact FMA test at low occupancy, aimed at 110-140 W
 *                           so the 180 W limit does not move the clock; heavy: same test, full
 *                           occupancy; int8: dp4a 8-bit dot products (llama.cpp's Pascal path)
 *        CORE_SOAK_THREADS=n, CORE_SOAK_BLOCKS_PER_SM=n  occupancy, to tune the power of a mode
 *                           (light 128 x 1, heavy and int8 256 x 32)
 *        MEMTEST_PASSES=n   VRAM pattern test passes over all free memory (default 1, 0 = skip);
 *                           pass k uses pattern MEMTEST_ORDER[k % 5]: random, address,
 *                           inverted address, walking 1, walking 0
 *        MEMTEST_SEED=x     seed of the random pattern (default 0x1234abcd; pass k uses seed + k)
 *        MEMTEST_RESERVE_MB=m  memory left free for the driver (default 300)
 * SIGTERM (e.g. from timeout): stops after the current memtest pass and exits cleanly with the
 *        JSON line ("stopped_early":true); never leaves a kernel running on the GPU.
 * Tests: smoke (vfill/reduce/saxpy/dtod), FMA, clock spin, copy bandwidth, streaming read and
 *        write (read_sum_v4 / fill_v4), random 64-bit gather (gather_u64), VRAM memtest
 *        (memtest_write / memtest_check, checked on the GPU; checker self-test first).
 * Host self-test (no GPU): build.sh also builds and runs gen/p5000-bench-selftest (main() under
 *        -DP5000_BENCH_SELFTEST): pattern and gather models against independent Python values.
 * Output: "BENCH ..." lines, then one JSON line with "passed": true|false (parsed by
 * tools/vm/run_vfio_guest.py). Exit 0 only if every correctness check passed.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "kernels_cubin.h"
#include "kernels_ptx.h"

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;

static void *lib;
static CUresult (*p_cuInit)(unsigned);
static CUresult (*p_cuDriverGetVersion)(int *);
static CUresult (*p_cuDeviceGetCount)(int *);
static CUresult (*p_cuDeviceGet)(CUdevice *, int);
static CUresult (*p_cuDeviceGetByPCIBusId)(CUdevice *, const char *);
static CUresult (*p_cuDeviceGetPCIBusId)(char *, int, CUdevice);
static CUresult (*p_cuDeviceGetName)(char *, int, CUdevice);
static CUresult (*p_cuDeviceGetAttribute)(int *, int, CUdevice);
static CUresult (*p_cuDeviceTotalMem)(size_t *, CUdevice);
static CUresult (*p_cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
static CUresult (*p_cuDevicePrimaryCtxRelease)(CUdevice);
static CUresult (*p_cuCtxSetCurrent)(CUcontext);
static CUresult (*p_cuCtxSynchronize)(void);
static CUresult (*p_cuModuleLoadData)(CUmodule *, const void *);
static CUresult (*p_cuModuleLoadDataEx)(CUmodule *, const void *, unsigned, int *, void **);
static CUresult (*p_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
static CUresult (*p_cuModuleUnload)(CUmodule);
static CUresult (*p_cuMemAlloc)(CUdeviceptr *, size_t);
static CUresult (*p_cuMemFree)(CUdeviceptr);
static CUresult (*p_cuMemAllocHost)(void **, size_t);
static CUresult (*p_cuMemFreeHost)(void *);
static CUresult (*p_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
static CUresult (*p_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
static CUresult (*p_cuMemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t);
static CUresult (*p_cuMemsetD32)(CUdeviceptr, unsigned, size_t);
static CUresult (*p_cuMemGetInfo)(size_t *, size_t *);
static CUresult (*p_cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                    unsigned, void *, void **, void **);
static CUresult (*p_cuGetErrorName)(CUresult, const char **);

static int g_fail;
/* First SIGTERM/SIGINT: finish the running kernel, stop the memtest after the current pass and
 * exit normally. SA_RESETHAND: a second one kills as usual. */
static volatile sig_atomic_t g_stop;
static void on_stop(int sig) {
    (void)sig;
    g_stop = 1;
}
static char g_failmsg[512];

static const char *errname(CUresult r) {
    const char *s = NULL;
    if (p_cuGetErrorName && p_cuGetErrorName(r, &s) == 0 && s) return s;
    return "?";
}

static void fail(const char *what) {
    if (!g_fail) {
        snprintf(g_failmsg, sizeof g_failmsg, "%s", what);
        for (char *c = g_failmsg; *c; c++)
            if (*c == '"' || *c == '\\' || (unsigned char)*c < 0x20) *c = '\'';
    }
    g_fail = 1;
    printf("BENCH FAIL %s\n", what);
    fflush(stdout);
}

#define CK(call)                                                                  \
    do {                                                                          \
        CUresult _r = (call);                                                     \
        if (_r != 0) {                                                            \
            char _m[256];                                                         \
            snprintf(_m, sizeof _m, "%s -> %d %s (line %d)", #call, _r, errname(_r), __LINE__); \
            fail(_m);                                                             \
            return -1;                                                            \
        }                                                                         \
    } while (0)

static void *sym(const char *n) {
    void *p = dlsym(lib, n);
    if (!p) {
        printf("BENCH FATAL missing symbol %s\n", n);
        exit(3);
    }
    return p;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ---------------- NVML (optional) ---------------- */
static void *nvml;
static void *nvml_dev;
static int nvml_ok;
static int (*n_init)(void);
static int (*n_by_bus)(const char *, void **);
static int (*n_by_index)(unsigned, void **);
static int (*n_clock)(void *, int, unsigned *);
static int (*n_maxclock)(void *, int, unsigned *);
static int (*n_pstate)(void *, int *);
static int (*n_temp)(void *, int, unsigned *);
static int (*n_power)(void *, unsigned *);
static int (*n_reasons)(void *, unsigned long long *);
static int (*n_linkgen)(void *, unsigned *);
static int (*n_linkwidth)(void *, unsigned *);
static const char *(*n_err)(int);

static void nvml_open(const char *bdf) {
    if (getenv("BENCH_NO_NVML")) return;
    nvml = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    if (!nvml) {
        printf("BENCH nvml=unavailable (%s)\n", dlerror());
        return;
    }
    n_init = dlsym(nvml, "nvmlInit_v2");
    n_by_bus = dlsym(nvml, "nvmlDeviceGetHandleByPciBusId_v2");
    n_by_index = dlsym(nvml, "nvmlDeviceGetHandleByIndex_v2");
    n_clock = dlsym(nvml, "nvmlDeviceGetClockInfo");
    n_maxclock = dlsym(nvml, "nvmlDeviceGetMaxClockInfo");
    n_pstate = dlsym(nvml, "nvmlDeviceGetPerformanceState");
    n_temp = dlsym(nvml, "nvmlDeviceGetTemperature");
    n_power = dlsym(nvml, "nvmlDeviceGetPowerUsage");
    n_reasons = dlsym(nvml, "nvmlDeviceGetCurrentClocksEventReasons");
    if (!n_reasons) n_reasons = dlsym(nvml, "nvmlDeviceGetCurrentClocksThrottleReasons");
    n_linkgen = dlsym(nvml, "nvmlDeviceGetCurrPcieLinkGeneration");
    n_linkwidth = dlsym(nvml, "nvmlDeviceGetCurrPcieLinkWidth");
    n_err = dlsym(nvml, "nvmlErrorString");
    if (!n_init || !n_clock) {
        printf("BENCH nvml=missing-symbols\n");
        return;
    }
    int r = n_init();
    if (r != 0) {
        printf("BENCH nvml=init-failed rc=%d %s\n", r, n_err ? n_err(r) : "");
        return;
    }
    r = (bdf && n_by_bus) ? n_by_bus(bdf, &nvml_dev) : n_by_index(0, &nvml_dev);
    if (r != 0) {
        printf("BENCH nvml=handle-failed rc=%d %s\n", r, n_err ? n_err(r) : "");
        return;
    }
    nvml_ok = 1;
    unsigned g = 0, s = 0, m = 0;
    if (n_maxclock) {
        n_maxclock(nvml_dev, 0, &g);
        n_maxclock(nvml_dev, 1, &s);
        n_maxclock(nvml_dev, 2, &m);
        printf("BENCH nvml_max_clocks graphics=%u sm=%u mem=%u MHz\n", g, s, m);
    }
}

static void nvml_sample(const char *tag) {
    if (!nvml_ok) return;
    unsigned g = 0, s = 0, m = 0, t = 0, p = 0, lg = 0, lw = 0;
    int ps = -1;
    unsigned long long reasons = 0;
    int rg = n_clock(nvml_dev, 0, &g), rs = n_clock(nvml_dev, 1, &s), rm = n_clock(nvml_dev, 2, &m);
    if (n_pstate) n_pstate(nvml_dev, &ps);
    if (n_temp) n_temp(nvml_dev, 0, &t);
    if (n_power) n_power(nvml_dev, &p);
    if (n_reasons) n_reasons(nvml_dev, &reasons);
    if (n_linkgen) n_linkgen(nvml_dev, &lg);
    if (n_linkwidth) n_linkwidth(nvml_dev, &lw);
    printf("BENCH nvml[%s] graphics=%u sm=%u mem=%u MHz (rc %d/%d/%d) pstate=P%d temp=%uC power=%.1fW "
           "clk_event_reasons=0x%llx pcie=gen%u x%u\n",
           tag, g, s, m, rg, rs, rm, ps, t, p / 1000.0, reasons, lg, lw);
}

/* ---------------- nvdriver hwmon (nvidia_rs only) ---------------- */
static void read_file(const char *path, char *buf, size_t n) {
    buf[0] = 0;
    FILE *f = fopen(path, "r");
    if (!f) return;
    if (!fgets(buf, (int)n, f)) buf[0] = 0;
    fclose(f);
    buf[strcspn(buf, "\n")] = 0;
}

static void hwmon_sample(const char *tag) {
    DIR *d = opendir("/sys/class/hwmon");
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        char p[512], name[64], gpc[32], mem[32], ps[32], temp[32], pw[32];
        snprintf(p, sizeof p, "/sys/class/hwmon/%s/name", e->d_name);
        read_file(p, name, sizeof name);
        if (strcmp(name, "nvdriver") != 0) continue;
#define RD(f, b) snprintf(p, sizeof p, "/sys/class/hwmon/%s/" f, e->d_name), read_file(p, b, sizeof b)
        RD("gpc_clock_mhz", gpc);
        RD("mem_clock_mhz", mem);
        RD("pstate", ps);
        RD("temp1_input", temp);
        RD("power1_average", pw);
#undef RD
        printf("BENCH hwmon[%s] %s gpc_clock_mhz=%s mem_clock_mhz=%s pstate=%s temp1_input=%s power1_average=%s\n",
               tag, e->d_name, gpc, mem, ps, temp, pw);
    }
    closedir(d);
}

/* ---------------- tests ---------------- */
static CUmodule mod_cubin, mod_ptx, mod;
static CUfunction k_vfill, k_saxpy, k_reduce, k_copy, k_spin, k_fma;
static CUfunction k_soak, k_int8, k_mt_write, k_mt_check, k_fill_index, k_gather, k_read_sum, k_fill_v4;
static int sm_count = 1;

static int get_fns(CUmodule m) {
    CK(p_cuModuleGetFunction(&k_vfill, m, "vfill"));
    CK(p_cuModuleGetFunction(&k_saxpy, m, "saxpy"));
    CK(p_cuModuleGetFunction(&k_reduce, m, "reduce_sum"));
    CK(p_cuModuleGetFunction(&k_copy, m, "copy_f4"));
    CK(p_cuModuleGetFunction(&k_spin, m, "spin_clock"));
    CK(p_cuModuleGetFunction(&k_fma, m, "fma_burn"));
    CK(p_cuModuleGetFunction(&k_soak, m, "core_soak"));
    CK(p_cuModuleGetFunction(&k_int8, m, "int8_soak"));
    CK(p_cuModuleGetFunction(&k_mt_write, m, "memtest_write"));
    CK(p_cuModuleGetFunction(&k_mt_check, m, "memtest_check"));
    CK(p_cuModuleGetFunction(&k_fill_index, m, "fill_index_u64"));
    CK(p_cuModuleGetFunction(&k_gather, m, "gather_u64"));
    CK(p_cuModuleGetFunction(&k_read_sum, m, "read_sum_v4"));
    CK(p_cuModuleGetFunction(&k_fill_v4, m, "fill_v4"));
    return 0;
}

static int load_modules(int *cubin_ok, int *ptx_ok) {
    CUresult r = p_cuModuleLoadData(&mod_cubin, kernels_cubin);
    *cubin_ok = (r == 0);
    printf("BENCH module cubin_sm61 rc=%d %s\n", r, errname(r));
    char errlog[8192] = {0}, infolog[8192] = {0};
    int opts[4] = {5, 6, 3, 4}; /* ERROR_LOG_BUFFER, _SIZE, INFO_LOG_BUFFER, _SIZE */
    void *vals[4] = {errlog, (void *)(uintptr_t)sizeof errlog, infolog, (void *)(uintptr_t)sizeof infolog};
    double t0 = now_s();
    r = p_cuModuleLoadDataEx(&mod_ptx, kernels_ptx, 4, opts, vals);
    *ptx_ok = (r == 0);
    printf("BENCH module ptx_jit rc=%d %s jit_ms=%.1f\n", r, errname(r), (now_s() - t0) * 1e3);
    if (errlog[0]) printf("BENCH ptx_jit_error_log: %s\n", errlog);
    int force_ptx = getenv("BENCH_FORCE_PTX") != NULL;
    if (force_ptx && *ptx_ok) mod = mod_ptx;
    else if (*cubin_ok) mod = mod_cubin;
    else if (*ptx_ok) mod = mod_ptx;
    else {
        fail("neither cubin nor PTX module loaded");
        return -1;
    }
    printf("BENCH using_module=%s\n", mod == mod_ptx ? "ptx_jit" : "cubin_sm61");
    return get_fns(mod);
}

static int smoke(void) {
    const unsigned n = 1u << 22; /* 4M words = 16 MiB */
    size_t bytes = (size_t)n * 4;
    uint32_t *h = malloc(bytes);
    float *hx = malloc(bytes), *hy = malloc(bytes), *hr = malloc(bytes);
    if (!h || !hx || !hy || !hr) { fail("host malloc"); return -1; }
    CUdeviceptr d = 0, dx = 0, dy = 0, dsum = 0;
    CK(p_cuMemAlloc(&d, bytes));
    CK(p_cuMemAlloc(&dx, bytes));
    CK(p_cuMemAlloc(&dy, bytes));
    CK(p_cuMemAlloc(&dsum, 4));

    /* 1. kernel writes a pattern, host reads back */
    unsigned seed = 0xC0FFEE11u, nn = n;
    void *a1[] = {&d, &nn, &seed};
    CK(p_cuMemsetD32(d, 0xDEADBEEFu, n));
    CK(p_cuLaunchKernel(k_vfill, (n + 255) / 256, 1, 1, 256, 1, 1, 0, NULL, a1, NULL));
    CK(p_cuCtxSynchronize());
    CK(p_cuMemcpyDtoH(h, d, bytes));
    unsigned bad = 0;
    uint32_t hostsum = 0;
    for (unsigned i = 0; i < n; i++) {
        uint32_t want = (i * 0x9E3779B1u) ^ seed;
        if (h[i] != want) bad++;
        hostsum += want;
    }
    printf("BENCH smoke vfill words=%u mismatches=%u\n", n, bad);
    if (bad) fail("vfill mismatch");

    /* 2. reduction (shared memory + bar.sync + global atomics) over the same buffer */
    CK(p_cuMemsetD32(dsum, 0, 1));
    void *a2[] = {&d, &dsum, &nn};
    CK(p_cuLaunchKernel(k_reduce, (n + 255) / 256, 1, 1, 256, 1, 1, 0, NULL, a2, NULL));
    CK(p_cuCtxSynchronize());
    uint32_t gsum = 0;
    CK(p_cuMemcpyDtoH(&gsum, dsum, 4));
    printf("BENCH smoke reduce gpu=0x%08x host=0x%08x %s\n", gsum, hostsum, gsum == hostsum ? "ok" : "MISMATCH");
    if (gsum != hostsum) fail("reduce mismatch");

    /* 3. SAXPY, bit-exact (separate mul.rn / add.rn) */
    for (unsigned i = 0; i < n; i++) {
        hx[i] = (float)(i % 1000) * 0.25f + 1.0f;
        hy[i] = (float)(i % 777) * -0.5f;
    }
    float alpha = 2.5f;
    CK(p_cuMemcpyHtoD(dx, hx, bytes));
    CK(p_cuMemcpyHtoD(dy, hy, bytes));
    void *a3[] = {&alpha, &dx, &dy, &nn};
    CK(p_cuLaunchKernel(k_saxpy, (n + 255) / 256, 1, 1, 256, 1, 1, 0, NULL, a3, NULL));
    CK(p_cuCtxSynchronize());
    CK(p_cuMemcpyDtoH(hr, dy, bytes));
    bad = 0;
    for (unsigned i = 0; i < n; i++) {
        volatile float m = alpha * hx[i];
        float want = m + hy[i];
        if (memcmp(&want, &hr[i], 4) != 0) bad++;
    }
    printf("BENCH smoke saxpy n=%u mismatches=%u\n", n, bad);
    if (bad) fail("saxpy mismatch");

    /* 4. DtoD copy then readback */
    CK(p_cuMemcpyDtoD(dx, d, bytes));
    CK(p_cuCtxSynchronize());
    CK(p_cuMemcpyDtoH(h, dx, bytes));
    bad = 0;
    for (unsigned i = 0; i < n; i++)
        if (h[i] != ((i * 0x9E3779B1u) ^ seed)) bad++;
    printf("BENCH smoke dtod mismatches=%u\n", bad);
    if (bad) fail("dtod mismatch");

    p_cuMemFree(d);
    p_cuMemFree(dx);
    p_cuMemFree(dy);
    p_cuMemFree(dsum);
    free(h);
    free(hx);
    free(hy);
    free(hr);
    return 0;
}

/* host model of one fma_burn thread */
static float fma_model(unsigned gtid, unsigned iters) {
    const uint32_t starts[8] = {0x3F800000, 0x3F900000, 0x3FA00000, 0x3FB00000,
                                0x3FC00000, 0x3FD00000, 0x3FE00000, 0x3FF00000};
    uint32_t mb = 0x3F7FFFEF, cb = 0x358637BD, sb = 0x33800000;
    float m, c, s, f[8];
    memcpy(&m, &mb, 4);
    memcpy(&c, &cb, 4);
    memcpy(&s, &sb, 4);
    volatile float base = (float)gtid * s;
    for (int k = 0; k < 8; k++) {
        float sk;
        memcpy(&sk, &starts[k], 4);
        f[k] = base + sk;
    }
    for (unsigned it = 0; it < iters; it++)
        for (int u = 0; u < 4; u++)
            for (int k = 0; k < 8; k++) f[k] = fmaf(f[k], m, c);
    volatile float a = f[0] + f[1], b = f[2] + f[3], cc = f[4] + f[5], dd = f[6] + f[7];
    volatile float ab = a + b, cd = cc + dd;
    return ab + cd;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static double median_mhz(const uint64_t *clk, unsigned blocks) {
    double *v = malloc(sizeof(double) * blocks);
    unsigned k = 0;
    for (unsigned b = 0; b < blocks; b++)
        if (clk[2 * b + 1] > 0) v[k++] = (double)clk[2 * b] * 1000.0 / (double)clk[2 * b + 1];
    double r = 0;
    if (k) {
        qsort(v, k, sizeof(double), cmp_d);
        r = v[k / 2];
    }
    free(v);
    return r;
}

static double best_gflops, fma_sm_mhz_gt, spin_mhz_host, spin_mhz_gt;

static int fma_bench(void) {
    unsigned blocks = (unsigned)sm_count * 32, threads = 256, total = blocks * threads;
    CUdeviceptr dout = 0, dclk = 0;
    CK(p_cuMemAlloc(&dout, (size_t)total * 4));
    CK(p_cuMemAlloc(&dclk, (size_t)blocks * 16));
    float *hout = malloc((size_t)total * 4);
    uint64_t *hclk = malloc((size_t)blocks * 16);
    unsigned iters = 64;
    void *args[] = {&dout, &dclk, &iters};
    /* warm-up + correctness of the FMA chains against a host fmaf model */
    double t0 = now_s();
    CK(p_cuLaunchKernel(k_fma, blocks, 1, 1, threads, 1, 1, 0, NULL, args, NULL));
    CK(p_cuCtxSynchronize());
    double t = now_s() - t0;
    CK(p_cuMemcpyDtoH(hout, dout, (size_t)total * 4));
    unsigned probe[4] = {0, 1, total / 2 + 3, total - 1}, bad = 0;
    for (int i = 0; i < 4; i++) {
        float want = fma_model(probe[i], iters);
        if (memcmp(&want, &hout[probe[i]], 4) != 0) {
            bad++;
            printf("BENCH fma check tid=%u gpu=%a host=%a\n", probe[i], hout[probe[i]], want);
        }
    }
    printf("BENCH fma correctness probes=4 mismatches=%u\n", bad);
    if (bad) fail("fma mismatch");

    double target = getenv("BENCH_SECONDS") ? atof(getenv("BENCH_SECONDS")) : 0.8;
    double scale = t > 0 ? target / t : 1000;
    double it = iters * scale;
    if (it < 64) it = 64;
    if (it > (1u << 24)) it = 1u << 24;
    iters = (unsigned)it;
    for (int rep = 0; rep < 4; rep++) {
        t0 = now_s();
        CK(p_cuLaunchKernel(k_fma, blocks, 1, 1, threads, 1, 1, 0, NULL, args, NULL));
        if (rep == 3) {
            /* sample live clocks while the burn is running */
            usleep((useconds_t)(target * 0.4e6));
            nvml_sample("under_fma_load");
            hwmon_sample("under_fma_load");
        }
        CK(p_cuCtxSynchronize());
        t = now_s() - t0;
        double flops = 2.0 * 32.0 * (double)iters * (double)total;
        double g = flops / t / 1e9;
        CK(p_cuMemcpyDtoH(hclk, dclk, (size_t)blocks * 16));
        double mhz = median_mhz(hclk, blocks);
        printf("BENCH fma rep=%d iters=%u seconds=%.4f gflops=%.1f sm_mhz_clock64_vs_globaltimer=%.1f\n", rep, iters,
               t, g, mhz);
        if (g > best_gflops) best_gflops = g;
        fma_sm_mhz_gt = mhz;
    }
    double cores = sm_count * 128.0; /* GP104: 128 FP32 lanes per SM */
    printf("BENCH fma best_gflops=%.1f implied_sm_clock_mhz=%.1f (= gflops / (2 * %d SMs * 128))\n", best_gflops,
           best_gflops * 1e3 / (2.0 * cores), sm_count);
    p_cuMemFree(dout);
    p_cuMemFree(dclk);
    free(hout);
    free(hclk);
    return 0;
}

static int spin_bench(void) {
    unsigned blocks = (unsigned)sm_count;
    CUdeviceptr dclk = 0;
    CK(p_cuMemAlloc(&dclk, (size_t)blocks * 16));
    uint64_t *hclk = calloc(blocks, 16);
    unsigned long long cycles = 20000000ull;
    void *args[] = {&dclk, &cycles};
    for (int pass = 0; pass < 2; pass++) {
        double t0 = now_s();
        CK(p_cuLaunchKernel(k_spin, blocks, 1, 1, 32, 1, 1, 0, NULL, args, NULL));
        CK(p_cuCtxSynchronize());
        double t = now_s() - t0;
        CK(p_cuMemcpyDtoH(hclk, dclk, (size_t)blocks * 16));
        spin_mhz_host = (double)cycles / t / 1e6;
        spin_mhz_gt = median_mhz(hclk, blocks);
        printf("BENCH spin pass=%d cycles=%llu wall_s=%.4f sm_mhz_host_wall=%.1f sm_mhz_globaltimer=%.1f\n", pass,
               cycles, t, spin_mhz_host, spin_mhz_gt);
        cycles = (unsigned long long)(spin_mhz_host * 1e6 * 1.0); /* ~1 s second pass */
        if (cycles < 20000000ull) cycles = 20000000ull;
    }
    p_cuMemFree(dclk);
    free(hclk);
    return 0;
}

static double d2d_copy_gbs, d2d_kernel_gbs, h2d_pinned, d2h_pinned, h2d_pageable, d2h_pageable;

static int bw_bench(void) {
    size_t freeb = 0, totalb = 0;
    CK(p_cuMemGetInfo(&freeb, &totalb));
    size_t bytes = 256u << 20;
    if (bytes * 4 > freeb) bytes = (freeb / 4) & ~((size_t)0xFFFFF);
    CUdeviceptr a = 0, b = 0;
    CK(p_cuMemAlloc(&a, bytes));
    CK(p_cuMemAlloc(&b, bytes));
    CK(p_cuMemsetD32(a, 0x3F800000u, bytes / 4));
    CK(p_cuMemcpyDtoD(b, a, bytes)); /* warm */
    CK(p_cuCtxSynchronize());
    const int reps = 20;
    double t0 = now_s();
    for (int i = 0; i < reps; i++) CK(p_cuMemcpyDtoD(i & 1 ? a : b, i & 1 ? b : a, bytes));
    CK(p_cuCtxSynchronize());
    double t = now_s() - t0;
    d2d_copy_gbs = 2.0 * bytes * reps / t / 1e9;
    printf("BENCH bw dtod_copy_engine bytes=%zu reps=%d GBps_read_plus_write=%.1f\n", bytes, reps, d2d_copy_gbs);

    unsigned long long n4 = bytes / 16;
    void *args[] = {&a, &b, &n4};
    unsigned blocks = (unsigned)sm_count * 32;
    CK(p_cuLaunchKernel(k_copy, blocks, 1, 1, 256, 1, 1, 0, NULL, args, NULL));
    CK(p_cuCtxSynchronize());
    t0 = now_s();
    for (int i = 0; i < reps; i++) CK(p_cuLaunchKernel(k_copy, blocks, 1, 1, 256, 1, 1, 0, NULL, args, NULL));
    CK(p_cuCtxSynchronize());
    t = now_s() - t0;
    d2d_kernel_gbs = 2.0 * bytes * reps / t / 1e9;
    printf("BENCH bw dtod_sm_kernel bytes=%zu reps=%d GBps_read_plus_write=%.1f\n", bytes, reps, d2d_kernel_gbs);

    size_t hbytes = 128u << 20;
    void *pinned = NULL;
    CK(p_cuMemAllocHost(&pinned, hbytes));
    memset(pinned, 0x5a, hbytes);
    char *pageable = malloc(hbytes);
    if (!pageable) { fail("malloc pageable"); return -1; }
    memset(pageable, 0x33, hbytes);
    const int hreps = 8;
#define TIMEIT(dst, expr)                                         \
    do {                                                          \
        CK(expr);                                                 \
        double _t0 = now_s();                                     \
        for (int _i = 0; _i < hreps; _i++) CK(expr);              \
        CK(p_cuCtxSynchronize());                                 \
        dst = (double)hbytes * hreps / (now_s() - _t0) / 1e9;     \
    } while (0)
    TIMEIT(h2d_pinned, p_cuMemcpyHtoD(a, pinned, hbytes));
    TIMEIT(d2h_pinned, p_cuMemcpyDtoH(pinned, a, hbytes));
    TIMEIT(h2d_pageable, p_cuMemcpyHtoD(a, pageable, hbytes));
    TIMEIT(d2h_pageable, p_cuMemcpyDtoH(pageable, a, hbytes));
#undef TIMEIT
    printf("BENCH bw host bytes=%zu h2d_pinned=%.2f d2h_pinned=%.2f h2d_pageable=%.2f d2h_pageable=%.2f GBps\n",
           hbytes, h2d_pinned, d2h_pinned, h2d_pageable, d2h_pageable);
    p_cuMemFreeHost(pinned);
    free(pageable);
    p_cuMemFree(a);
    p_cuMemFree(b);
    return 0;
}


/* ---------------- pure host logic (also covered by the -DP5000_BENCH_SELFTEST build) ------------- */

/* Same word as the PTX pattern() in gen_ptx.py. */
static uint32_t pat(uint64_t i, unsigned mode, uint32_t seed) {
    uint32_t lo = (uint32_t)i, hi = (uint32_t)(i >> 32);
    switch (mode) {
    case 0: return lo;
    case 1: return ~lo;
    case 2: return 1u << (lo & 31);
    case 3: return ~(1u << (lo & 31));
    default: {
        uint32_t x = lo ^ (hi * 0x9E3779B9u) ^ seed;
        x ^= x >> 16;
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        x *= 0x846CA68Bu;
        x ^= x >> 16;
        return x;
    }
    }
}

static const unsigned MEMTEST_ORDER[5] = {4, 0, 1, 2, 3};
static const char *const MEMTEST_NAME[5] = {"address", "inv_address", "walk1", "walk0", "random"};

/* Host model of one gather_u64 thread over buf[i] = i. */
static uint64_t gather_model(unsigned gtid, unsigned iters, uint64_t mask) {
    uint64_t s = ((uint64_t)gtid + 1) * 0x9E3779B97F4A7C15ull, acc = 0;
    for (unsigned k = 0; k < iters; k++) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        acc += (s >> 24) & mask;
    }
    return acc;
}

/* Host model of one core_soak thread (fmaf is correctly rounded, like the GPU's fma.rn). */
static uint32_t soak_model(uint32_t gtid, unsigned iters, uint32_t seed) {
    const uint32_t ab = 0x3FCF1BBDu, bb = 0x3F3504F3u, cb = 0x3EAAAAABu;
    float A, B, C, x[4];
    uint32_t h[4];
    memcpy(&A, &ab, 4);
    memcpy(&B, &bb, 4);
    memcpy(&C, &cb, 4);
    for (uint32_t k = 0; k < 4; k++) {
        h[k] = ((gtid * 0x9E3779B1u + k * 0x01000193u) ^ seed) * 0x7FEB352Du;
        uint32_t t = (h[k] >> 9) | 0x3F800000u;
        memcpy(&x[k], &t, 4);
    }
    for (unsigned i = 0; i < iters; i++)
        for (int k = 0; k < 4; k++) {
            float a = fmaf(x[k], A, B);
            float b = fmaf(a, C, x[k]);
            float c = fmaf(b, B, a);
            uint32_t t;
            memcpy(&t, &c, 4);
            h[k] = (h[k] ^ t) * 0x9E3779B1u;
            t = (t & 0x7FFFFFu) | 0x3F800000u;
            memcpy(&x[k], &t, 4);
        }
    uint32_t r = (h[0] ^ h[1]) * 0x7FEB352Du;
    r = (r ^ h[2]) * 0x846CA68Bu;
    return r ^ h[3];
}

static uint32_t dp4a_model(uint32_t a, uint32_t b, uint32_t c, int is_signed) {
    for (int i = 0; i < 32; i += 8) {
        int32_t x = (a >> i) & 0xff, y = (b >> i) & 0xff;
        if (is_signed) {
            x = (x ^ 0x80) - 0x80;
            y = (y ^ 0x80) - 0x80;
        }
        c += (uint32_t)(x * y);
    }
    return c;
}

/* Host model of one int8_soak thread. */
static uint32_t int8_model(uint32_t gtid, unsigned iters, uint32_t seed) {
    uint32_t a[4], b[4], h[4];
    for (uint32_t k = 0; k < 4; k++) {
        a[k] = ((gtid * 0x9E3779B1u + k * 0x01000193u) ^ seed) * 0x7FEB352Du;
        b[k] = a[k] * 0x846CA68Bu;
        h[k] = a[k];
    }
    for (unsigned i = 0; i < iters; i++)
        for (int k = 0; k < 4; k++) {
            uint32_t t1 = dp4a_model(a[k], b[k], h[k], 1);
            uint32_t t2 = dp4a_model(b[k], t1, a[k], 0);
            uint32_t t3 = dp4a_model(t1, t2, b[k], 1);
            a[k] = (t2 + i) * 0x9E3779B1u;
            b[k] = (a[k] >> 15) ^ t3;
            h[k] = (h[k] ^ t3 ^ t1) * 0x7FEB352Du;
        }
    for (int k = 0; k < 4; k++) h[k] ^= a[k];
    uint32_t r = (h[0] ^ h[1]) * 0x7FEB352Du;
    r = (r ^ h[2]) * 0x846CA68Bu;
    return r ^ h[3];
}

/* Bytes the memtest asks for: free minus the reserve, rounded down to 2 MiB; 0 if none. */
static size_t memtest_request(size_t freeb, size_t reserve_mb) {
    size_t reserve = reserve_mb << 20;
    if (freeb <= reserve + (64u << 20)) return 0;
    return (freeb - reserve) & ~(((size_t)2 << 20) - 1);
}

/* Largest power-of-two byte size <= cap (at least 1 MiB when cap allows). */
static size_t pow2_floor(size_t cap) {
    size_t p = 1;
    while (p <= cap / 2) p <<= 1;
    return p;
}

static unsigned long env_ul(const char *name, unsigned long dflt) {
    const char *v = getenv(name);
    if (!v || !*v) return dflt;
    char *end = NULL;
    unsigned long x = strtoul(v, &end, 0);
    return (end && *end == 0) ? x : dflt;
}

#ifndef P5000_BENCH_SELFTEST
/* ---------------- core-clock soak ---------------- */
static double soak_seconds, soak_max_w, soak_min_mhz, soak_avg_mhz, soak_avg_w;
static const char *soak_mode = "none";
static unsigned long long soak_values, soak_bad;

static int soak_run(CUfunction fn, unsigned threads, CUdeviceptr out, unsigned blocks, unsigned iters, uint32_t seed, uint32_t *h) {
    void *a[] = {&out, &iters, &seed};
    CK(p_cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, NULL, a, NULL));
    CK(p_cuCtxSynchronize());
    CK(p_cuMemcpyDtoH(h, out, (size_t)blocks * threads * 4));
    return 0;
}

static int core_soak(void) {
    double want_s = getenv("CORE_SOAK_SECONDS") ? atof(getenv("CORE_SOAK_SECONDS")) : 5.0;
    if (want_s <= 0) {
        printf("BENCH core_soak skipped\n");
        return 0;
    }
    const char *mode = getenv("CORE_SOAK_MODE");
    if (!mode || !*mode) mode = "light";
    int light = strcmp(mode, "light") == 0, int8 = strcmp(mode, "int8") == 0;
    if (!light && !int8 && strcmp(mode, "heavy") != 0) {
        fail("CORE_SOAK_MODE must be light, heavy or int8");
        return -1;
    }
    soak_mode = light ? "light" : int8 ? "int8" : "heavy";
    CUfunction fn = int8 ? k_int8 : k_soak;
    unsigned threads = (unsigned)env_ul("CORE_SOAK_THREADS", light ? 128 : 256);
    unsigned per_sm = (unsigned)env_ul("CORE_SOAK_BLOCKS_PER_SM", light ? 1 : 32);
    if (threads < 1 || threads > 1024 || per_sm < 1 || per_sm > 64) {
        fail("CORE_SOAK_THREADS must be 1..1024, CORE_SOAK_BLOCKS_PER_SM 1..64");
        return -1;
    }
    unsigned blocks = (unsigned)sm_count * per_sm, total = blocks * threads;
    CUdeviceptr out = 0;
    CK(p_cuMemAlloc(&out, (size_t)total * 4));
    uint32_t *h = malloc((size_t)total * 4), *model = malloc((size_t)total * 4), *ref = malloc((size_t)total * 4);
    if (!h || !model || !ref) { fail("malloc core_soak"); return -1; }
    const uint32_t seed = 0x5eed1733u;
    for (unsigned i = 0; i < total; i++) model[i] = int8 ? int8_model(i, 64, seed) : soak_model(i, 64, seed);

    /* Size the long run to about 0.25 s. */
    unsigned iters = 20000;
    if (soak_run(fn, threads, out, blocks, iters, seed, ref)) return -1;
    double t0 = now_s();
    if (soak_run(fn, threads, out, blocks, iters, seed, ref)) return -1;
    double t = now_s() - t0, scaled = iters * 0.25 / (t > 1e-6 ? t : 1e-6);
    iters = scaled < 1000 ? 1000 : scaled > 5e7 ? 50000000u : (unsigned)scaled;

    unsigned long long launches = 0, bad_model = 0, bad_ref = 0;
    double start = now_s(), last = start, best_rate = 0, worst_rate = 1e30, sum_mhz = 0, sum_w = 0;
    unsigned long long n_mhz = 0, n_w = 0;
    while (now_s() - start < want_s && !g_stop) {
        if (soak_run(fn, threads, out, blocks, 64, seed, h)) return -1;
        for (unsigned i = 0; i < total; i++) bad_model += h[i] != model[i];
        soak_values += total;
        t0 = now_s();
        uint32_t *dst = launches ? h : ref;
        uint32_t long_seed = seed;
        void *la[] = {&out, &iters, &long_seed};
        CK(p_cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, NULL, la, NULL));
        usleep(120000); /* sample in the middle of the run, not between kernels */
        unsigned clk = 0, temp = 0, mw = 0;
        if (nvml_ok) {
            n_clock(nvml_dev, 1, &clk);
            if (n_temp) n_temp(nvml_dev, 0, &temp);
            if (n_power) n_power(nvml_dev, &mw);
        }
        CK(p_cuCtxSynchronize());
        CK(p_cuMemcpyDtoH(dst, out, (size_t)total * 4));
        if (clk) {
            sum_mhz += clk;
            n_mhz++;
            if (soak_min_mhz == 0 || clk < soak_min_mhz) soak_min_mhz = clk;
        }
        if (mw) {
            sum_w += mw / 1000.0;
            n_w++;
            if (mw / 1000.0 > soak_max_w) soak_max_w = mw / 1000.0;
        }
        double rate = iters / (now_s() - t0);
        if (rate > best_rate) best_rate = rate;
        if (rate < worst_rate) worst_rate = rate;
        if (launches) {
            for (unsigned i = 0; i < total; i++) bad_ref += h[i] != ref[i];
            soak_values += total;
        }
        launches++;
        if (now_s() - last >= 5.0 || launches == 2) {
            printf("BENCH core_soak t=%.0f launches=%llu bad_vs_model=%llu bad_vs_first=%llu sm_mhz=%u temp_c=%u "
                   "power_w=%.1f\n", now_s() - start, launches, bad_model, bad_ref, clk, temp, mw / 1000.0);
            last = now_s();
        }
    }
    soak_seconds = now_s() - start;
    soak_avg_mhz = n_mhz ? sum_mhz / n_mhz : 0;
    soak_avg_w = n_w ? sum_w / n_w : 0;
    soak_bad = bad_model + bad_ref;
    printf("BENCH core_soak done mode=%s threads=%u blocks_per_sm=%u seconds=%.1f sm_mhz_avg=%.1f sm_mhz_min=%.0f "
           "power_w_avg=%.1f power_w_max=%.1f launches=%llu iters=%u values=%llu mismatches=%llu "
           "iters_per_s_best=%.0f worst=%.0f %s\n", soak_mode, threads, per_sm, soak_seconds, soak_avg_mhz,
           soak_min_mhz, soak_avg_w, soak_max_w, launches, iters, soak_values, soak_bad, best_rate,
           worst_rate, soak_bad ? "FAIL" : "ok");
    if (soak_bad) fail("core_soak mismatch (core clock or logic error)");
    p_cuMemFree(out);
    free(h);
    free(model);
    free(ref);
    return 0;
}

/* ---------------- streaming read / write ---------------- */
static double stream_read_gbs, stream_write_gbs;

static int stream_bench(void) {
    size_t freeb = 0, totalb = 0;
    CK(p_cuMemGetInfo(&freeb, &totalb));
    size_t bytes = 1024u << 20;
    if (bytes * 2 > freeb) bytes = (freeb / 2) & ~((size_t)0xFFFFF);
    unsigned blocks = (unsigned)sm_count * 32, threads = 256, total = blocks * threads;
    CUdeviceptr buf = 0, out = 0;
    CK(p_cuMemAlloc(&buf, bytes));
    CK(p_cuMemAlloc(&out, (size_t)total * 4));
    unsigned long long n4 = bytes / 16;
    uint32_t val = 0x01020305u;
    void *wa[] = {&buf, &n4, &val};
    void *ra[] = {&buf, &n4, &out};
    const int reps = 10;
    CK(p_cuLaunchKernel(k_fill_v4, blocks, 1, 1, threads, 1, 1, 0, NULL, wa, NULL)); /* warm */
    CK(p_cuCtxSynchronize());
    double t0 = now_s();
    for (int i = 0; i < reps; i++) CK(p_cuLaunchKernel(k_fill_v4, blocks, 1, 1, threads, 1, 1, 0, NULL, wa, NULL));
    CK(p_cuCtxSynchronize());
    stream_write_gbs = (double)bytes * reps / (now_s() - t0) / 1e9;
    CK(p_cuLaunchKernel(k_read_sum, blocks, 1, 1, threads, 1, 1, 0, NULL, ra, NULL)); /* warm + check */
    CK(p_cuCtxSynchronize());
    uint32_t *h = malloc((size_t)total * 4);
    if (!h) { fail("malloc stream"); return -1; }
    CK(p_cuMemcpyDtoH(h, out, (size_t)total * 4));
    uint32_t sum = 0;
    for (unsigned i = 0; i < total; i++) sum += h[i];
    uint32_t want = (uint32_t)((uint64_t)(bytes / 4) * val);
    printf("BENCH stream check sum=0x%08x want=0x%08x %s\n", sum, want, sum == want ? "ok" : "MISMATCH");
    if (sum != want) fail("stream read/write mismatch");
    t0 = now_s();
    for (int i = 0; i < reps; i++) CK(p_cuLaunchKernel(k_read_sum, blocks, 1, 1, threads, 1, 1, 0, NULL, ra, NULL));
    CK(p_cuCtxSynchronize());
    stream_read_gbs = (double)bytes * reps / (now_s() - t0) / 1e9;
    printf("BENCH stream bytes=%zu reps=%d read_only_GBps=%.1f write_only_GBps=%.1f\n", bytes, reps,
           stream_read_gbs, stream_write_gbs);
    free(h);
    p_cuMemFree(buf);
    p_cuMemFree(out);
    return 0;
}

/* ---------------- random 64-bit gather ---------------- */
static double gather_gbs, gather_ns;

static int gather_bench(void) {
    size_t freeb = 0, totalb = 0;
    CK(p_cuMemGetInfo(&freeb, &totalb));
    size_t cap = (size_t)2048 << 20;
    if (cap > freeb / 2) cap = freeb / 2;
    size_t bytes = pow2_floor(cap);
    uint64_t nwords = bytes / 8, mask = nwords - 1;
    unsigned blocks = (unsigned)sm_count * 64, threads = 256, total = blocks * threads, iters = 256;
    CUdeviceptr buf = 0, out = 0;
    CK(p_cuMemAlloc(&buf, bytes));
    CK(p_cuMemAlloc(&out, (size_t)total * 8));
    unsigned long long n = nwords;
    void *fa[] = {&buf, &n};
    CK(p_cuLaunchKernel(k_fill_index, (unsigned)sm_count * 32, 1, 1, 256, 1, 1, 0, NULL, fa, NULL));
    unsigned long long m = mask;
    void *ga[] = {&buf, &m, &iters, &out};
    CK(p_cuLaunchKernel(k_gather, blocks, 1, 1, threads, 1, 1, 0, NULL, ga, NULL)); /* warm + check */
    CK(p_cuCtxSynchronize());
    uint64_t *h = malloc((size_t)total * 8);
    if (!h) { fail("malloc gather"); return -1; }
    CK(p_cuMemcpyDtoH(h, out, (size_t)total * 8));
    unsigned probe[4] = {0, 1, total / 2 + 5, total - 1}, bad = 0;
    for (int i = 0; i < 4; i++)
        if (h[probe[i]] != gather_model(probe[i], iters, mask)) bad++;
    printf("BENCH gather check probes=4 mismatches=%u\n", bad);
    if (bad) fail("gather mismatch");
    const int reps = 10;
    double t0 = now_s();
    for (int i = 0; i < reps; i++) CK(p_cuLaunchKernel(k_gather, blocks, 1, 1, threads, 1, 1, 0, NULL, ga, NULL));
    CK(p_cuCtxSynchronize());
    double t = now_s() - t0;
    double accesses = (double)total * iters * reps;
    gather_gbs = accesses * 8.0 / t / 1e9;
    gather_ns = t * 1e9 / accesses;
    printf("BENCH gather table_bytes=%zu threads=%u accesses=%.0f GBps_useful=%.2f ns_per_access=%.4f "
           "(aggregate throughput, not latency)\n", bytes, total, accesses, gather_gbs, gather_ns);
    free(h);
    p_cuMemFree(buf);
    p_cuMemFree(out);
    return 0;
}

/* ---------------- VRAM memtest ---------------- */
static unsigned long memtest_passes_done;
static unsigned long long memtest_bytes, memtest_bad;

static int memtest_run_check(CUdeviceptr buf, unsigned long long n, unsigned mode, uint32_t seed, CUdeviceptr err,
                             uint64_t out[3]) {
    CK(p_cuMemsetD32(err, 0, 6));
    CK(p_cuMemsetD32(err + 8, 0xFFFFFFFFu, 2));
    void *ca[] = {&buf, &n, &mode, &seed, &err};
    CK(p_cuLaunchKernel(k_mt_check, (unsigned)sm_count * 32, 1, 1, 256, 1, 1, 0, NULL, ca, NULL));
    CK(p_cuCtxSynchronize());
    CK(p_cuMemcpyDtoH(out, err, 24));
    return 0;
}

static int memtest_bench(void) {
    unsigned long passes = env_ul("MEMTEST_PASSES", 1);
    if (passes == 0) {
        printf("BENCH memtest skipped (MEMTEST_PASSES=0)\n");
        return 0;
    }
    uint32_t seed0 = (uint32_t)env_ul("MEMTEST_SEED", 0x1234abcdul);
    size_t freeb = 0, totalb = 0;
    CK(p_cuMemGetInfo(&freeb, &totalb));
    size_t bytes = memtest_request(freeb, env_ul("MEMTEST_RESERVE_MB", 300));
    CUdeviceptr buf = 0, err = 0;
    CK(p_cuMemAlloc(&err, 32));
    for (int tries = 0; bytes && tries < 16; tries++) {
        if (p_cuMemAlloc(&buf, bytes) == 0) break;
        buf = 0;
        bytes = bytes > (256u << 20) ? bytes - (256u << 20) : 0;
    }
    if (!buf) {
        printf("BENCH memtest could not allocate (free=%zu)\n", freeb);
        fail("memtest allocation");
        return -1;
    }
    unsigned long long n = bytes / 4;
    unsigned blocks = (unsigned)sm_count * 32;
    printf("BENCH memtest alloc_bytes=%zu free_before=%zu total=%zu passes=%lu\n", bytes, freeb, totalb, passes);

    /* Checker self-test: one deliberately wrong word must give exactly one mismatch. */
    unsigned long long ns = n < (1u << 20) ? n : (1u << 20);
    unsigned mode0 = 0;
    void *sa[] = {&buf, &ns, &mode0, &seed0};
    CK(p_cuLaunchKernel(k_mt_write, blocks, 1, 1, 256, 1, 1, 0, NULL, sa, NULL));
    CK(p_cuCtxSynchronize());
    uint32_t wrong = pat(12345, 0, seed0) ^ 0x00010000u;
    CK(p_cuMemcpyHtoD(buf + 12345 * 4, &wrong, 4));
    uint64_t e[3];
    if (memtest_run_check(buf, ns, 0, seed0, err, e)) return -1;
    int st_ok = e[0] == 1 && e[1] == 12345 && (uint32_t)e[2] == 0x00010000u;
    printf("BENCH memtest checker_selftest count=%llu first=%llu bits=0x%08x %s\n", (unsigned long long)e[0],
           (unsigned long long)e[1], (uint32_t)e[2], st_ok ? "ok" : "BROKEN");
    if (!st_ok) fail("memtest checker self-test");

    for (unsigned long k = 0; k < passes && !g_stop; k++) {
        unsigned mode = MEMTEST_ORDER[k % 5];
        uint32_t seed = seed0 + (uint32_t)k;
        void *wa[] = {&buf, &n, &mode, &seed};
        double t0 = now_s();
        CK(p_cuLaunchKernel(k_mt_write, blocks, 1, 1, 256, 1, 1, 0, NULL, wa, NULL));
        CK(p_cuCtxSynchronize());
        double tw = now_s() - t0;
        t0 = now_s();
        if (memtest_run_check(buf, n, mode, seed, err, e)) return -1;
        double tr = now_s() - t0;
        /* Host spot check: the GPU pattern is the documented one. */
        unsigned long long spots[4] = {0, n / 3, n / 2 + 7, n - 1};
        unsigned spot_bad = 0;
        for (int s = 0; s < 4; s++) {
            uint32_t v = 0;
            CK(p_cuMemcpyDtoH(&v, buf + spots[s] * 4, 4));
            if (v != pat(spots[s], mode, seed)) spot_bad++;
        }
        unsigned temp = 0;
        if (nvml_ok && n_temp) n_temp(nvml_dev, 0, &temp);
        memtest_bad += e[0];
        if (spot_bad && !e[0]) fail("memtest GPU pattern differs from the host model (bench bug, not memory)");
        memtest_bytes += bytes;
        memtest_passes_done++;
        printf("BENCH memtest pass=%lu pattern=%s seed=0x%08x bytes=%zu mismatches=%llu first_bad_word=%lld "
               "flipped_bits=0x%08x host_spot_mismatches=%u write_GBps=%.1f verify_GBps=%.1f temp_c=%u\n",
               k, MEMTEST_NAME[mode], seed, bytes, (unsigned long long)e[0],
               e[0] ? (long long)e[1] : -1LL, (uint32_t)e[2], spot_bad, bytes / tw / 1e9, bytes / tr / 1e9, temp);
    }
    printf("BENCH memtest total_bytes=%llu passes=%lu mismatches=%llu %s\n", memtest_bytes, memtest_passes_done,
           memtest_bad, memtest_bad ? "FAIL" : "ok");
    if (memtest_bad) fail("memtest mismatch");
    p_cuMemFree(buf);
    p_cuMemFree(err);
    return 0;
}
#endif /* !P5000_BENCH_SELFTEST */

#ifdef P5000_BENCH_SELFTEST
#include "pattern_vectors.h"
static int st_fail;
#define T(cond)                                                              \
    do {                                                                     \
        if (!(cond)) {                                                       \
            printf("SELFTEST FAIL line %d: %s\n", __LINE__, #cond);          \
            st_fail++;                                                       \
        }                                                                    \
    } while (0)

int main(void) {
    for (size_t k = 0; k < sizeof PAT_VEC / sizeof PAT_VEC[0]; k++)
        T(pat(PAT_VEC[k].i, PAT_VEC[k].mode, PAT_VEC[k].seed) == PAT_VEC[k].want);
    for (size_t k = 0; k < sizeof GATHER_VEC / sizeof GATHER_VEC[0]; k++)
        T(gather_model(GATHER_VEC[k].gtid, GATHER_VEC[k].iters, GATHER_VEC[k].mask) == GATHER_VEC[k].want);
    for (size_t k = 0; k < sizeof SOAK_VEC / sizeof SOAK_VEC[0]; k++)
        T(soak_model(SOAK_VEC[k].gtid, SOAK_VEC[k].iters, SOAK_VEC[k].seed) == SOAK_VEC[k].want);
    for (size_t k = 0; k < sizeof INT8_VEC / sizeof INT8_VEC[0]; k++)
        T(int8_model(INT8_VEC[k].gtid, INT8_VEC[k].iters, INT8_VEC[k].seed) == INT8_VEC[k].want);
    T(dp4a_model(0x807F01FFu, 0x80FF02FFu, 5, 1) == (uint32_t)(5 + 16384 - 127 + 2 + 1));
    T(dp4a_model(0x807F01FFu, 0x80FF02FFu, 5, 0) == 5u + 16384u + 32385u + 2u + 65025u);
    /* walking patterns cover all 32 bits once per 32 words; random differs per seed */
    uint32_t or1 = 0, and0 = 0xFFFFFFFFu;
    for (uint64_t i = 64; i < 96; i++) or1 |= pat(i, 2, 0), and0 &= pat(i, 3, 0);
    T(or1 == 0xFFFFFFFFu && and0 == 0);
    T(pat(5, 4, 1) != pat(5, 4, 2));
    T(pat((1ull << 32) + 5, 0, 0) == 5 && pat((1ull << 32) + 5, 4, 0) != pat(5, 4, 0));
    /* every pass order slot names its pattern */
    for (int k = 0; k < 5; k++) T(MEMTEST_ORDER[k] < 5);
    T(strcmp(MEMTEST_NAME[MEMTEST_ORDER[0]], "random") == 0);
    /* sizes */
    T(memtest_request((size_t)16000 << 20, 300) == ((size_t)15700 << 20));
    T(memtest_request((size_t)300 << 20, 300) == 0);
    T(memtest_request(((size_t)1000 << 20) + 12345, 300) == ((size_t)700 << 20));
    T(pow2_floor((size_t)2048 << 20) == ((size_t)2048 << 20) && pow2_floor((size_t)3000 << 20) == ((size_t)2048 << 20));
    setenv("X_TEST", "7", 1);
    T(env_ul("X_TEST", 1) == 7);
    setenv("X_TEST", "0x10", 1);
    T(env_ul("X_TEST", 1) == 16);
    setenv("X_TEST", "abc", 1);
    T(env_ul("X_TEST", 1) == 1);
    T(env_ul("X_UNSET_VAR", 3) == 3);
    printf("SELFTEST %s (%d failures)\n", st_fail ? "FAIL" : "PASS", st_fail);
    return st_fail ? 1 : 0;
}
#else
int main(int argc, char **argv) {
    const char *bdf = argc > 1 && argv[1][0] ? argv[1] : NULL;
    setvbuf(stdout, NULL, _IOLBF, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_stop;
    sa.sa_flags = SA_RESETHAND;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (!lib) {
        printf("BENCH FATAL dlopen libcuda.so.1: %s\n", dlerror());
        printf("{\"bench\":\"p5000-bench\",\"passed\":false,\"error\":\"no libcuda\"}\n");
        return 2;
    }
    p_cuInit = sym("cuInit");
    p_cuDriverGetVersion = sym("cuDriverGetVersion");
    p_cuDeviceGetCount = sym("cuDeviceGetCount");
    p_cuDeviceGet = sym("cuDeviceGet");
    p_cuDeviceGetByPCIBusId = sym("cuDeviceGetByPCIBusId");
    p_cuDeviceGetPCIBusId = sym("cuDeviceGetPCIBusId");
    p_cuDeviceGetName = sym("cuDeviceGetName");
    p_cuDeviceGetAttribute = sym("cuDeviceGetAttribute");
    p_cuDeviceTotalMem = sym("cuDeviceTotalMem_v2");
    p_cuDevicePrimaryCtxRetain = sym("cuDevicePrimaryCtxRetain");
    p_cuDevicePrimaryCtxRelease = sym("cuDevicePrimaryCtxRelease_v2");
    p_cuCtxSetCurrent = sym("cuCtxSetCurrent");
    p_cuCtxSynchronize = sym("cuCtxSynchronize");
    p_cuModuleLoadData = sym("cuModuleLoadData");
    p_cuModuleLoadDataEx = sym("cuModuleLoadDataEx");
    p_cuModuleGetFunction = sym("cuModuleGetFunction");
    p_cuModuleUnload = sym("cuModuleUnload");
    p_cuMemAlloc = sym("cuMemAlloc_v2");
    p_cuMemFree = sym("cuMemFree_v2");
    p_cuMemAllocHost = sym("cuMemAllocHost_v2");
    p_cuMemFreeHost = sym("cuMemFreeHost");
    p_cuMemcpyHtoD = sym("cuMemcpyHtoD_v2");
    p_cuMemcpyDtoH = sym("cuMemcpyDtoH_v2");
    p_cuMemcpyDtoD = sym("cuMemcpyDtoD_v2");
    p_cuMemsetD32 = sym("cuMemsetD32_v2");
    p_cuMemGetInfo = sym("cuMemGetInfo_v2");
    p_cuLaunchKernel = sym("cuLaunchKernel");
    p_cuGetErrorName = sym("cuGetErrorName");

    int cubin_ok = 0, ptx_ok = 0, ccmaj = 0, ccmin = 0, clk_khz = 0, memclk_khz = 0, busw = 0, drv = 0;
    char name[128] = "?", busid[32] = "?";
    double t_init = now_s();
    int rc = -1;
    do {
        CUresult r = p_cuInit(0);
        printf("BENCH cuInit rc=%d %s init_ms=%.1f\n", r, errname(r), (now_s() - t_init) * 1e3);
        if (r) { fail("cuInit"); break; }
        p_cuDriverGetVersion(&drv);
        int count = 0;
        p_cuDeviceGetCount(&count);
        CUdevice dev = 0;
        r = bdf ? p_cuDeviceGetByPCIBusId(&dev, bdf) : p_cuDeviceGet(&dev, 0);
        if (r) { printf("BENCH device lookup rc=%d %s (count=%d)\n", r, errname(r), count); fail("device lookup"); break; }
        size_t mem = 0;
        p_cuDeviceGetName(name, sizeof name, dev);
        p_cuDeviceGetPCIBusId(busid, sizeof busid, dev);
        p_cuDeviceTotalMem(&mem, dev);
        p_cuDeviceGetAttribute(&ccmaj, 75, dev);
        p_cuDeviceGetAttribute(&ccmin, 76, dev);
        p_cuDeviceGetAttribute(&sm_count, 16, dev);
        p_cuDeviceGetAttribute(&clk_khz, 13, dev);
        p_cuDeviceGetAttribute(&memclk_khz, 36, dev);
        p_cuDeviceGetAttribute(&busw, 37, dev);
        printf("BENCH device name=\"%s\" bus=%s cc=%d.%d sms=%d mem_MiB=%zu attr_clock_khz=%d attr_mem_clock_khz=%d "
               "bus_width=%d driver_api=%d devices=%d\n",
               name, busid, ccmaj, ccmin, sm_count, mem >> 20, clk_khz, memclk_khz, busw, drv, count);
        if (ccmaj != 6 || ccmin != 1) printf("BENCH WARN expected compute capability 6.1\n");
        nvml_open(bdf ? busid : NULL);
        nvml_sample("idle_before");
        hwmon_sample("idle_before");
        CUcontext ctx = NULL;
        double t_ctx = now_s();
        r = p_cuDevicePrimaryCtxRetain(&ctx, dev);
        if (r) { printf("BENCH ctx rc=%d %s\n", r, errname(r)); fail("context create"); break; }
        p_cuCtxSetCurrent(ctx);
        printf("BENCH context ok ctx_ms=%.1f\n", (now_s() - t_ctx) * 1e3);
        if (load_modules(&cubin_ok, &ptx_ok)) break;
        if (smoke()) break;
        if (fma_bench()) break;
        if (spin_bench()) break;
        if (core_soak()) break;
        if (bw_bench()) break;
        if (stream_bench()) break;
        if (gather_bench()) break;
        if (memtest_bench()) break;
        nvml_sample("idle_after");
        hwmon_sample("idle_after");
        if (mod_cubin) p_cuModuleUnload(mod_cubin);
        if (mod_ptx) p_cuModuleUnload(mod_ptx);
        p_cuDevicePrimaryCtxRelease(dev);
        rc = 0;
    } while (0);
    int passed = (rc == 0 && !g_fail);
    printf("{\"bench\":\"p5000-bench\",\"passed\":%s,\"device\":\"%s\",\"bus\":\"%s\",\"cc\":\"%d.%d\",\"sms\":%d,"
           "\"cubin_sm61_ok\":%s,\"ptx_jit_ok\":%s,\"fma_gflops\":%.1f,\"implied_sm_mhz\":%.1f,"
           "\"sm_mhz_clock64_globaltimer\":%.1f,\"spin_sm_mhz_host_wall\":%.1f,\"spin_sm_mhz_globaltimer\":%.1f,"
           "\"dtod_ce_GBps\":%.1f,\"dtod_kernel_GBps\":%.1f,\"h2d_pinned_GBps\":%.2f,\"d2h_pinned_GBps\":%.2f,"
           "\"h2d_pageable_GBps\":%.2f,\"d2h_pageable_GBps\":%.2f,\"read_GBps\":%.1f,\"write_GBps\":%.1f,"
           "\"gather_GBps\":%.2f,\"gather_ns_per_access\":%.4f,\"memtest_passes\":%lu,\"memtest_bytes\":%llu,"
           "\"memtest_mismatches\":%llu,\"core_soak_seconds\":%.1f,\"core_soak_values\":%llu,"
           "\"core_soak_mismatches\":%llu,\"core_soak_min_sm_mhz\":%.0f,\"core_soak_avg_sm_mhz\":%.1f,"
           "\"core_soak_mode\":\"%s\",\"core_soak_avg_power_w\":%.1f,\"core_soak_max_power_w\":%.1f,"
           "\"stopped_early\":%s,\"error\":\"%s\"}\n",
           passed ? "true" : "false", name, busid, ccmaj, ccmin, sm_count, cubin_ok ? "true" : "false",
           ptx_ok ? "true" : "false", best_gflops, best_gflops * 1e3 / (2.0 * sm_count * 128.0), fma_sm_mhz_gt,
           spin_mhz_host, spin_mhz_gt, d2d_copy_gbs, d2d_kernel_gbs, h2d_pinned, d2h_pinned, h2d_pageable,
           d2h_pageable, stream_read_gbs, stream_write_gbs, gather_gbs, gather_ns, memtest_passes_done, memtest_bytes,
           memtest_bad, soak_seconds, soak_values, soak_bad, soak_min_mhz, soak_avg_mhz, soak_mode, soak_avg_w, soak_max_w, g_stop ? "true" : "false", g_failmsg);
    return passed ? 0 : 1;
}
#endif /* P5000_BENCH_SELFTEST */
