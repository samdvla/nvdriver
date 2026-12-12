/* Two-card check before any model runs: peer access, allocations after enabling it, peer copy and a
 * kernel on card A reading/writing card B. Every result is verified. Exit 0 only if all pass. */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef int R; typedef unsigned long long P; typedef void *H;
#define F(ret, name, args) static ret (*name) args
F(R, cuInit, (unsigned)); F(R, cuDeviceGet, (int *, int)); F(R, cuDeviceGetCount, (int *));
F(R, cuCtxCreate_v2, (H *, unsigned, int)); F(R, cuCtxSetCurrent, (H)); F(R, cuCtxEnablePeerAccess, (H, unsigned));
F(R, cuCtxDisablePeerAccess, (H)); F(R, cuDeviceCanAccessPeer, (int *, int, int)); F(R, cuMemAlloc_v2, (P *, size_t)); F(R, cuMemFree_v2, (P));
F(R, cuMemsetD32_v2, (P, unsigned, size_t)); F(R, cuMemcpyDtoH_v2, (void *, P, size_t)); F(R, cuMemcpyHtoD_v2, (P, const void *, size_t));
F(R, cuMemcpyPeer, (P, H, P, H, size_t)); F(R, cuCtxSynchronize, (void)); F(R, cuModuleLoadData, (H *, const void *));
F(R, cuModuleGetFunction, (H *, H, const char *)); F(R, cuLaunchKernel, (H, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, H, void **, void **));
static const char ptx[] = ".version 6.0\n.target sm_61\n.address_size 64\n"
".visible .entry xfer(.param .u64 d, .param .u64 s, .param .u32 k){\n.reg .u64 %a,%b,%o;\n.reg .u32 %t,%n,%c,%i,%v,%kk;\n"
"ld.param.u64 %a,[d];\nld.param.u64 %b,[s];\nld.param.u32 %kk,[k];\nmov.u32 %t,%tid.x;\nmov.u32 %n,%ntid.x;\nmov.u32 %c,%ctaid.x;\n"
"mad.lo.u32 %i,%c,%n,%t;\nmul.wide.u32 %o,%i,4;\nadd.u64 %a,%a,%o;\nadd.u64 %b,%b,%o;\nld.global.u32 %v,[%b];\nadd.u32 %v,%v,%kk;\nst.global.u32 [%a],%v;\nret;\n}\n";
static int bad;
#define CK(x) do { R r_ = (x); if (r_) { printf("P2P FAIL %s rc=%d\n", #x, r_); fflush(stdout); return 1; } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static unsigned pat(size_t i) { return (unsigned)(i * 2654435761u) ^ 0x5a5a1234u; }
static void verify(const char *what, const unsigned *h, size_t n, unsigned add) {
    size_t m = 0; for (size_t i = 0; i < n; i++) m += h[i] != pat(i) + add;
    printf("P2P verify %-28s words=%zu mismatches=%zu\n", what, n, m); bad |= m != 0; fflush(stdout);
}
int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    H l = dlopen("libcuda.so.1", RTLD_NOW); if (!l) { printf("P2P FAIL dlopen\n"); return 1; }
#define S(n) if (!(*(void **)&n = dlsym(l, #n))) { printf("P2P FAIL dlsym %s\n", #n); return 1; }
    S(cuInit) S(cuDeviceGet) S(cuDeviceGetCount) S(cuCtxCreate_v2) S(cuCtxSetCurrent) S(cuCtxEnablePeerAccess) S(cuCtxDisablePeerAccess)
    S(cuDeviceCanAccessPeer) S(cuMemAlloc_v2) S(cuMemFree_v2) S(cuMemsetD32_v2) S(cuMemcpyDtoH_v2) S(cuMemcpyHtoD_v2) S(cuMemcpyPeer)
    S(cuCtxSynchronize) S(cuModuleLoadData) S(cuModuleGetFunction) S(cuLaunchKernel)
    const size_t B = 64u << 20, N = B / 4; int cnt = 0, d[2]; H c[2], mod[2], fn[2]; P a[2], b[2], late[2];
    CK(cuInit(0)); CK(cuDeviceGetCount(&cnt)); printf("P2P devices=%d\n", cnt); if (cnt < 2) { printf("P2P FAIL need two devices\n"); return 1; }
    unsigned *src = malloc(B), *out = malloc(B); if (!src || !out) return 1;
    for (size_t i = 0; i < N; i++) src[i] = pat(i);
    for (int i = 0; i < 2; i++) { CK(cuDeviceGet(&d[i], i)); CK(cuCtxCreate_v2(&c[i], 0, d[i])); CK(cuMemAlloc_v2(&a[i], B)); CK(cuMemAlloc_v2(&b[i], B));
        CK(cuMemcpyHtoD_v2(a[i], src, B)); CK(cuMemsetD32_v2(b[i], 0, N)); CK(cuModuleLoadData(&mod[i], ptx)); CK(cuModuleGetFunction(&fn[i], mod[i], "xfer")); }
    int can[2] = {0, 0}; CK(cuDeviceCanAccessPeer(&can[0], d[0], d[1])); CK(cuDeviceCanAccessPeer(&can[1], d[1], d[0])); printf("P2P can_access 0->1=%d 1->0=%d\n", can[0], can[1]);
    for (int i = 0; i < 2; i++) { int o = !i; char w[40]; CK(cuCtxSetCurrent(c[o])); CK(cuMemsetD32_v2(b[o], 0, N)); CK(cuCtxSynchronize()); CK(cuCtxSetCurrent(c[i]));
        double t = now(); for (int r = 0; r < 20; r++) CK(cuMemcpyPeer(b[o], c[o], a[i], c[i], B)); CK(cuCtxSynchronize()); t = now() - t;
        printf("P2P copy %d->%d peer_access=off GBps=%.2f\n", i, o, 20.0 * B / t / 1e9); CK(cuCtxSetCurrent(c[o])); CK(cuCtxSynchronize()); CK(cuMemcpyDtoH_v2(out, b[o], B)); sprintf(w, "staged copy %d->%d", i, o); verify(w, out, N, 0); }
    if (!can[0] || !can[1]) { printf("P2P RESULT direct peer access NOT AVAILABLE\n"); return bad ? 1 : 2; }
    for (int i = 0; i < 2; i++) { CK(cuCtxSetCurrent(c[i])); CK(cuCtxEnablePeerAccess(c[!i], 0)); }
    printf("P2P peer access enabled both ways\n");
    for (int i = 0; i < 2; i++) { char w[40]; CK(cuCtxSetCurrent(c[i])); CK(cuMemAlloc_v2(&late[i], B)); CK(cuMemcpyHtoD_v2(late[i], src, B)); CK(cuMemcpyDtoH_v2(out, late[i], B)); sprintf(w, "alloc after enable card %d", i); verify(w, out, N, 0); }
    for (int i = 0; i < 2; i++) { int o = !i; char w[40]; CK(cuCtxSetCurrent(c[o])); CK(cuMemsetD32_v2(b[o], 0, N)); CK(cuCtxSynchronize()); CK(cuCtxSetCurrent(c[i]));
        double t = now(); for (int r = 0; r < 20; r++) CK(cuMemcpyPeer(b[o], c[o], a[i], c[i], B)); CK(cuCtxSynchronize()); t = now() - t;
        printf("P2P copy %d->%d peer_access=on GBps=%.2f\n", i, o, 20.0 * B / t / 1e9); CK(cuCtxSetCurrent(c[o])); CK(cuCtxSynchronize()); CK(cuMemcpyDtoH_v2(out, b[o], B)); sprintf(w, "direct copy %d->%d", i, o); verify(w, out, N, 0); }
    for (int i = 0; i < 2; i++) for (int wr = 0; wr < 2; wr++) { int o = !i; char w[40]; unsigned k = 7 + i * 2 + wr; P dst = wr ? late[o] : b[i], s = wr ? a[i] : a[o]; void *args[] = {&dst, &s, &k};
        CK(cuCtxSetCurrent(c[i])); double t = now(); for (int r = 0; r < 20; r++) CK(cuLaunchKernel(fn[i], (unsigned)(N / 256), 1, 1, 256, 1, 1, 0, 0, args, 0)); CK(cuCtxSynchronize()); t = now() - t;
        CK(cuCtxSetCurrent(c[wr ? o : i])); CK(cuMemcpyDtoH_v2(out, dst, B)); sprintf(w, "kernel %d %s card %d", i, wr ? "writes" : "reads", o); printf("P2P %s GBps=%.2f\n", w, 20.0 * B / t / 1e9); verify(w, out, N, k); }
    for (int i = 0; i < 2; i++) { CK(cuCtxSetCurrent(c[i])); CK(cuCtxDisablePeerAccess(c[!i])); CK(cuMemFree_v2(a[i])); CK(cuMemFree_v2(b[i])); CK(cuMemFree_v2(late[i])); }
    printf("P2P RESULT %s\n", bad ? "DATA MISMATCH" : "PASS"); return bad;
}
