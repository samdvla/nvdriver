#!/usr/bin/env python3
"""Writes kernels.ptx (PTX ISA 6.0, sm_61) for p5000-bench. Hand-written, no nvcc needed."""
import sys

FMA_CHAINS = 8
FMA_UNROLL = 4  # 8 chains x 4 = 32 FMA per loop trip

head = """.version 6.0
.target sm_61
.address_size 64

// out[i] = (i * 0x9E3779B1) ^ seed
.visible .entry vfill(.param .u64 p_out, .param .u32 p_n, .param .u32 p_seed)
{
    .reg .pred %p<2>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<5>;
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_seed];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra VF_DONE;
    mul.lo.u32 %r7, %r6, 0x9E3779B1;
    xor.b32 %r8, %r7, %r2;
    cvta.to.global.u64 %rd2, %rd1;
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r8;
VF_DONE:
    ret;
}

// y[i] = a * x[i] + y[i], rounded as separate mul and add (bit-exact vs host)
.visible .entry saxpy(.param .f32 p_a, .param .u64 p_x, .param .u64 p_y, .param .u32 p_n)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .f32 %f<6>;
    .reg .b64 %rd<8>;
    ld.param.f32 %f1, [p_a];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra SX_DONE;
    cvta.to.global.u64 %rd3, %rd1;
    cvta.to.global.u64 %rd4, %rd2;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd3, %rd5;
    add.u64 %rd7, %rd4, %rd5;
    ld.global.f32 %f2, [%rd6];
    ld.global.f32 %f3, [%rd7];
    mul.rn.f32 %f4, %f1, %f2;
    add.rn.f32 %f5, %f4, %f3;
    st.global.f32 [%rd7], %f5;
SX_DONE:
    ret;
}

// Block of 256 threads: shared-memory tree sum of in[], atomically added into out[0].
.visible .entry reduce_sum(.param .u64 p_in, .param .u64 p_out, .param .u32 p_n)
{
    .shared .align 4 .u32 sdata[256];
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r1, [p_n];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    mov.u32 %r6, 0;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra RS_STORE;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u32 %r6, [%rd4];
RS_STORE:
    mov.u32 %r7, sdata;
    shl.b32 %r8, %r4, 2;
    add.u32 %r9, %r7, %r8;
    st.shared.u32 [%r9], %r6;
    bar.sync 0;
    mov.u32 %r10, 128;
RS_LOOP:
    setp.ge.u32 %p2, %r4, %r10;
    @%p2 bra RS_SKIP;
    shl.b32 %r11, %r10, 2;
    add.u32 %r12, %r9, %r11;
    ld.shared.u32 %r13, [%r12];
    ld.shared.u32 %r14, [%r9];
    add.u32 %r14, %r14, %r13;
    st.shared.u32 [%r9], %r14;
RS_SKIP:
    bar.sync 0;
    shr.u32 %r10, %r10, 1;
    setp.ne.u32 %p3, %r10, 0;
    @%p3 bra RS_LOOP;
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra RS_DONE;
    ld.shared.u32 %r15, [%r7];
    atom.global.add.u32 %r13, [%rd2], %r15;
RS_DONE:
    ret;
}

// Grid-stride 16-byte copy (SM-driven bandwidth).
.visible .entry copy_f4(.param .u64 p_src, .param .u64 p_dst, .param .u64 p_n4)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .f32 %f<5>;
    .reg .b64 %rd<12>;
    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u64 %rd3, [p_n4];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;
    cvt.u64.u32 %rd5, %r3;
    mad.wide.u32 %rd4, %r1, %r2, %rd5;
    mul.wide.u32 %rd6, %r2, %r4;
CP_LOOP:
    setp.ge.u64 %p1, %rd4, %rd3;
    @%p1 bra CP_DONE;
    shl.b64 %rd7, %rd4, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd8];
    add.u64 %rd9, %rd2, %rd7;
    st.global.v4.f32 [%rd9], {%f1, %f2, %f3, %f4};
    add.u64 %rd4, %rd4, %rd6;
    bra.uni CP_LOOP;
CP_DONE:
    ret;
}

// Thread 0 of each block spins for p_cycles SM clocks; records (clock64 delta, globaltimer ns delta).
.visible .entry spin_clock(.param .u64 p_out, .param .u64 p_cycles)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<12>;
    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_cycles];
    cvta.to.global.u64 %rd1, %rd1;
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra SC_DONE;
    mov.u64 %rd3, %globaltimer;
    mov.u64 %rd4, %clock64;
SC_SPIN:
    mov.u64 %rd5, %clock64;
    sub.u64 %rd6, %rd5, %rd4;
    setp.lt.u64 %p1, %rd6, %rd2;
    @%p1 bra SC_SPIN;
    mov.u64 %rd7, %globaltimer;
    sub.u64 %rd8, %rd7, %rd3;
    mov.u32 %r2, %ctaid.x;
    mul.wide.u32 %rd9, %r2, 16;
    add.u64 %rd10, %rd1, %rd9;
    st.global.u64 [%rd10], %rd6;
    st.global.u64 [%rd10+8], %rd8;
SC_DONE:
    ret;
}
"""

fma = []
fma.append("""
// FP32 FMA throughput: %d independent chains x %d unroll per trip. out[gtid] = sum of chains.
// Thread 0 of each block also writes (clock64 delta, globaltimer ns delta) to p_clk[block].
.visible .entry fma_burn(.param .u64 p_out, .param .u64 p_clk, .param .u32 p_iters)
{
    .reg .pred %%p<3>;
    .reg .b32 %%r<10>;
    .reg .f32 %%f<24>;
    .reg .b64 %%rd<16>;
    ld.param.u64 %%rd1, [p_out];
    ld.param.u64 %%rd2, [p_clk];
    ld.param.u32 %%r1, [p_iters];
    cvta.to.global.u64 %%rd1, %%rd1;
    cvta.to.global.u64 %%rd2, %%rd2;
    mov.u32 %%r2, %%ctaid.x;
    mov.u32 %%r3, %%ntid.x;
    mov.u32 %%r4, %%tid.x;
    mad.lo.u32 %%r5, %%r2, %%r3, %%r4;
    mov.u64 %%rd3, %%globaltimer;
    mov.u64 %%rd4, %%clock64;
    cvt.rn.f32.u32 %%f20, %%r5;
    mul.rn.f32 %%f20, %%f20, 0f33800000;
    mov.f32 %%f21, 0f3F7FFFEF;
    mov.f32 %%f22, 0f358637BD;
""" % (FMA_CHAINS, FMA_UNROLL))
for k in range(FMA_CHAINS):
    # distinct start values 1.0 + k/8 + tid*2^-24
    fma.append("    add.rn.f32 %%f%d, %%f20, 0f%08X;" % (k + 1, [0x3F800000, 0x3F900000, 0x3FA00000, 0x3FB00000,
                                                          0x3FC00000, 0x3FD00000, 0x3FE00000, 0x3FF00000][k]))
fma.append("    mov.u32 %r6, 0;")
fma.append("    setp.eq.u32 %p1, %r1, 0;")
fma.append("    @%p1 bra FB_END;")
fma.append("FB_LOOP:")
for _ in range(FMA_UNROLL):
    for k in range(FMA_CHAINS):
        fma.append("    fma.rn.f32 %%f%d, %%f%d, %%f21, %%f22;" % (k + 1, k + 1))
fma.append("    add.u32 %r6, %r6, 1;")
fma.append("    setp.lt.u32 %p1, %r6, %r1;")
fma.append("    @%p1 bra FB_LOOP;")
fma.append("FB_END:")
fma.append("    add.rn.f32 %f9, %f1, %f2;")
fma.append("    add.rn.f32 %f10, %f3, %f4;")
fma.append("    add.rn.f32 %f11, %f5, %f6;")
fma.append("    add.rn.f32 %f12, %f7, %f8;")
fma.append("    add.rn.f32 %f13, %f9, %f10;")
fma.append("    add.rn.f32 %f14, %f11, %f12;")
fma.append("    add.rn.f32 %f15, %f13, %f14;")
fma.append("""    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;
    st.global.f32 [%rd6], %f15;
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra FB_DONE;
    mov.u64 %rd7, %clock64;
    mov.u64 %rd8, %globaltimer;
    sub.u64 %rd9, %rd7, %rd4;
    sub.u64 %rd10, %rd8, %rd3;
    mul.wide.u32 %rd11, %r2, 16;
    add.u64 %rd12, %rd2, %rd11;
    st.global.u64 [%rd12], %rd9;
    st.global.u64 [%rd12+8], %rd10;
FB_DONE:
    ret;
}
""")

# ---------------------------------------------------------------------------------------------
# Memory tests and memory-bound throughput kernels (added for the MCLK overclock work).
# All are grid-stride loops over a 64-bit index i = ctaid.x * ntid.x + tid.x, step ntid * nctaid.
# ---------------------------------------------------------------------------------------------

GRID_PROLOGUE = """    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;
    cvt.u64.u32 %rd30, %r3;
    mad.wide.u32 %rd10, %r1, %r2, %rd30;
    mul.wide.u32 %rd11, %r2, %r4;
"""


def pattern(idx, mode, seed, out):
    """32-bit test word for word index `idx` (b64 reg); same as pat() in p5000-bench.c.
    mode 0: lo32(i)  1: ~lo32(i)  2: 1 << (i & 31)  3: ~(1 << (i & 31))
    4: lowbias32(lo32(i) ^ hi32(i) * 0x9E3779B9 ^ seed)"""
    return """    cvt.u32.u64 %%r40, %(i)s;
    shr.u64 %%rd40, %(i)s, 32;
    cvt.u32.u64 %%r41, %%rd40;
    not.b32 %%r42, %%r40;
    and.b32 %%r43, %%r40, 31;
    mov.u32 %%r44, 1;
    shl.b32 %%r45, %%r44, %%r43;
    not.b32 %%r46, %%r45;
    mul.lo.u32 %%r47, %%r41, 0x9E3779B9;
    xor.b32 %%r47, %%r47, %%r40;
    xor.b32 %%r47, %%r47, %(s)s;
    shr.u32 %%r48, %%r47, 16;
    xor.b32 %%r47, %%r47, %%r48;
    mul.lo.u32 %%r47, %%r47, 0x7FEB352D;
    shr.u32 %%r48, %%r47, 15;
    xor.b32 %%r47, %%r47, %%r48;
    mul.lo.u32 %%r47, %%r47, 0x846CA68B;
    shr.u32 %%r48, %%r47, 16;
    xor.b32 %%r47, %%r47, %%r48;
    mov.b32 %(o)s, %%r47;
    setp.eq.u32 %%p5, %(m)s, 0;
    selp.b32 %(o)s, %%r40, %(o)s, %%p5;
    setp.eq.u32 %%p5, %(m)s, 1;
    selp.b32 %(o)s, %%r42, %(o)s, %%p5;
    setp.eq.u32 %%p5, %(m)s, 2;
    selp.b32 %(o)s, %%r45, %(o)s, %%p5;
    setp.eq.u32 %%p5, %(m)s, 3;
    selp.b32 %(o)s, %%r46, %(o)s, %%p5;
""" % {"i": idx, "m": mode, "s": seed, "o": out}


REGS = """    .reg .pred %p<8>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<64>;
"""

extra = []
extra.append("""
// buf[i] = pattern(i, mode, seed) for i < n (32-bit words).
.visible .entry memtest_write(.param .u64 p_buf, .param .u64 p_n, .param .u32 p_mode, .param .u32 p_seed)
{
""" + REGS + """    ld.param.u64 %rd1, [p_buf];
    ld.param.u64 %rd2, [p_n];
    ld.param.u32 %r10, [p_mode];
    ld.param.u32 %r11, [p_seed];
    cvta.to.global.u64 %rd1, %rd1;
""" + GRID_PROLOGUE + """MW_LOOP:
    setp.ge.u64 %p1, %rd10, %rd2;
    @%p1 bra MW_DONE;
""" + pattern("%rd10", "%r10", "%r11", "%r20") + """    shl.b64 %rd12, %rd10, 2;
    add.u64 %rd13, %rd1, %rd12;
    st.global.u32 [%rd13], %r20;
    add.u64 %rd10, %rd10, %rd11;
    bra.uni MW_LOOP;
MW_DONE:
    ret;
}

// Re-reads every word uncached (ld.cv) and compares with pattern(i). On a mismatch:
// err[0] += 1 (u64), err[1] = min(err[1], i) (u64), err[2] |= observed ^ expected (u32).
.visible .entry memtest_check(.param .u64 p_buf, .param .u64 p_n, .param .u32 p_mode, .param .u32 p_seed,
                              .param .u64 p_err)
{
""" + REGS + """    ld.param.u64 %rd1, [p_buf];
    ld.param.u64 %rd2, [p_n];
    ld.param.u32 %r10, [p_mode];
    ld.param.u32 %r11, [p_seed];
    ld.param.u64 %rd3, [p_err];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd3, %rd3;
""" + GRID_PROLOGUE + """MC_LOOP:
    setp.ge.u64 %p1, %rd10, %rd2;
    @%p1 bra MC_DONE;
""" + pattern("%rd10", "%r10", "%r11", "%r20") + """    shl.b64 %rd12, %rd10, 2;
    add.u64 %rd13, %rd1, %rd12;
    ld.global.cv.u32 %r21, [%rd13];
    setp.eq.u32 %p2, %r21, %r20;
    @%p2 bra MC_NEXT;
    xor.b32 %r22, %r21, %r20;
    atom.global.add.u64 %rd14, [%rd3], 1;
    atom.global.min.u64 %rd15, [%rd3+8], %rd10;
    atom.global.or.b32 %r23, [%rd3+16], %r22;
MC_NEXT:
    add.u64 %rd10, %rd10, %rd11;
    bra.uni MC_LOOP;
MC_DONE:
    ret;
}

// buf[i] = i (64-bit words), the table gather_u64 reads.
.visible .entry fill_index_u64(.param .u64 p_buf, .param .u64 p_n)
{
""" + REGS + """    ld.param.u64 %rd1, [p_buf];
    ld.param.u64 %rd2, [p_n];
    cvta.to.global.u64 %rd1, %rd1;
""" + GRID_PROLOGUE + """FI_LOOP:
    setp.ge.u64 %p1, %rd10, %rd2;
    @%p1 bra FI_DONE;
    shl.b64 %rd12, %rd10, 3;
    add.u64 %rd13, %rd1, %rd12;
    st.global.u64 [%rd13], %rd10;
    add.u64 %rd10, %rd10, %rd11;
    bra.uni FI_LOOP;
FI_DONE:
    ret;
}
""")

# gather_u64: per thread s = (gtid + 1) * 0x9E3779B97F4A7C15; per access s = s * A + C,
# idx = (s >> 24) & mask, acc += buf[idx]. p_iters must be a multiple of 4. out[gtid] = acc.
g = ["""
.visible .entry gather_u64(.param .u64 p_buf, .param .u64 p_mask, .param .u32 p_iters, .param .u64 p_out)
{
""" + REGS + """    ld.param.u64 %rd1, [p_buf];
    ld.param.u64 %rd2, [p_mask];
    ld.param.u32 %r10, [p_iters];
    ld.param.u64 %rd3, [p_out];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd3, %rd3;
""" + GRID_PROLOGUE + """    add.u64 %rd20, %rd10, 1;
    mul.lo.u64 %rd20, %rd20, 0x9E3779B97F4A7C15;
    mov.u64 %rd21, 0;
    mov.u32 %r12, 0;
GA_LOOP:
    setp.ge.u32 %p1, %r12, %r10;
    @%p1 bra GA_DONE;
"""]
for k in range(4):
    g.append("""    mad.lo.u64 %%rd20, %%rd20, 6364136223846793005, 1442695040888963407;
    shr.u64 %%rd%(t)d, %%rd20, 24;
    and.b64 %%rd%(t)d, %%rd%(t)d, %%rd2;
    shl.b64 %%rd%(t)d, %%rd%(t)d, 3;
    add.u64 %%rd%(t)d, %%rd1, %%rd%(t)d;
    ld.global.u64 %%rd%(v)d, [%%rd%(t)d];
""" % {"t": 22 + k, "v": 26 + k})
g.append("""    add.u64 %rd21, %rd21, %rd26;
    add.u64 %rd21, %rd21, %rd27;
    add.u64 %rd21, %rd21, %rd28;
    add.u64 %rd21, %rd21, %rd29;
    add.u32 %r12, %r12, 4;
    bra.uni GA_LOOP;
GA_DONE:
    shl.b64 %rd12, %rd10, 3;
    add.u64 %rd13, %rd3, %rd12;
    st.global.u64 [%rd13], %rd21;
    ret;
}

// Streaming read: acc += the four words of every 16-byte vector; out[gtid] = acc (u32).
.visible .entry read_sum_v4(.param .u64 p_src, .param .u64 p_n4, .param .u64 p_out)
{
""" + REGS + """    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_n4];
    ld.param.u64 %rd3, [p_out];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd3, %rd3;
""" + GRID_PROLOGUE + """    mov.u32 %r20, 0;
    mov.u64 %rd20, %rd10;
RD_LOOP:
    setp.ge.u64 %p1, %rd20, %rd2;
    @%p1 bra RD_DONE;
    shl.b64 %rd12, %rd20, 4;
    add.u64 %rd13, %rd1, %rd12;
    ld.global.v4.u32 {%r21, %r22, %r23, %r24}, [%rd13];
    add.u32 %r20, %r20, %r21;
    add.u32 %r20, %r20, %r22;
    add.u32 %r20, %r20, %r23;
    add.u32 %r20, %r20, %r24;
    add.u64 %rd20, %rd20, %rd11;
    bra.uni RD_LOOP;
RD_DONE:
    shl.b64 %rd14, %rd10, 2;
    add.u64 %rd15, %rd3, %rd14;
    st.global.u32 [%rd15], %r20;
    ret;
}

// Streaming write: every 16-byte vector = {v, v, v, v}.
.visible .entry fill_v4(.param .u64 p_dst, .param .u64 p_n4, .param .u32 p_val)
{
""" + REGS + """    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_n4];
    ld.param.u32 %r20, [p_val];
    cvta.to.global.u64 %rd1, %rd1;
""" + GRID_PROLOGUE + """FV_LOOP:
    setp.ge.u64 %p1, %rd10, %rd2;
    @%p1 bra FV_DONE;
    shl.b64 %rd12, %rd10, 4;
    add.u64 %rd13, %rd1, %rd12;
    st.global.v4.u32 [%rd13], {%r20, %r20, %r20, %r20};
    add.u64 %rd10, %rd10, %rd11;
    bra.uni FV_LOOP;
FV_DONE:
    ret;
}
""")
extra.append("".join(g))


# core_soak: core-clock error detector. 4 independent chains per thread; each step is three FMAs
# whose result is folded back into [1, 2), and every intermediate goes into an integer checksum.
# The fold is chaotic and the checksum is a bijection of its past, so one wrong bit anywhere
# changes the thread's final word. No memory traffic except one 4-byte store per thread.
SOAK_A, SOAK_B, SOAK_C = 0x3FCF1BBD, 0x3F3504F3, 0x3EAAAAAB
so = ["""
.visible .entry core_soak(.param .u64 p_out, .param .u32 p_iters, .param .u32 p_seed)
{
    .reg .f32 %f<40>;
""" + REGS + """    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r10, [p_iters];
    ld.param.u32 %r11, [p_seed];
    cvta.to.global.u64 %rd1, %rd1;
""" + GRID_PROLOGUE + """    cvt.u32.u64 %%r12, %%rd10;
    mov.f32 %%f30, 0f%08X;
    mov.f32 %%f31, 0f%08X;
    mov.f32 %%f32, 0f%08X;
    mov.u32 %%r14, 0;
""" % (SOAK_A, SOAK_B, SOAK_C)]
for k in range(4):
    so.append("""    mul.lo.u32 %%r%(h)d, %%r12, 0x9E3779B1;
    add.u32 %%r%(h)d, %%r%(h)d, %(c)d;
    xor.b32 %%r%(h)d, %%r%(h)d, %%r11;
    mul.lo.u32 %%r%(h)d, %%r%(h)d, 0x7FEB352D;
    shr.u32 %%r%(t)d, %%r%(h)d, 9;
    or.b32 %%r%(t)d, %%r%(t)d, 0x3F800000;
    mov.b32 %%f%(x)d, %%r%(t)d;
""" % {"h": 20 + k, "t": 30 + k, "x": 1 + k, "c": k * 0x01000193})
so.append("""CS_LOOP:
    setp.ge.u32 %p1, %r14, %r10;
    @%p1 bra CS_DONE;
""")
for k in range(4):
    so.append("    fma.rn.f32 %%f%d, %%f%d, %%f30, %%f31;\n" % (5 + k, 1 + k))
for k in range(4):
    so.append("    fma.rn.f32 %%f%d, %%f%d, %%f32, %%f%d;\n" % (9 + k, 5 + k, 1 + k))
for k in range(4):
    so.append("    fma.rn.f32 %%f%d, %%f%d, %%f31, %%f%d;\n" % (13 + k, 9 + k, 5 + k))
for k in range(4):
    so.append("""    mov.b32 %%r%(t)d, %%f%(z)d;
    xor.b32 %%r%(h)d, %%r%(h)d, %%r%(t)d;
    mul.lo.u32 %%r%(h)d, %%r%(h)d, 0x9E3779B1;
    and.b32 %%r%(t)d, %%r%(t)d, 0x7FFFFF;
    or.b32 %%r%(t)d, %%r%(t)d, 0x3F800000;
    mov.b32 %%f%(x)d, %%r%(t)d;
""" % {"h": 20 + k, "t": 30 + k, "x": 1 + k, "z": 13 + k})
so.append("""    add.u32 %r14, %r14, 1;
    bra.uni CS_LOOP;
CS_DONE:
    xor.b32 %r20, %r20, %r21;
    mul.lo.u32 %r20, %r20, 0x7FEB352D;
    xor.b32 %r20, %r20, %r22;
    mul.lo.u32 %r20, %r20, 0x846CA68B;
    xor.b32 %r20, %r20, %r23;
    shl.b64 %rd12, %rd10, 2;
    add.u64 %rd13, %rd1, %rd12;
    st.global.u32 [%rd13], %r20;
    ret;
}
""")
extra.append("".join(so))

# int8_soak: the 8-bit dot product path llama.cpp uses on Pascal (dp4a, native from sm_61).
# 4 chains per thread, 3 dp4a (signed, unsigned, signed) and 2 mixing multiplies per step; the
# operands of every step come from the previous results, and all results enter the checksum.
di = ["""
.visible .entry int8_soak(.param .u64 p_out, .param .u32 p_iters, .param .u32 p_seed)
{
""" + REGS + """    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r10, [p_iters];
    ld.param.u32 %r11, [p_seed];
    cvta.to.global.u64 %rd1, %rd1;
""" + GRID_PROLOGUE + """    cvt.u32.u64 %r12, %rd10;
    mov.u32 %r14, 0;
"""]
for k in range(4):
    di.append("""    mul.lo.u32 %%r%(a)d, %%r12, 0x9E3779B1;
    add.u32 %%r%(a)d, %%r%(a)d, %(c)d;
    xor.b32 %%r%(a)d, %%r%(a)d, %%r11;
    mul.lo.u32 %%r%(a)d, %%r%(a)d, 0x7FEB352D;
    mul.lo.u32 %%r%(b)d, %%r%(a)d, 0x846CA68B;
    mov.u32 %%r%(h)d, %%r%(a)d;
""" % {"a": 20 + k, "b": 24 + k, "h": 28 + k, "c": k * 0x01000193})
di.append("""DI_LOOP:
    setp.ge.u32 %p1, %r14, %r10;
    @%p1 bra DI_DONE;
""")
for k in range(4):
    di.append("    dp4a.s32.s32 %%r%d, %%r%d, %%r%d, %%r%d;\n" % (32 + k, 20 + k, 24 + k, 28 + k))
for k in range(4):
    di.append("    dp4a.u32.u32 %%r%d, %%r%d, %%r%d, %%r%d;\n" % (36 + k, 24 + k, 32 + k, 20 + k))
for k in range(4):
    di.append("    dp4a.s32.s32 %%r%d, %%r%d, %%r%d, %%r%d;\n" % (40 + k, 32 + k, 36 + k, 24 + k))
for k in range(4):
    di.append("""    add.u32 %%r%(t2)d, %%r%(t2)d, %%r14;
    mul.lo.u32 %%r%(a)d, %%r%(t2)d, 0x9E3779B1;
    shr.u32 %%r%(b)d, %%r%(a)d, 15;
    xor.b32 %%r%(b)d, %%r%(b)d, %%r%(t3)d;
    xor.b32 %%r%(h)d, %%r%(h)d, %%r%(t3)d;
    xor.b32 %%r%(h)d, %%r%(h)d, %%r%(t1)d;
    mul.lo.u32 %%r%(h)d, %%r%(h)d, 0x7FEB352D;
""" % {"a": 20 + k, "b": 24 + k, "h": 28 + k, "t1": 32 + k, "t2": 36 + k, "t3": 40 + k})
di.append("""    add.u32 %r14, %r14, 1;
    bra.uni DI_LOOP;
DI_DONE:
""")
for k in range(4):
    di.append("    xor.b32 %%r%d, %%r%d, %%r%d;\n" % (28 + k, 28 + k, 20 + k))
di.append("""    xor.b32 %r28, %r28, %r29;
    mul.lo.u32 %r28, %r28, 0x7FEB352D;
    xor.b32 %r28, %r28, %r30;
    mul.lo.u32 %r28, %r28, 0x846CA68B;
    xor.b32 %r28, %r28, %r31;
    shl.b64 %rd12, %rd10, 2;
    add.u64 %rd13, %rd1, %rd12;
    st.global.u32 [%rd13], %r28;
    ret;
}
""")
extra.append("".join(di))


# Reference values for the host self-test (independent Python model of pat() and gather).
def ref_pat(i, mode, seed):
    lo, hi = i & 0xFFFFFFFF, (i >> 32) & 0xFFFFFFFF
    if mode == 0:
        return lo
    if mode == 1:
        return ~lo & 0xFFFFFFFF
    if mode == 2:
        return 1 << (lo & 31)
    if mode == 3:
        return ~(1 << (lo & 31)) & 0xFFFFFFFF
    x = (lo ^ ((hi * 0x9E3779B9) & 0xFFFFFFFF) ^ seed) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def ref_gather(gtid, iters, mask):
    m64 = (1 << 64) - 1
    s = ((gtid + 1) * 0x9E3779B97F4A7C15) & m64
    acc = 0
    for _ in range(iters):
        s = (s * 6364136223846793005 + 1442695040888963407) & m64
        acc = (acc + ((s >> 24) & mask)) & m64
    return acc


def f32_bits(x):
    import struct
    return struct.unpack("<I", struct.pack("<f", x))[0]


def exact_fma(a_bits, b_bits, c_bits):
    """Correctly rounded binary32 fma on positive normal inputs, in exact rationals."""
    from fractions import Fraction

    def frac(b):
        return Fraction((b & 0x7FFFFF) | 0x800000) * Fraction(2) ** (((b >> 23) & 0xFF) - 150)

    v = frac(a_bits) * frac(b_bits) + frac(c_bits)
    e = 0
    while v >= Fraction(2) ** (e + 1):
        e += 1
    while v < Fraction(2) ** e:
        e -= 1
    q = v / Fraction(2) ** (e - 23)
    n = q.numerator // q.denominator
    r = q - n
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and n & 1):
        n += 1
    if n == 1 << 24:
        n, e = n >> 1, e + 1
    return ((e + 127) << 23) | (n & 0x7FFFFF)


def ref_soak(gtid, iters, seed):
    m = 0xFFFFFFFF
    h, x = [], []
    for k in range(4):
        v = (((gtid * 0x9E3779B1 + k * 0x01000193) & m) ^ seed) * 0x7FEB352D & m
        h.append(v)
        x.append((v >> 9) | 0x3F800000)
    for _ in range(iters):
        for k in range(4):
            a = exact_fma(x[k], SOAK_A, SOAK_B)
            b = exact_fma(a, SOAK_C, x[k])
            c = exact_fma(b, SOAK_B, a)
            h[k] = ((h[k] ^ c) * 0x9E3779B1) & m
            x[k] = (c & 0x7FFFFF) | 0x3F800000
    r = ((h[0] ^ h[1]) * 0x7FEB352D) & m
    r = ((r ^ h[2]) * 0x846CA68B) & m
    return r ^ h[3]


def ref_int8(gtid, iters, seed):
    m = 0xFFFFFFFF

    def by(v, i, signed):
        b = (v >> (8 * i)) & 0xFF
        return b - 256 if signed and b > 127 else b

    def dp4a(a, b, c, signed):
        return (c + sum(by(a, i, signed) * by(b, i, signed) for i in range(4))) & m

    a, b, h = [], [], []
    for k in range(4):
        v = (((gtid * 0x9E3779B1 + k * 0x01000193) & m) ^ seed) * 0x7FEB352D & m
        a.append(v)
        b.append(v * 0x846CA68B & m)
        h.append(v)
    for i in range(iters):
        for k in range(4):
            t1 = dp4a(a[k], b[k], h[k], True)
            t2 = dp4a(b[k], t1, a[k], False)
            t3 = dp4a(t1, t2, b[k], True)
            a[k] = ((t2 + i) & m) * 0x9E3779B1 & m
            b[k] = (a[k] >> 15) ^ t3
            h[k] = (h[k] ^ t3 ^ t1) * 0x7FEB352D & m
    h = [h[k] ^ a[k] for k in range(4)]
    r = ((h[0] ^ h[1]) * 0x7FEB352D) & m
    r = ((r ^ h[2]) * 0x846CA68B) & m
    return r ^ h[3]


def write_vectors(path):
    rows = []
    for i in [0, 1, 31, 32, 12345, 0xFFFFFFFF, 0x100000000, 0x3_8000_0001]:
        for mode in range(5):
            for seed in (0, 0x1234ABCD):
                rows.append("    {0x%xull, %d, 0x%08xu, 0x%08xu}," % (i, mode, seed, ref_pat(i, mode, seed)))
    gr = []
    for gtid, iters, mask in [(0, 4, (1 << 20) - 1), (7, 64, (1 << 27) - 1), (327679, 256, (1 << 28) - 1)]:
        gr.append("    {%du, %du, 0x%xull, 0x%xull}," % (gtid, iters, mask, ref_gather(gtid, iters, mask)))
    with open(path, "w") as f:
        f.write("/* generated by gen_ptx.py: independent Python reference values for the host self-test */\n")
        f.write("static const struct { uint64_t i; unsigned mode; uint32_t seed, want; } PAT_VEC[] = {\n")
        f.write("\n".join(rows) + "\n};\n")
        f.write("static const struct { unsigned gtid, iters; uint64_t mask, want; } GATHER_VEC[] = {\n")
        f.write("\n".join(gr) + "\n};\n")
        f.write("static const struct { unsigned gtid, iters; uint32_t seed, want; } SOAK_VEC[] = {\n")
        for gtid, iters, seed in [(0, 0, 0), (0, 1, 0), (1, 7, 0x1234ABCD), (163839, 64, 5), (77, 500, 9)]:
            f.write("    {%du, %du, 0x%08xu, 0x%08xu},\n" % (gtid, iters, seed, ref_soak(gtid, iters, seed)))
        f.write("};\n")
        f.write("static const struct { unsigned gtid, iters; uint32_t seed, want; } INT8_VEC[] = {\n")
        for gtid, iters, seed in [(0, 0, 0), (0, 1, 0), (1, 7, 0x1234ABCD), (163839, 64, 5), (77, 500, 9)]:
            f.write("    {%du, %du, 0x%08xu, 0x%08xu},\n" % (gtid, iters, seed, ref_int8(gtid, iters, seed)))
        f.write("};\n")


out = sys.argv[1] if len(sys.argv) > 1 else "kernels.ptx"
with open(out, "w") as f:
    f.write(head + "\n".join(fma) + "".join(extra))
if len(sys.argv) > 2:
    write_vectors(sys.argv[2])
print("wrote", out, "fma_per_trip=%d" % (FMA_CHAINS * FMA_UNROLL))
