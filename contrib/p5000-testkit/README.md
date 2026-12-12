# Quadro P5000 memory overclock: one-card test in a throwaway VM

Experimental. One P5000 is passed to a small QEMU/KVM guest; the host kernel never loads `nvidia_rs.ko`.
**Do not install this driver on the host** (`install.sh`): two-card use, fan control and real model speed are not proven.

## What it does

Stock NVML reports a clock-offset range of 0..0 on the P5000, so the stock driver cannot overclock it. This branch
programs the memory PLL directly: 265.5 MHz x 17 = 4513 MHz (stock), x18 = 4779, x19 = 5044, x20 = 5310 MHz.

Measured on one P5000 (GP104 A1, VBIOS 86.04.69.00.20), host kernel 6.17.2-1-pve, 580.173.02 userspace:

| Memory clock | device copy GB/s | stream read / write GB/s | full-VRAM memtest |
|---|---|---|---|
| stock driver, 4513 | 260.4 | 271.7 / 277.9 | 5 passes, 0 errors |
| this branch, 4513 | 261.1 | 270.3 / 277.6 | 5 passes, 0 errors |
| 4779 | 276.1 | 289.0 / 294.3 | 5 passes, 0 errors |
| 5044 | 292.7 | 302.1 / 310.6 | 5 passes, 0 errors |
| 5310 | 308.3 (+18 %) | 320.1 / 327.8 | 985 passes, 0 errors |

Compute is unchanged (about 8,000 GFLOPS FP32).

## Real model: Qwen4-35B-A3B on two cards

Same guest, same llama.cpp-pascal build (tensor split, MTP drafts, ctx 262144), temperature 1.0:

| Test | stock tok/s (ms/step) | this branch at 5310 MHz | change |
|---|---|---|---|
| prose | 102.3 (22.18) | 110.0 (20.63) | +7.5 % |
| code | 115.2 (24.12) | 122.9 (22.61) | +6.7 % |
| edit | 156.4 (37.99) | 164.9 (36.03) | +5.4 % |
| 7 prose prompts | 93.0 (22.09) | 99.9 (20.56) | +7.4 % |
| 3 code prompts | 112.9 (24.10) | 120.3 (22.60) | +6.6 % |

Greedy output on three prompts (608 tokens) was identical to stock, including the top-10 probabilities.

## Known problems

- **Above the declared limit.** The VBIOS lists 2500-5000 MHz for the memory PLL. 5310 passed every test on two cards
  but is outside that; long-term wear is unknown. 4957 is the highest step inside it (not tested).
- Only run inside a VM so far, for under an hour at a time. No install on a host, no long soak with a model.
- Random access (gather) is 6.6 GB/s against 10.8 on stock; cause unknown, no token cost seen at equal clocks on one card.
- 16,192 MiB usable per card with `legacy_vram_reserve_mb=192` (stock 16,266).
- `gddr5x_timing_profile` corrupts memory on this board. Leave it at 0.
- The card needs the stock driver to initialise it once per guest boot (the kit does this).
- `force_pcie_gen=3` failed in the guest (cuInit error). Leave it unset and use `NV_RS_ROOT_PORTS=1` for two cards.
- Tables come from VBIOS 86.04.69.00.20. The driver refuses if the entry state differs.

## Needs

- Root, KVM, IOMMU on, the card alone in its IOMMU group with its audio function, and NOT the boot VGA card
  (`cat /sys/bus/pci/devices/<bdf>/boot_vga` must print 0).
- Stock NVIDIA 580.x installed through DKMS (the guest loads it once to initialise the card, then unloads it).
- `busybox-static cpio gzip psmisc qemu-system-x86`, kernel headers, gcc, Rust 1.100.0 with target
  `x86_64-unknown-none` (`rustup` reads `rust-toolchain.toml`).

## Build (no GPU touched)

From the repository root, branch `p5000-testkit`:

```sh
make modules KERNEL_UNAME=$(uname -r) -j$(nproc)
K=$PWD/contrib/p5000-testkit
mkdir -p $K/modules/D $K/firmware/nvidia-rs/580.178.04
cp kernel-open/nvidia_rs.ko $K/modules/D/
sh tools/fetch_580_kernel_object.sh      # downloads NVIDIA's 580.178.04 installer, unpacks one file, runs nothing
python3 tools/extract_gv100_firmware.py --rm-object target/stock-580.178.04/nv-kernel.o_binary --family all \
  --out $K/firmware/nvidia-rs/580.178.04/gv100.fw --manifest $K/firmware/manifest.json
```

## Run one card

Stop everything that uses the card (inference servers, `nvidia-persistenced`, monitoring that calls `nvidia-smi`), then:

```sh
cd contrib/p5000-testkit; C=0000:02:00.0            # your card
nvidia-smi -i $C -pm 0
MEMTEST_PASSES=5 ./run-test.sh stock $C             # reference in the same guest
./return-to-host.sh $C                              # gate: the card must come back to the stock driver
P="gp104_runtime_boost=1 gp10x_mclk_p0=3 gp10x_fan_pmu=3 legacy_vram_page_reuse=1 legacy_vram_reserve_mb=192"
MEMTEST_PASSES=5 ./run-test.sh D $C $P gp104_mclk_p0_mhz=0      # 4513
MEMTEST_PASSES=5 ./run-test.sh D $C $P gp104_mclk_p0_mhz=4779
MEMTEST_PASSES=5 ./run-test.sh D $C $P gp104_mclk_p0_mhz=5044
MEMTEST_PASSES=5 ./run-test.sh D $C $P gp104_mclk_p0_mhz=5310
./return-to-host.sh $C                              # then restart your services
```

Each run takes under a minute and leaves the card on `vfio-pci` until `return-to-host.sh`.

**Pass:** `"passed": true`, `"clean_unload": true`, `BENCH memtest total_bytes=... mismatches=0 ok`, `nvml[under_fma_load]`
shows the requested memory clock, and `dtod_copy_engine` is close to the table.

**Stop and do not go higher:** any memtest or smoke mismatch, `BENCH FAIL`, `timed_out: true`, or note `4c470242`
(training failed). `4c470243 00000001` means the entry state did not match and nothing was written.

If the card does not come back to the stock driver: do not reset it through sysfs. Leave it and reboot the host when convenient.

## Two cards: link check

Both cards go to one guest, so a boot VGA card loses the host console (release `simple-framebuffer` first) and everything
on both cards must be stopped.

```sh
export BDF2=0000:03:00.0 NV_RS_CLIQUE=0 NV_RS_ROOT_PORTS=1 NV_RS_VM_RAM_MB=8192
DUO=p2p ./run-test.sh stock $C
DUO=p2p ./run-test.sh D $C $P gp104_mclk_p0_mhz=5310
unset BDF2; ./return-to-host.sh $C; ./return-to-host.sh 0000:03:00.0
```

Pass: `P2P RESULT PASS` twice in the full log, no `mismatches=` above 0, direct copies near 10.4 GB/s. (The summary JSON says
`"passed": false` for this job because it carries no benchmark result; judge it by the P2P lines.)
