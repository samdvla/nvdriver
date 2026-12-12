//! GP104 (GTX 1070 Ti, GDDR5, 4 FBPs) P8 (405 MHz) <-> P0 (4006 MHz) MCLK switch.
//!
//! Evidence class: **original-driver mmiotrace observation**, owner-approved one-time capture
//! (2026-12-04, GTX 1070 Ti `10de:1b82`, NVIDIA 580.196.07, `run31-stock-mclk-trace`,
//! extracted by `gp104-boost/mclk/gen_gp104_mclk.py`). No NVIDIA binary or firmware was
//! disassembled for this module. The PMU SEQ opcodes, the super-surface offset and the RPC
//! are shared with [`super::gp10x_mclk_p0`] (same format seen on GP104).
//!
//! Headless scripts drop the PDISP vblank preamble (everything before `FB_STOP(1)`), every
//! opcode `0x34`, and display writes (`0x61xxxx..0x63xxxx`), the rule the GP102 module used.
//!
//! Scope: the stock driver had initialised the FBIO state at its own cold load before every
//! traced switch, and nvidia_rs is only loaded after the stock driver on the test machine.
//! A cold boot straight into nvidia_rs uses `UP_COLD_P8_TO_P0`, taken from a second
//! owner-approved capture of the stock driver's first load after power-on (run42).

/// `active_subp0` routing tag for GP104 in the shared PMU clock state (GP102 uses real masks
/// with bit 7 clear).
pub const SCOPE_TAG: u8 = 0x80;
pub const PCI_ID_GTX_1070_TI: u32 = 0x1b82_10de;
pub const FBP_COUNT: usize = 4;
pub const FBP_STRIDE: u32 = 0x4000;
pub const FBPA_050_BASE: u32 = 0x0090_0050;
/// Every GP104 FBP has both subpartitions; the scripts poll `0x900974 & 0xf` on all four.
pub const TRAINING_STATUS_MASK: u32 = 0x0f;
pub const MCLK_P0_KHZ: u32 = 4_006_000;

/// `0x900050 + fbp*0x4000` bits 15:8: `0x04` at P8/safe, `0x10` at P5/P2/P0.
///
/// Evidence: run31 trace lines 11153066-11153072 (`0xff1004fd/ec/f8/ed`) and
/// 11157490-11157496 (`0xff1010fd/ec/f8/ed`).
pub const fn fbpa_050_rmw(current: u32, high_speed: bool) -> u32 {
    (current & 0xffff_00ff) | if high_speed { 0x0000_1000 } else { 0x0000_0400 }
}

/// Safe `0x9a04xx` set written before every script (run31 lines 11155648-11155658).
pub const FBPA_04XX_SAFE: [(u32, u32); 6] = [
    (0x009a_0468, 0x39c0_1005),
    (0x009a_0420, 0x0000_0142),
    (0x009a_0400, 0x0000_1707),
    (0x009a_0410, 0x3001_8707),
    (0x009a_0440, 0x2244_4f40),
    (0x009a_0444, 0x0466_001f),
];

/// P0/P2 `0x9a04xx` set (run31 lines 11157058-11157068 and 11166552-11166562).
pub const FBPA_04XX_P0: [(u32, u32); 6] = [
    (0x009a_0468, 0x39c4_0040),
    (0x009a_0420, 0x0000_0143),
    (0x009a_0400, 0x0000_171f),
    (0x009a_0410, 0x3001_8507),
    (0x009a_0440, 0x22e4_ff40),
    (0x009a_0444, 0x0466_443f),
];

/// P5 (810 MHz) `0x9a04xx` set (run31 lines 9471328-9471338 and 9472052-9472062).
pub const FBPA_04XX_P5: [(u32, u32); 6] = [
    (0x009a_0468, 0x39c2_7027),
    (0x009a_0420, 0x0000_0142),
    (0x009a_0400, 0x0000_1700),
    (0x009a_0410, 0x3001_8507),
    (0x009a_0440, 0x22e8_4f40),
    (0x009a_0444, 0x0466_883f),
];

/// One host-side step of a traced transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// RMW of the four `0x900050` registers (`true` = high speed field).
    Fbpa050(bool),
    Pairs(&'static [(u32, u32)]),
    Write(u32, u32),
    /// Run a headless SEQ script on the PMU; the `u32` is the note id of the script.
    Seq(&'static [u32], u32),
    /// Read `0x900974 + fbp*0x4000` on all FBPs; any bit of `TRAINING_STATUS_MASK` fails.
    CheckTraining,
    /// `(reg, expected, value)`: write `value` only if `reg` reads `expected` (the stock
    /// driver read it first and only changed it from that value).
    WriteIf(u32, u32, u32),
    /// Program the training pattern RAM (`PATTERN_A`, `PATTERN_B`).
    TrainingPatterns,
    /// Like `Seq`, but the four pad-calibration words (`PAD_CAL_REGS`) in its write lists keep
    /// their traced upper 16 bits and take the lower 16 bits from the register's current value,
    /// as the stock driver does (`patch_pad_cal`).
    SeqPad(&'static [u32], u32),
    /// GDDR5X training pattern RAM in the GP102 ten-write order: `(pattern byte, word)` per entry.
    TrainingPatternsX(&'static [(u32, u32)]),
    /// Like `SeqPad`, and the script's single writes of the three REFMPLL words and the DRAMPLL
    /// coefficient take the values chosen for this switch (`patch_mclk_pll`,
    /// `p5000_mclk_request`).
    SeqPadDram(&'static [u32], u32),
}

const W137300: Step = Step::Write(0x0013_7300, 0x2000_0103);

/// P8 -> P0, run31 lines 11153066-11157496 (inside the stock CUDA run).
pub const UP_P8_TO_P0: [Step; 13] = [
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE),
    W137300,
    Step::Seq(&SEQ_P8_RETRAIN, 0x41),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Write(0x0013_2000, 0x9801_0000),
    W137300,
    Step::Seq(&SEQ_P8_TO_P0, 0x42),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_P0),
    Step::Fbpa050(true),
];

/// Cold P8 -> P0: the stock driver's first load after power-on, run42 COLD trace lines
/// 933579-944578 (scripts at 935336, 942779, 943575). Same host shape as its warm load, plus
/// the SYS/HUB divider write it only makes from the power-on value. The traced cold load also
/// programs the training pattern RAM, which a warm card already holds from the stock load.
///
/// Run 44 showed the three scripts alone are not enough from power-on (final training status
/// 0x0a, as in run36): the stock driver first runs `COLD_FB_INIT` and four one-time clock/FB
/// register changes (run42 lines 512322-512335, 758384), which a warm card keeps from the
/// stock load. Those come first here, so the cold card matches the state every passing warm
/// run started from.
pub const UP_COLD_P8_TO_P0: [Step; 30] = [
    Step::WriteIf(0x0013_71c8, 0x0000_0002, 0x0000_0000),
    Step::WriteIf(0x0013_7c00, 0x0000_0104, 0x0000_00c4),
    Step::WriteIf(0x0013_7450, 0x8000_032a, 0x0000_032a),
    Step::Pairs(&COLD_FB_INIT),
    Step::WriteIf(0x009a_0160, 0x0000_0003, 0x0000_0013),
    Step::Fbpa050(false),
    Step::Write(0x0013_7270, 0x8710_0006),
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::TrainingPatterns,
    W137300,
    Step::Seq(&SEQ_COLD_LOAD_A, 0x47),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::WriteIf(0x0013_71d0, 0x8710_0001, 0x8710_0202),
    Step::WriteIf(0x0013_71d8, 0x8710_0001, 0x8710_0202),
    Step::Fbpa050(false),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE),
    W137300,
    Step::Seq(&SEQ_COLD_LOAD_B, 0x48),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Write(0x0013_2000, 0x1801_0000),
    W137300,
    Step::Seq(&SEQ_COLD_P8_TO_P0, 0x49),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_P0),
    Step::Write(0x0013_7270, 0x8710_0003),
    Step::Fbpa050(true),
];

/// P0 -> P2 (run31 11164833-11166585), P2 -> P5 (9464117-9472085), P5 -> P8 (10973215-10980394).
pub const DOWN_P0_TO_P8: [Step; 29] = [
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE),
    W137300,
    Step::Seq(&SEQ_P0_TO_P2, 0x43),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_P0),
    Step::Fbpa050(true),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE),
    W137300,
    Step::Seq(&SEQ_P2_TO_P5_A, 0x44),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Pairs(&FBPA_04XX_P5),
    Step::Pairs(&FBPA_04XX_SAFE),
    W137300,
    Step::Seq(&SEQ_P2_TO_P5_B, 0x45),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Pairs(&FBPA_04XX_P5),
    Step::Fbpa050(true),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE),
    W137300,
    Step::Seq(&SEQ_P5_TO_P8, 0x46),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Fbpa050(false),
];

/// Registers the scope decision reads (same set as the GP102 guard).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopeProbe {
    pub boot0: u32,
    pub pci_id: u32,
    pub strap: u32,
    pub fbp_count: u32,
    pub fuse_subp0: u32,
}

/// True only for a traced board shape: GP104, `10de:1b82`, `10de:1b80` or `10de:1bb0` (`board_for`), RAM strap 0, 4 FBPs, no
/// subpartition fused off (run31 trace lines 49, 109929, 109956, 113361).
pub fn gp104_gddr5_scope(probe: &ScopeProbe) -> bool {
    let chip = (probe.boot0 >> 20) & 0x1ff;
    let strap = (probe.strap & 0x3c) >> 2;
    chip == 0x134
        && board_for(probe.pci_id).is_some()
        && probe.strap != u32::MAX
        && (probe.strap >> 20) != 0xbad
        && strap == 0
        && probe.fbp_count == FBP_COUNT as u32
        && probe.fuse_subp0 != u32::MAX
        && (probe.fuse_subp0 >> 20) != 0xbad
        && probe.fuse_subp0 & ((1 << FBP_COUNT) - 1) == 0
}

/// Headless `SEQ_P8_RETRAIN`: P8 (405 MHz) retrain ahead of the P8 -> P0 switch.
///
/// Evidence class: original-driver mmiotrace observation
/// (run31 GP104 stock trace lines 11155836-11155931).
/// P8 entry state the `UP_P8_TO_P0` steps were recorded from (stock 580 left the board here
/// after its own P0 -> P8 down-switch; run31 trace, and read back by our own snapshot note
/// 0x4c4701d0 tag 0x0400 in runs 32/33/35): `0x132000 = 0x98010002`, REFMPLL
/// `0x132024 = 0x00043b01`, counter 405 MHz. A cold VBIOS boot leaves the memory in a
/// different state (run36: VRAM 21.8 vs 18.0 GB/s), and replaying the steps from there
/// broke the next CUDA context. Refuse the switch unless the entry state matches.
pub const P8_ENTRY_PLL_CTRL: u32 = 0x9801_0002;
pub const P8_ENTRY_REFMPLL: u32 = 0x0004_3b01;
pub const P8_ENTRY_MIN_KHZ: u32 = 395_000;
pub const P8_ENTRY_MAX_KHZ: u32 = 415_000;

pub const fn p8_entry_state_ok(
    pll_ctrl_132000: u32,
    refmpll_132024: u32,
    counter_khz: u32,
) -> bool {
    pll_ctrl_132000 == P8_ENTRY_PLL_CTRL
        && refmpll_132024 == P8_ENTRY_REFMPLL
        && counter_khz >= P8_ENTRY_MIN_KHZ
        && counter_khz <= P8_ENTRY_MAX_KHZ
}

/// Power-on P8 state (VBIOS devinit, no driver yet): read by our snapshot in run36
/// (`0x132000 = 0x18010000`, `0x132024 = 0x00043b01`, 404 MHz) and by the stock driver at the
/// start of its cold load (run42 lines 935282, 943503). `UP_COLD_P8_TO_P0` starts from here.
pub const COLD_ENTRY_PLL_CTRL: u32 = 0x1801_0000;

pub const fn cold_entry_state_ok(
    pll_ctrl_132000: u32,
    refmpll_132024: u32,
    counter_khz: u32,
) -> bool {
    pll_ctrl_132000 == COLD_ENTRY_PLL_CTRL
        && refmpll_132024 == P8_ENTRY_REFMPLL
        && counter_khz >= P8_ENTRY_MIN_KHZ
        && counter_khz <= P8_ENTRY_MAX_KHZ
}

/// One FBP's training status word (`0x900974 + fbp * FBP_STRIDE`) reports training complete:
/// a readable word (not a `0xbad.....` PRI error or all-ones) with no `TRAINING_STATUS_MASK` bit.
pub const fn training_status_ok(status: u32) -> bool {
    status != u32::MAX && (status >> 20) != 0xbad && status & TRAINING_STATUS_MASK == 0
}

/// Every FBP reports DRAM training complete (`training_status_ok`, the `CheckTraining` step's
/// test). A failed read is not clean.
pub fn training_clean(mut read: impl FnMut(u32) -> Option<u32>) -> bool {
    (0..FBP_COUNT)
        .all(|fbp| read(0x0090_0974 + fbp as u32 * FBP_STRIDE).is_some_and(training_status_ok))
}

/// The `WriteIf` steps that open `UP_COLD_P8_TO_P0` read their register before any cold write.
/// Each register must hold either the power-on value the stock driver read (run42) or the value
/// it wrote (already applied); anything else is an unrecorded state, and the cold switch is
/// refused rather than trained from it with the write skipped. `read` returns `None` on a
/// failed read.
pub fn cold_prewrite_state_ok(read: impl FnMut(u32) -> Option<u32>) -> bool {
    cold_prewrite_state_ok_for(&UP_COLD_P8_TO_P0, read)
}

/// `cold_prewrite_state_ok` for any board's cold step list (its leading `WriteIf` steps).
pub fn cold_prewrite_state_ok_for(
    steps: &[Step],
    mut read: impl FnMut(u32) -> Option<u32>,
) -> bool {
    for step in steps {
        let Step::WriteIf(reg, expected, value) = *step else {
            return true;
        };
        match read(reg) {
            Some(current) if current == expected || current == value => {}
            _ => return false,
        }
    }
    true
}

pub const SEQ_P8_RETRAIN: [u32; 165] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910, 0x080c0000,
    0x009a0914, 0x080c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9000, 0x009a0314, 0x00000001,
    0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8,
    0x00230021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0x40878fe7, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xc08f8fe7, 0x009a0824,
    0x40878fe7, 0x001373f4, 0x00011111, 0x001373f4, 0x00011110, 0x001373f4, 0x00011100, 0x001373f4,
    0x00011110, 0x001373ec, 0x00010000, 0x001373f4, 0x00011111, 0x001373f4, 0x00001111, 0x0000d630,
    0x00003000, 0x0000d604, 0x00000001, 0x0002002e, 0x0000fa00, 0x000f0021, 0x00100750, 0x04000009,
    0x00100750, 0x04000001, 0x009a065c, 0x00000000, 0x009a0698, 0x06060606, 0x009a069c, 0x06060606,
    0x009a0694, 0x06100610, 0x009a0824, 0x40848fe7, 0x00020013, 0x0000012c, 0x000d0021, 0x009a0604,
    0x00000001, 0x009a0614, 0x40033e77, 0x009a0610, 0x40033e77, 0x00100778, 0x82000433, 0x009a08e0,
    0x00000000, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0, 0x00090021, 0x009a0314, 0x00000001,
    0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0300, 0x00000125, 0x0002002e, 0x000003e8,
    0x00070021, 0x009a0200, 0x828f9000, 0x009a0318, 0x00000001, 0x009a0200, 0x028f9000, 0x0002002e,
    0x000003e8, 0x00090021, 0x009a0978, 0x887a3e0f, 0x009a0830, 0x00271091, 0x009a0910, 0x880a0000,
    0x009a0914, 0x880a0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974, 0x00030015, 0x0000000f,
    0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00908974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00050021, 0x009a0830, 0x01271091, 0x009a0830, 0x00271091, 0x00030020, 0x00000000, 0x00000000,
    0x00030021, 0x009a0200, 0x028f9800, 0x00020016, 0x00000000,
];

/// Headless `SEQ_P8_TO_P0`: P8 (405 MHz) -> P0 (4006 MHz).
///
/// Evidence class: original-driver mmiotrace observation
/// (run31 GP104 stock trace lines 11156543-11156682).
pub const SEQ_P8_TO_P0: [u32; 255] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0330, 0x00100014, 0x0000d638, 0x00006000,
    0x0000d604, 0x00000001, 0x0002002e, 0x00004e20, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910,
    0x080c0000, 0x009a0914, 0x080c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021,
    0x009a0310, 0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9000, 0x009a0314,
    0x00000001, 0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e,
    0x000003e8, 0x00290021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78c8fe7,
    0x009a0d40, 0x0001e020, 0x00100750, 0x04000009, 0x00100750, 0x04000001, 0x009a0800, 0x00000000,
    0x001373f0, 0x00000003, 0x009a0830, 0x00679090, 0x001373f4, 0x00011111, 0x001373f4, 0x00011110,
    0x001373f4, 0x00011100, 0x00132020, 0x20030000, 0x00137320, 0x00000000, 0x00132030, 0x10000004,
    0x00132034, 0x09381000, 0x00132024, 0x00053401, 0x0013202c, 0x00000100, 0x00132028, 0x10080010,
    0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015, 0x00020000,
    0x0000fa00, 0x000d0021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4, 0x00001100,
    0x00132000, 0x98010000, 0x00132004, 0x00010e01, 0x00132000, 0x98010001, 0x00020000, 0x00000002,
    0x00020001, 0x00137390, 0x00030015, 0x00000002, 0x0000fa00, 0x001b0021, 0x001373f4, 0x00001110,
    0x001373ec, 0x00030000, 0x001373f0, 0x00000002, 0x001373f4, 0x00001112, 0x001373f4, 0x00000012,
    0x009a0808, 0x48080070, 0x009a0200, 0x028f1000, 0x009a0824, 0xf78c8fe5, 0x009a0808, 0x4aa80070,
    0x009a0824, 0xf78c8f85, 0x009a1f38, 0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000,
    0x00020013, 0x0000012c, 0x00050021, 0x009a065c, 0x00000022, 0x009a060c, 0xfd0020d0, 0x00020013,
    0x0000012c, 0x00250021, 0x009a082c, 0x00050000, 0x009a0830, 0x0067a090, 0x009a0248, 0x992844a7,
    0x009a0290, 0x1c78dc58, 0x009a0294, 0x29278299, 0x009a0298, 0x881c0a00, 0x009a029c, 0x230040ec,
    0x009a02a0, 0xd5840032, 0x009a02a8, 0x0200860f, 0x009a02cc, 0x17143900, 0x009a0614, 0x40044e77,
    0x009a0610, 0x40044e77, 0x00100778, 0x82000444, 0x009a0250, 0x00000143, 0x009a024c, 0x19052635,
    0x009a1f30, 0x002c1803, 0x009a08e0, 0x00000000, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0,
    0x000d0021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0338,
    0x00300103, 0x009a0300, 0x00000825, 0x009a0354, 0x00800003, 0x0002002e, 0x000003e8, 0x000b0021,
    0x009a0344, 0x00600118, 0x009a0348, 0x00700000, 0x009a0200, 0x828f1000, 0x009a0318, 0x00000001,
    0x009a0200, 0x028f1000, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0978, 0x887e1e0f, 0x009a0910,
    0xa40e0000, 0x009a0914, 0xa40e0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015, 0x0000000f,
    0x0007a120, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0800, 0x00000004, 0x009a0910, 0x250c0000,
    0x009a0914, 0x250c0000, 0x00030020, 0x00000000, 0x00000000, 0x00020016, 0x00000000,
];

/// Headless `SEQ_P0_TO_P2`: P0 (4006 MHz) -> P2 (3802 MHz).
///
/// Evidence class: original-driver mmiotrace observation
/// (run31 GP104 stock trace lines 11166071-11166176).
pub const SEQ_P0_TO_P2: [u32; 186] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0910, 0x240c0000, 0x009a0914, 0x240c0000,
    0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310, 0x00000001, 0x0002002e,
    0x000003e8, 0x000b0021, 0x009a0200, 0x828f1000, 0x009a0314, 0x00000001, 0x009a0200, 0x028f1000,
    0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8, 0x00230021, 0x009a0698,
    0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78c8fe7, 0x00100750, 0x04000009, 0x00100750,
    0x04000001, 0x009a0800, 0x00000000, 0x001373f4, 0x00001112, 0x001373f4, 0x00001110, 0x001373f4,
    0x00001100, 0x00132020, 0x20030000, 0x00137320, 0x00000000, 0x00132030, 0x15551009, 0x00132034,
    0x0e671555, 0x00132024, 0x00053501, 0x0013202c, 0x00000100, 0x00132028, 0x10080010, 0x00132020,
    0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015, 0x00020000, 0x0000fa00,
    0x000b0021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x00132000, 0x98030000, 0x00132004,
    0x00010d01, 0x00132000, 0x98030001, 0x00020000, 0x00000002, 0x00020001, 0x00137390, 0x00030015,
    0x00000002, 0x0000fa00, 0x00130021, 0x001373f4, 0x00001110, 0x001373ec, 0x00030000, 0x001373f4,
    0x00001112, 0x001373f4, 0x00000012, 0x009a0824, 0xf78c8fe5, 0x009a0824, 0xf78c8f85, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x00020013, 0x0000012c, 0x00030021,
    0x009a065c, 0x00000022, 0x00020013, 0x0000012c, 0x00050021, 0x009a08e0, 0x00000000, 0x009a0090,
    0x4000007e, 0x0002002e, 0x000007d0, 0x00090021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001,
    0x009a0210, 0x80000000, 0x009a0300, 0x00000825, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0200,
    0x828f1000, 0x009a0318, 0x00000001, 0x009a0200, 0x028f1000, 0x0002002e, 0x000003e8, 0x00070021,
    0x009a0978, 0x887e1e0f, 0x009a0910, 0xa40e0000, 0x009a0914, 0xa40e0000, 0x00020000, 0x00000000,
    0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0800,
    0x00000004, 0x009a0910, 0x250c0000, 0x009a0914, 0x250c0000, 0x00030020, 0x00000000, 0x00000000,
    0x00020016, 0x00000000,
];

/// Headless `SEQ_P2_TO_P5_A`: P2 (3802 MHz) -> P5 (810 MHz), first script.
///
/// Evidence class: original-driver mmiotrace observation
/// (run31 GP104 stock trace lines 9469274-9469415).
pub const SEQ_P2_TO_P5_A: [u32; 259] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0910, 0x240c0000, 0x009a0914, 0x240c0000,
    0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310, 0x00000001, 0x0002002e,
    0x000003e8, 0x000b0021, 0x009a0200, 0x828f1000, 0x009a0314, 0x00000001, 0x009a0200, 0x028f1000,
    0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8, 0x00350021, 0x009a0698,
    0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78f8f85, 0x009a1f38, 0x00010000, 0x009a1f34,
    0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xf78f8fe7, 0x009a0d40, 0x0001e000, 0x009a0824,
    0x40878fe7, 0x009a0808, 0x4aa00070, 0x009a0200, 0x028f9000, 0x009a0830, 0x01672090, 0x009a0830,
    0x00672090, 0x001373f4, 0x00001112, 0x001373f4, 0x00001110, 0x001373f4, 0x00001100, 0x00132000,
    0x98030000, 0x00132000, 0x98030002, 0x00132020, 0x20030000, 0x00137320, 0x00000000, 0x00132030,
    0x10000006, 0x00132034, 0x06671000, 0x00132024, 0x00023b01, 0x0013202c, 0x00000100, 0x00132028,
    0x10080010, 0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015,
    0x00020000, 0x0000fa00, 0x00250021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4,
    0x00011100, 0x001373f4, 0x00011110, 0x001373f0, 0x00000001, 0x001373ec, 0x00010000, 0x001373f4,
    0x00011111, 0x001373f4, 0x00001111, 0x009a0830, 0x00272091, 0x00100750, 0x04000009, 0x00100750,
    0x04000001, 0x009a065c, 0x00000011, 0x009a0670, 0xb4081306, 0x009a0698, 0x00000000, 0x009a069c,
    0x00000000, 0x009a0694, 0x06100610, 0x009a060c, 0xfd002050, 0x009a0824, 0x40848fe7, 0x00020013,
    0x0000012c, 0x0002002e, 0x00002710, 0x00290021, 0x009a0670, 0x34081306, 0x009a082c, 0x00150000,
    0x009a0830, 0x00271091, 0x009a0248, 0x061455a8, 0x009a0290, 0x071c2d15, 0x009a0294, 0x2431c28c,
    0x009a0298, 0x88070611, 0x009a029c, 0x220018ac, 0x009a02a0, 0xd3618032, 0x009a02a8, 0x0100860b,
    0x009a02cc, 0x08053900, 0x009a0614, 0x40033e77, 0x009a0610, 0x40033e77, 0x009a0808, 0x4aa00050,
    0x00100778, 0x82000433, 0x009a0250, 0x000000a3, 0x009a024c, 0x06052635, 0x009a1f30, 0x002c1603,
    0x009a08e0, 0x00000000, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0, 0x000d0021, 0x009a0314,
    0x00000001, 0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0338, 0x00300123, 0x009a0300,
    0x0000033d, 0x009a0354, 0x00800000, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0330, 0x00100030,
    0x009a0344, 0x00600008, 0x009a0348, 0x00700088, 0x0000d638, 0x00003000, 0x0000d604, 0x00000001,
    0x0002002e, 0x00004e20, 0x00070021, 0x009a0200, 0x828f9000, 0x009a0318, 0x00000001, 0x009a0200,
    0x028f9000, 0x0002002e, 0x000003e8, 0x00090021, 0x009a0978, 0x887a1e0b, 0x009a0830, 0x00271091,
    0x009a0910, 0x980a0000, 0x009a0914, 0x980a0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00090021, 0x009a0830, 0x01271091, 0x009a0830, 0x00271091, 0x009a0910,
    0x19080000, 0x009a0914, 0x19080000, 0x00030020, 0x00000000, 0x00000000, 0x00030021, 0x009a0200,
    0x028f9800, 0x00020016, 0x00000000,
];

/// Headless `SEQ_P2_TO_P5_B`: P2 -> P5 (810 MHz), second script.
///
/// Evidence class: original-driver mmiotrace observation
/// (run31 GP104 stock trace lines 9471549-9471648).
pub const SEQ_P2_TO_P5_B: [u32; 175] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910, 0x180c0000,
    0x009a0914, 0x180c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9000, 0x009a0314, 0x00000001,
    0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8,
    0x00230021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0x40878fe7, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xc08f8fe7, 0x009a0824,
    0x40878fe7, 0x001373f4, 0x00011111, 0x001373f4, 0x00011110, 0x001373f4, 0x00011100, 0x001373f4,
    0x00011110, 0x001373ec, 0x00010000, 0x001373f4, 0x00011111, 0x001373f4, 0x00001111, 0x0000d630,
    0x00006000, 0x0000d604, 0x00000001, 0x0002002e, 0x0000fa00, 0x00110021, 0x00100750, 0x04000009,
    0x00100750, 0x04000001, 0x009a065c, 0x00000011, 0x009a0670, 0xb4081306, 0x009a0698, 0x00000000,
    0x009a069c, 0x00000000, 0x009a0694, 0x06100610, 0x009a0824, 0x40848fe7, 0x00020013, 0x0000012c,
    0x0002002e, 0x00002710, 0x000f0021, 0x009a0670, 0x34081306, 0x009a0604, 0x00000201, 0x009a0614,
    0x30033e77, 0x009a0610, 0x30033e77, 0x00100778, 0x82000333, 0x009a08e0, 0x00000000, 0x009a0090,
    0x4000007e, 0x0002002e, 0x000007d0, 0x00090021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001,
    0x009a0210, 0x80000000, 0x009a0300, 0x0000033d, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0200,
    0x828f9000, 0x009a0318, 0x00000001, 0x009a0200, 0x028f9000, 0x0002002e, 0x000003e8, 0x00090021,
    0x009a0978, 0x887a1e0b, 0x009a0830, 0x00271091, 0x009a0910, 0x980a0000, 0x009a0914, 0x980a0000,
    0x00020000, 0x00000000, 0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x00904974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f,
    0x0007a120, 0x00020001, 0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x00090021, 0x009a0830,
    0x01271091, 0x009a0830, 0x00271091, 0x009a0910, 0x19080000, 0x009a0914, 0x19080000, 0x00030020,
    0x00000000, 0x00000000, 0x00030021, 0x009a0200, 0x028f9800, 0x00020016, 0x00000000,
];

/// Headless `SEQ_P5_TO_P8`: P5 (810 MHz) -> P8 (405 MHz).
///
/// Evidence class: original-driver mmiotrace observation
/// (run31 GP104 stock trace lines 10977876-10977985).
pub const SEQ_P5_TO_P8: [u32; 194] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910, 0x100c0000,
    0x009a0914, 0x100c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9000, 0x009a0314, 0x00000001,
    0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8,
    0x00230021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0x40878fe7, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xc08f8fe7, 0x009a0824,
    0x40878fe7, 0x001373f4, 0x00011111, 0x001373f4, 0x00011110, 0x001373f4, 0x00011100, 0x00132020,
    0x20030000, 0x00137320, 0x00000000, 0x00132024, 0x00043b01, 0x0013202c, 0x00000100, 0x00132028,
    0x10080010, 0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015,
    0x00020000, 0x0000fa00, 0x001b0021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4,
    0x00011110, 0x001373ec, 0x00010000, 0x001373f4, 0x00011111, 0x001373f4, 0x00001111, 0x00100750,
    0x04000009, 0x00100750, 0x04000001, 0x009a065c, 0x00000000, 0x009a0698, 0x06060606, 0x009a069c,
    0x06060606, 0x009a0694, 0x06100610, 0x009a0824, 0x40848fe7, 0x00020013, 0x0000012c, 0x00170021,
    0x009a0248, 0x041455a6, 0x009a0290, 0x0410190c, 0x009a0294, 0x24310289, 0x009a0298, 0x88050411,
    0x009a029c, 0x220018ec, 0x009a02a8, 0x0200860b, 0x009a02cc, 0x0a023900, 0x009a0808, 0x48000070,
    0x009a024c, 0x04052635, 0x009a08e0, 0x00000000, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0,
    0x000b0021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0338,
    0x00300023, 0x009a0300, 0x00000125, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0200, 0x828f9000,
    0x009a0318, 0x00000001, 0x009a0200, 0x028f9000, 0x0002002e, 0x000003e8, 0x00090021, 0x009a0978,
    0x887a3e0f, 0x009a0830, 0x00271091, 0x009a0910, 0x880a0000, 0x009a0914, 0x880a0000, 0x00020000,
    0x00000000, 0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00020001, 0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x00050021, 0x009a0830, 0x01271091,
    0x009a0830, 0x00271091, 0x00030020, 0x00000000, 0x00000000, 0x00030021, 0x009a0200, 0x028f9800,
    0x00020016, 0x00000000,
];

/// The FB init the stock driver runs at every load, before any MCLK switch: FB hub / FBPA / LTC
/// clock gating, FBIO delay and shadow banks (`0x9a065c` windows 0x10 and 0x20) and `0x9a0584`.
/// A warm card keeps these from the stock load; a card fresh from power-on does not.
///
/// Evidence class: original-driver mmiotrace observation (run42 COLD trace lines
/// 513746-513958; the same writes are in the run31 warm load at 452308-452499).
pub const COLD_FB_INIT: [(u32, u32); 66] = [
    (0x0010_0d10, 0x0000_c242),
    (0x0010_0d30, 0x0000_c242),
    (0x0010_0d3c, 0x0000_0242),
    (0x0010_0d48, 0x0000_c242),
    (0x0010_0c98, 0x0000_4242),
    (0x009a_0000, 0x0000_0043),
    (0x0017_e030, 0x0000_0044),
    (0x0017_e040, 0x0000_0044),
    (0x0017_e3e0, 0x0000_0044),
    (0x0017_e3c8, 0x0000_0044),
    (0x0010_0d14, 0x0000_0000),
    (0x0010_0c9c, 0x0000_0000),
    (0x0017_e050, 0x0000_0000),
    (0x0017_e35c, 0x0000_0000),
    (0x009a_0280, 0x0000_0000),
    (0x0013_c824, 0x0000_0000),
    (0x0013_dc08, 0x0000_0000),
    (0x0013_c924, 0x0000_0000),
    (0x0013_cbe4, 0x0000_0000),
    (0x0017_e2bc, 0x090d_0a07),
    (0x0098_4d98, 0x2222_2222),
    (0x0098_4d9c, 0x2222_2222),
    (0x0098_4da0, 0x2222_2222),
    (0x0098_4da4, 0x2222_2222),
    (0x0098_4da8, 0x2222_2222),
    (0x0098_4dac, 0x2222_2222),
    (0x0098_4d70, 0x0000_0000),
    (0x0098_4d74, 0x0000_0000),
    (0x0098_4d78, 0x0000_0000),
    (0x0098_4d7c, 0x0000_0000),
    (0x0098_4d80, 0x0000_0000),
    (0x0098_4d84, 0x0000_0000),
    (0x0098_4d88, 0x0000_0000),
    (0x0098_4d8c, 0x0000_0000),
    (0x0098_4d90, 0x0000_0000),
    (0x0098_4d94, 0x0000_0000),
    (0x009a_065c, 0x0000_0010),
    (0x0098_467c, 0xfff1_0000),
    (0x0098_4708, 0x0003_0002),
    (0x009a_070c, 0x0000_4848),
    (0x0090_06a0, 0x1010_1010),
    (0x0090_06a4, 0x1010_1010),
    (0x0090_46a0, 0x1010_1010),
    (0x0090_46a4, 0x1010_1010),
    (0x0090_86a0, 0x1010_1010),
    (0x0090_86a4, 0x1010_1010),
    (0x0090_c6a0, 0x1010_1010),
    (0x0090_c6a4, 0x1010_1010),
    (0x0098_46a8, 0x0f0f_0f0f),
    (0x0098_46ac, 0x0f0f_0f0f),
    (0x009a_065c, 0x0000_0020),
    (0x0098_467c, 0xffff_0000),
    (0x0098_4708, 0x0003_0550),
    (0x009a_070c, 0x0000_4848),
    (0x0090_06a0, 0x0303_0303),
    (0x0090_06a4, 0x0303_0303),
    (0x0090_46a0, 0x0303_0303),
    (0x0090_46a4, 0x0303_0303),
    (0x0090_86a0, 0x0303_0303),
    (0x0090_86a4, 0x0303_0303),
    (0x0090_c6a0, 0x0303_0303),
    (0x0090_c6a4, 0x0303_0303),
    (0x0098_46a8, 0x0303_0303),
    (0x0098_46ac, 0x0303_0303),
    (0x009a_065c, 0x0000_0000),
    (0x009a_0584, 0x0400_4000),
];

/// Training pattern RAM, part 1: 48 entries of `(0x9a0920/0x9a0924 select, data word)`, each
/// written as `0x968/0x96c = index << 8`, select, data, select | 0x100, data (both halves).
///
/// Evidence class: original-driver mmiotrace observation (run42 GP104 COLD stock trace
/// lines 933665-934144; identical in the run31 warm-load trace).
pub const PATTERN_A: [(u32, u32); 48] = [
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
];

/// Training pattern RAM, part 2: `0x9a0900[i]` (via `0x9a0968 = i`) and the same 256 words to
/// `0x9a0904[i]` (via `0x9a096c = i`).
///
/// Evidence class: original-driver mmiotrace observation (run42 lines 934145-935168).
pub const PATTERN_B: [u32; 256] = [
    0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff,
    0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff,
    0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa,
    0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa,
    0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000,
    0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000,
    0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00,
    0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00,
    0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff,
    0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff,
    0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa,
    0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0x00000000,
    0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000,
    0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x55555555,
    0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555,
    0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x0000ffff,
    0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff,
    0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x00ff00ff,
    0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff,
    0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00000000,
    0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000,
    0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x55555555,
    0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555,
    0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0x00000000, 0xffffffff,
    0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff,
    0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x55555555, 0xaaaaaaaa,
    0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa,
    0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x0000ffff, 0xffff0000,
    0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000,
    0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x00ff00ff, 0xff00ff00,
    0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00,
    0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00000000, 0xffffffff,
];

/// Headless `SEQ_COLD_LOAD_A`: cold load, first script (P8 entry from the power-on state).
///
/// Evidence class: original-driver mmiotrace observation
/// (run42 GP104 COLD stock trace lines 935336-935429).
pub const SEQ_COLD_LOAD_A: [u32; 168] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910, 0x000c0000,
    0x009a0914, 0x000c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000d0021, 0x009a0348, 0x00700088, 0x009a0200, 0x828f9000,
    0x009a0314, 0x00000001, 0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f,
    0x0002002e, 0x000003e8, 0x00330021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824,
    0x40878fe7, 0x009a1f38, 0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824,
    0xc08f8fe7, 0x009a0824, 0x40878fe7, 0x001373f4, 0x00010011, 0x001373f4, 0x00010010, 0x001373f4,
    0x00010000, 0x00132000, 0x18010000, 0x00132000, 0x18010002, 0x001373f4, 0x00010100, 0x001373f4,
    0x00010110, 0x001373ec, 0x00010000, 0x001373f4, 0x00010111, 0x001373f4, 0x00000111, 0x00100750,
    0x04000009, 0x00100750, 0x04000001, 0x009a065c, 0x00000000, 0x009a0698, 0x06060606, 0x009a069c,
    0x06060606, 0x009a0694, 0x06100610, 0x009a0824, 0x40848fe7, 0x00020013, 0x0000012c, 0x000b0021,
    0x009a08e0, 0x00000000, 0x009a0390, 0x00000000, 0x009a0394, 0x00000000, 0x009a0b00, 0x22222206,
    0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0, 0x000b0021, 0x009a0314, 0x00000001, 0x009a0310,
    0x00000001, 0x009a0210, 0x80000000, 0x009a0390, 0x00000000, 0x009a0300, 0x00000125, 0x0002002e,
    0x000003e8, 0x00090021, 0x009a0348, 0x00700088, 0x009a0200, 0x828f9000, 0x009a0318, 0x00000001,
    0x009a0200, 0x028f9000, 0x0002002e, 0x000003e8, 0x00090021, 0x009a0978, 0x887a3e0f, 0x009a0830,
    0x00271091, 0x009a0910, 0x880a0000, 0x009a0914, 0x880a0000, 0x00020000, 0x00000000, 0x00020001,
    0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f,
    0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00050021, 0x009a0830, 0x01271091, 0x009a0830, 0x00271091,
    0x00030020, 0x00000000, 0x00000000, 0x00030021, 0x009a0200, 0x028f9800, 0x00020016, 0x00000000,
];

/// Headless `SEQ_COLD_LOAD_B`: cold load, second script (P8 retrain).
///
/// Evidence class: original-driver mmiotrace observation
/// (run42 GP104 COLD stock trace lines 942779-942870).
pub const SEQ_COLD_LOAD_B: [u32; 165] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910, 0x080c0000,
    0x009a0914, 0x080c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9000, 0x009a0314, 0x00000001,
    0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8,
    0x00230021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0x40878fe7, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xc08f8fe7, 0x009a0824,
    0x40878fe7, 0x001373f4, 0x00010111, 0x001373f4, 0x00010110, 0x001373f4, 0x00010100, 0x001373f4,
    0x00010110, 0x001373ec, 0x00010000, 0x001373f4, 0x00010111, 0x001373f4, 0x00000111, 0x0000d630,
    0x00003000, 0x0000d604, 0x00000001, 0x0002002e, 0x0000fa00, 0x000f0021, 0x00100750, 0x04000009,
    0x00100750, 0x04000001, 0x009a065c, 0x00000000, 0x009a0698, 0x06060606, 0x009a069c, 0x06060606,
    0x009a0694, 0x06100610, 0x009a0824, 0x40848fe7, 0x00020013, 0x0000012c, 0x000d0021, 0x009a0604,
    0x00000001, 0x009a0614, 0x40033e77, 0x009a0610, 0x40033e77, 0x00100778, 0x82000433, 0x009a08e0,
    0x00000000, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0, 0x00090021, 0x009a0314, 0x00000001,
    0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0300, 0x00000125, 0x0002002e, 0x000003e8,
    0x00070021, 0x009a0200, 0x828f9000, 0x009a0318, 0x00000001, 0x009a0200, 0x028f9000, 0x0002002e,
    0x000003e8, 0x00090021, 0x009a0978, 0x887a3e0f, 0x009a0830, 0x00271091, 0x009a0910, 0x880a0000,
    0x009a0914, 0x880a0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974, 0x00030015, 0x0000000f,
    0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00908974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00050021, 0x009a0830, 0x01271091, 0x009a0830, 0x00271091, 0x00030020, 0x00000000, 0x00000000,
    0x00030021, 0x009a0200, 0x028f9800, 0x00020016, 0x00000000,
];

/// Headless `SEQ_COLD_P8_TO_P0`: cold load, P8 (405 MHz) -> P0 (4006 MHz).
///
/// Evidence class: original-driver mmiotrace observation
/// (run42 GP104 COLD stock trace lines 943575-943730).
pub const SEQ_COLD_P8_TO_P0: [u32; 290] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0330, 0x00100014, 0x0000d638, 0x00006000,
    0x0000d604, 0x00000001, 0x0002002e, 0x00004e20, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910,
    0x080c0000, 0x009a0914, 0x080c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021,
    0x009a0310, 0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9000, 0x009a0314,
    0x00000001, 0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e,
    0x000003e8, 0x00290021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78c8fe7,
    0x009a0d40, 0x0001e020, 0x00100750, 0x04000009, 0x00100750, 0x04000001, 0x009a0800, 0x00000000,
    0x001373f0, 0x00000003, 0x009a0830, 0x00679090, 0x001373f4, 0x00010111, 0x001373f4, 0x00010110,
    0x001373f4, 0x00010100, 0x00132020, 0x20030000, 0x00137320, 0x00000000, 0x00132030, 0x10000004,
    0x00132034, 0x09381000, 0x00132024, 0x00053401, 0x0013202c, 0x00000100, 0x00132028, 0x10080010,
    0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015, 0x00020000,
    0x0000fa00, 0x000d0021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4, 0x00000100,
    0x00132000, 0x98010000, 0x00132004, 0x00010e01, 0x00132000, 0x98010001, 0x00020000, 0x00000002,
    0x00020001, 0x00137390, 0x00030015, 0x00000002, 0x0000fa00, 0x001d0021, 0x001373f4, 0x00001100,
    0x001373f4, 0x00001110, 0x001373ec, 0x00030000, 0x001373f0, 0x00000002, 0x001373f4, 0x00001112,
    0x001373f4, 0x00000012, 0x009a0808, 0x48080070, 0x009a0200, 0x028f1000, 0x009a0824, 0xf78c8fe5,
    0x009a0808, 0x4aa80070, 0x009a0824, 0xf78c8f85, 0x009a1f38, 0x00010000, 0x009a1f34, 0x00010000,
    0x009a0d34, 0x00000000, 0x00020013, 0x0000012c, 0x00050021, 0x009a065c, 0x00000022, 0x009a060c,
    0xfd0020d0, 0x00020013, 0x0000012c, 0x00250021, 0x009a082c, 0x00050000, 0x009a0830, 0x0067a090,
    0x009a0248, 0x992844a7, 0x009a0290, 0x1c78dc58, 0x009a0294, 0x29278299, 0x009a0298, 0x881c0a00,
    0x009a029c, 0x230040ec, 0x009a02a0, 0xd5840032, 0x009a02a8, 0x0200860f, 0x009a02cc, 0x17143900,
    0x009a0614, 0x40044e77, 0x009a0610, 0x40044e77, 0x00100778, 0x82000444, 0x009a0250, 0x00000143,
    0x009a024c, 0x19052635, 0x009a1f30, 0x002c1803, 0x009a08e0, 0x00000000, 0x009a0090, 0x4000007e,
    0x0002002e, 0x000007d0, 0x000d0021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001, 0x009a0210,
    0x80000000, 0x009a0294, 0x25278299, 0x009a0910, 0xa4010000, 0x009a0914, 0xa4010000, 0x00020000,
    0x00000000, 0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00020001, 0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x0002002e, 0x000003e8, 0x00090021,
    0x009a0294, 0x29278299, 0x009a0338, 0x00300103, 0x009a0300, 0x00000825, 0x009a0354, 0x00800003,
    0x0002002e, 0x000003e8, 0x000b0021, 0x009a0344, 0x00600118, 0x009a0348, 0x00700000, 0x009a0200,
    0x828f1000, 0x009a0318, 0x00000001, 0x009a0200, 0x028f1000, 0x0002002e, 0x000003e8, 0x00070021,
    0x009a0978, 0x887e1e0f, 0x009a0910, 0xa40e0000, 0x009a0914, 0xa40e0000, 0x00020000, 0x00000000,
    0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0800,
    0x00000004, 0x009a0910, 0x250c0000, 0x009a0914, 0x250c0000, 0x00030020, 0x00000000, 0x00000000,
    0x00020016, 0x00000000,
];

#[cfg(test)]
mod tests {
    #[test]
    fn p8_entry_guard_matches_only_the_recorded_state() {
        // Values read back in runs 32/33/35 (note 0x4c4701d0 tag 0x0400).
        assert!(super::p8_entry_state_ok(0x9801_0002, 0x0004_3b01, 404_000));
        assert!(!super::p8_entry_state_ok(0x9803_0001, 0x0004_3b01, 404_000));
        assert!(!super::p8_entry_state_ok(0x9801_0002, 0x0005_3401, 404_000));
        assert!(!super::p8_entry_state_ok(0x9801_0002, 0x0004_3b01, 810_000));
        assert!(!super::p8_entry_state_ok(0x9801_0002, 0x0004_3b01, 0));
    }

    use super::*;

    /// Headless rule: no opcode `0x34` instruction and no display-range (0x610000-0x63ffff)
    /// word anywhere in the script.
    fn is_headless(words: &[u32]) -> bool {
        let mut i = 0usize;
        while i < words.len() {
            let size = (words[i] >> 16) as usize;
            if size == 0 || words[i] & 0xffff == 0x34 {
                return false;
            }
            i += size;
        }
        !words
            .iter()
            .any(|&w| (0x0061_0000..0x0064_0000).contains(&w))
    }

    #[test]
    fn headless_check_rejects_opcode_34_and_display_writes() {
        assert!(is_headless(&[0x0003_0020, 1, 0, 0x0001_0016]));
        assert!(!is_headless(&[
            0x0003_0020,
            1,
            0,
            0x0002_0034,
            0,
            0x0001_0016
        ]));
        assert!(!is_headless(&[
            0x0003_0020,
            1,
            0,
            0x0003_0021,
            0x0061_0000,
            0,
            0x0001_0016
        ]));
    }

    fn parses_to_exit(words: &[u32]) -> bool {
        let mut i = 0usize;
        while i < words.len() {
            let size = (words[i] >> 16) as usize;
            if size == 0 {
                return false;
            }
            if words[i] & 0xffff == 0x16 {
                return i + size == words.len();
            }
            i += size;
        }
        false
    }

    #[test]
    fn scripts_are_headless_and_end_in_exit() {
        for script in [
            &SEQ_P8_RETRAIN[..],
            &SEQ_P8_TO_P0,
            &SEQ_P0_TO_P2,
            &SEQ_P2_TO_P5_A,
            &SEQ_P2_TO_P5_B,
            &SEQ_P5_TO_P8,
        ] {
            assert!(parses_to_exit(script));
            assert_eq!(script[0], 0x0003_0020);
            assert_eq!(script[1], 1);
            assert!(script.len() * 4 <= super::super::gp10x_mclk_p0::SEQ_MAX_BYTES);
            assert!(is_headless(script));
        }
    }

    #[test]
    fn p8_to_p0_programs_the_traced_drampll() {
        let pos = SEQ_P8_TO_P0
            .windows(2)
            .position(|w| w == [0x0013_2004, 0x0001_0e01]);
        assert!(pos.is_some());
    }

    #[test]
    fn cold_entry_guard_matches_only_the_power_on_state() {
        assert!(cold_entry_state_ok(0x1801_0000, 0x0004_3b01, 404_492));
        assert!(!cold_entry_state_ok(0x9801_0002, 0x0004_3b01, 404_492));
        assert!(!cold_entry_state_ok(0x1801_0002, 0x0004_3b01, 404_492));
        assert!(!cold_entry_state_ok(0x1801_0000, 0x0004_3b01, 0));
        assert!(!p8_entry_state_ok(0x1801_0000, 0x0004_3b01, 404_492));
    }

    #[test]
    fn training_clean_needs_every_fbp_trained() {
        assert!(training_clean(|_| Some(0x10)));
        assert!(!training_clean(|reg| Some(
            if reg == 0x0090_0974 + 2 * FBP_STRIDE {
                0x0a
            } else {
                0
            }
        )));
        assert!(!training_clean(|reg| {
            if reg == 0x0090_0974 + 3 * FBP_STRIDE {
                None
            } else {
                Some(0)
            }
        }));
        // A PRI-error word has a clear low nibble but is not a training result.
        let pri_error_on_fbp1 = |reg| {
            Some(if reg == 0x0090_0974 + FBP_STRIDE {
                0xbadf_1100
            } else {
                0x10
            })
        };
        assert!(!training_clean(pri_error_on_fbp1));
        assert!(!training_clean(|reg| Some(if reg == 0x0090_0974 {
            u32::MAX
        } else {
            0
        })));
        assert!(training_status_ok(0x10));
        assert!(!training_status_ok(0xbadf_1100));
    }

    #[test]
    fn cold_prewrite_guard_accepts_only_recorded_values() {
        let power_on = |reg| match reg {
            0x0013_71c8 => Some(0x0000_0002),
            0x0013_7c00 => Some(0x0000_0104),
            0x0013_7450 => Some(0x8000_032a),
            _ => None,
        };
        assert!(cold_prewrite_state_ok(power_on));
        // Already at the written value: the skipped write is a no-op.
        assert!(cold_prewrite_state_ok(|reg| match reg {
            0x0013_7450 => Some(0x0000_032a),
            _ => power_on(reg),
        }));
        for bad_reg in [0x0013_71c8, 0x0013_7c00, 0x0013_7450] {
            assert!(!cold_prewrite_state_ok(|reg| if reg == bad_reg {
                Some(0x1234_5678)
            } else {
                power_on(reg)
            }));
            assert!(!cold_prewrite_state_ok(|reg| if reg == bad_reg {
                None
            } else {
                power_on(reg)
            }));
        }
    }

    #[test]
    fn cold_scripts_are_headless_and_end_in_exit() {
        for script in [&SEQ_COLD_LOAD_A[..], &SEQ_COLD_LOAD_B, &SEQ_COLD_P8_TO_P0] {
            assert!(parses_to_exit(script));
            assert_eq!(script[0], 0x0003_0020);
            assert_eq!(script[1], 1);
            assert!(script.len() * 4 <= super::super::gp10x_mclk_p0::SEQ_MAX_BYTES);
            assert!(is_headless(script));
        }
        // The cold switch programs the same DRAMPLL coefficient as the warm one.
        assert!(SEQ_COLD_P8_TO_P0
            .windows(2)
            .any(|w| w == [0x0013_2004, 0x0001_0e01]));
    }

    #[test]
    fn training_patterns_match_the_trace_shape() {
        assert_eq!(
            PATTERN_A
                .iter()
                .filter(|(b, _)| *b != 0 && *b != 0xff)
                .count(),
            0
        );
        assert_eq!(PATTERN_B[0], 0);
        assert_eq!(PATTERN_B[1], 0xffff_ffff);
        assert_eq!(PATTERN_B[255], 0xffff_ffff);
    }

    #[test]
    fn fbpa_050_matches_trace() {
        assert_eq!(fbpa_050_rmw(0xff10_04fd, true), 0xff10_10fd);
        assert_eq!(fbpa_050_rmw(0xff10_10ec, false), 0xff10_04ec);
    }

    #[test]
    fn scope_accepts_only_the_traced_board() {
        let ok = ScopeProbe {
            boot0: 0x1340_00a1,
            pci_id: 0x1b82_10de,
            strap: 0x0040_0080,
            fbp_count: 4,
            fuse_subp0: 0,
        };
        assert!(gp104_gddr5_scope(&ok));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            pci_id: 0x1b81_10de,
            ..ok
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            boot0: 0x1320_00a1,
            ..ok
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            fuse_subp0: 1,
            ..ok
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe { strap: 0x84, ..ok }));
        // A failed strap read must not pass as strap 0 (the mask clears the 0xbad bits).
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            strap: 0xbad0_0000,
            ..ok
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            strap: 0xbadf_1100,
            ..ok
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            strap: u32::MAX,
            ..ok
        }));
    }
}

// ---------------------------------------------------------------------------------------------
// GTX 1080 (GP104, GDDR5X, 10de:1b80) P8 (405 MHz) <-> P0 (5005 MHz).
//
// Evidence class: **original-driver mmiotrace observation**, owner-approved capture
// (2026-12-09, MSI GTX 1080 `10de:1b80`, NVIDIA 580.178.04, kernel 6.8.0-142, warm rebind of
// one GPU to the stock driver, then a 15 s CUDA load and idle). No NVIDIA binary or firmware was
// disassembled. Scripts were written by the stock driver through BAR3 at offset 0x210f60 and
// made headless with the same rule as the 1070 Ti tables above. The `0x9a04xx` SAFE / P0 / P5
// sets the stock driver wrote are identical to the GP102 ones (`gp10x_mclk_p0::FBPA_04XX_*`);
// the per-FBP `0x900050` speed field is the GP102 one (`0x44` / `0x50`), not the 1070 Ti one.
// P8 entry state read by the stock driver before its P8 -> P0 switch: `0x132000 = 0x98010002`,
// `0x132024 = 0x00043b01` (same as the 1070 Ti `P8_ENTRY_*`). Strap `0x101000 = 0x00400080`,
// 4 FBPs, `0x21c00 = 0`. A second capture of the stock driver's first load after a reboot (no
// stock load before it) gives the cold path; every script keeps the live pad calibration.
// ---------------------------------------------------------------------------------------------

pub const PCI_ID_GTX_1080: u32 = 0x1b80_10de;
pub const MCLK_P0_KHZ_GTX_1080: u32 = 5_005_000;

/// `0x900050 + fbp*0x4000` bits 15:8 on the GTX 1080 (`0x44` P8/safe, `0x50` P5/P0).
pub const fn fbpa_050_rmw_gddr5x(current: u32, high_speed: bool) -> u32 {
    (current & 0xffff_00ff) | if high_speed { 0x0000_5000 } else { 0x0000_4400 }
}

pub const FBPA_04XX_SAFE_GTX_1080: [(u32, u32); 6] = super::gp10x_mclk_p0::FBPA_04XX_SAFE;
pub const FBPA_04XX_P0_GTX_1080: [(u32, u32); 6] = super::gp10x_mclk_p0::FBPA_04XX_P0;
pub const FBPA_04XX_P5_GTX_1080: [(u32, u32); 6] = super::gp10x_mclk_p0::FBPA_04XX_P5;

/// P8 -> P0 on the GTX 1080: two traced scripts (PLL step A, then the final 5005 MHz lock).
pub const UP_P8_TO_P0_GTX_1080: [Step; 16] = [
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    Step::Write(0x0013_2000, 0x9801_0000),
    W137300,
    Step::SeqPad(&SEQ_1080_P8_TO_P0_A, 0x51),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_P0_GTX_1080),
    Step::Write(0x0013_7270, 0x8710_0003),
    Step::Fbpa050(true),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    W137300,
    Step::SeqPad(&SEQ_1080_P8_TO_P0_B, 0x52),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_P0_GTX_1080),
    Step::Fbpa050(true),
];

/// P0 -> P5 (trace 29332310-29334311) and P5 -> P8 (30606740-30615397) on the GTX 1080.
pub const DOWN_P0_TO_P8_GTX_1080: [Step; 16] = [
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    W137300,
    Step::SeqPad(&SEQ_1080_P0_TO_P5, 0x53),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    Step::Pairs(&FBPA_04XX_P5_GTX_1080),
    Step::Fbpa050(true),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    W137300,
    Step::SeqPad(&SEQ_1080_P5_TO_P8, 0x54),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    Step::Fbpa050(false),
];

/// Pad-calibration registers whose lower 16 bits the stock driver carries over from the current
/// value when it builds a GTX 1080 script (every traced script: upper 16 bits `0x3333` at P0,
/// `0x5555` at P5/P8, lower 16 bits equal to the value it read just before).
pub const PAD_CAL_REGS: [u32; 4] = [0x009a_0b04, 0x009a_0b08, 0x009a_0b14, 0x009a_0b18];

/// Rewrites the `PAD_CAL_REGS` values in the write lists of a headless SEQ script:
/// `(current & 0xffff) | (traced & 0xffff_0000)`. `None` if the script is malformed or a read fails.
pub fn patch_pad_cal(words: &mut [u32], mut read: impl FnMut(u32) -> Option<u32>) -> Option<()> {
    let mut current = [0u32; 4];
    for (slot, &reg) in current.iter_mut().zip(PAD_CAL_REGS.iter()) {
        *slot = read(reg)?;
        if *slot == u32::MAX || (*slot >> 20) == 0xbad {
            return None;
        }
    }
    let mut i = 0usize;
    while i < words.len() {
        let header = words[i];
        let n = (header >> 16) as usize;
        if n == 0 || i + n > words.len() {
            return None;
        }
        if header & 0xffff == 0x0021 {
            let mut k = i + 1;
            while k + 1 < i + n {
                if let Some(pos) = PAD_CAL_REGS.iter().position(|&r| r == words[k]) {
                    words[k + 1] = (current[pos] & 0xffff) | (words[k + 1] & 0xffff_0000);
                }
                k += 2;
            }
        }
        i += n;
    }
    Some(())
}

/// Cold P8 -> P0 on the GTX 1080 (stock driver's first load after power-on, cold trace lines
/// 3079661-3519644), then step B of the warm switch so the card ends in the same P0 state the
/// warm path and `DOWN_P0_TO_P8_GTX_1080` start from.
pub const UP_COLD_P8_TO_P0_GTX_1080: [Step; 33] = [
    Step::WriteIf(0x0013_71c8, 0x0000_0002, 0x0000_0000),
    Step::WriteIf(0x0013_7c00, 0x0000_0104, 0x0000_00c4),
    Step::WriteIf(0x0013_7450, 0x8000_032a, 0x0000_032a),
    Step::WriteIf(0x0013_7434, 0x0000_0000, 0x0000_0001),
    Step::Pairs(&COLD_FB_INIT_GTX_1080),
    Step::WriteIf(0x009a_0160, 0x0000_0003, 0x0000_0013),
    Step::Fbpa050(false),
    Step::Write(0x0013_7270, 0x8710_0006),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    Step::TrainingPatternsX(&PATTERN_GTX_1080),
    W137300,
    Step::SeqPad(&SEQ_1080_COLD_INIT, 0x55),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    Step::WriteIf(0x0013_71d0, 0x8710_0001, 0x8710_0202),
    Step::WriteIf(0x0013_71d8, 0x8710_0001, 0x8710_0202),
    Step::Fbpa050(false),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    Step::Write(0x0013_2000, 0x1801_0000),
    W137300,
    Step::SeqPad(&SEQ_1080_COLD_P8_TO_P0, 0x56),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_P0_GTX_1080),
    Step::Write(0x0013_7270, 0x8710_0003),
    Step::Fbpa050(true),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    W137300,
    Step::SeqPad(&SEQ_1080_P8_TO_P0_B, 0x52),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_P0_GTX_1080),
    Step::Fbpa050(true),
];

/// One traced GP104 board: its `0x900050` speed field and its recorded step lists.
#[derive(Clone, Copy, Debug)]
pub struct Board {
    pub pci_id: u32,
    pub gddr5x: bool,
    pub mclk_p0_khz: u32,
    pub up: &'static [Step],
    pub down: &'static [Step],
    /// Steps from a power-on card (no stock load this boot); `None` when not traced yet.
    pub cold_up: Option<&'static [Step]>,
    /// `up` with the DRAMPLL coefficient written in the P8 -> P0 script (`Step::SeqPadDram`),
    /// for an opt-in P0 memory clock other than the traced one; `None` = traced clock only.
    pub up_dram: Option<&'static [Step]>,
    /// The traced P0 DRAMPLL coefficient (`0x132004`) this board's `up` relies on and that the
    /// driver puts back at P8 after a switch with another coefficient.
    pub p0_drampll: Option<u32>,
}

impl Board {
    pub const fn fbpa_050_rmw(&self, current: u32, high_speed: bool) -> u32 {
        if self.gddr5x {
            fbpa_050_rmw_gddr5x(current, high_speed)
        } else {
            fbpa_050_rmw(current, high_speed)
        }
    }
}

pub const BOARDS: [Board; 3] = [
    Board {
        pci_id: PCI_ID_GTX_1070_TI,
        gddr5x: false,
        mclk_p0_khz: MCLK_P0_KHZ,
        up: &UP_P8_TO_P0,
        down: &DOWN_P0_TO_P8,
        cold_up: Some(&UP_COLD_P8_TO_P0),
        up_dram: None,
        p0_drampll: None,
    },
    Board {
        pci_id: PCI_ID_GTX_1080,
        gddr5x: true,
        mclk_p0_khz: MCLK_P0_KHZ_GTX_1080,
        up: &UP_P8_TO_P0_GTX_1080,
        down: &DOWN_P0_TO_P8_GTX_1080,
        cold_up: Some(&UP_COLD_P8_TO_P0_GTX_1080),
        up_dram: None,
        p0_drampll: None,
    },
    Board {
        pci_id: PCI_ID_QUADRO_P5000,
        gddr5x: true,
        mclk_p0_khz: MCLK_P0_KHZ_QUADRO_P5000,
        up: &UP_P8_TO_P0_QUADRO_P5000,
        down: &DOWN_P0_TO_P8_QUADRO_P5000,
        cold_up: None,
        up_dram: Some(&UP_P8_TO_P0_QUADRO_P5000_DRAMPLL),
        p0_drampll: Some(P5000_DRAMPLL_P0),
    },
];

/// The traced GP104 board with this PCI vendor/device word (`0x88000`), if any.
pub fn board_for(pci_id: u32) -> Option<&'static Board> {
    BOARDS.iter().find(|board| board.pci_id == pci_id)
}

/// Headless GTX 1080 `SEQ_1080_P8_TO_P0_A`: P8 405 MHz -> P0 PLL step A (trace lines 24498515-24503007, script at 24502091).
pub const SEQ_1080_P8_TO_P0_A: [u32; 281] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0330, 0x00100014, 0x0000d638, 0x00006000,
    0x0000d604, 0x00000001, 0x0002002e, 0x00004e20, 0x00090021, 0x009a0200, 0x028f9002, 0x009a0910,
    0x080c0000, 0x009a0914, 0x080c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021,
    0x009a0310, 0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9002, 0x009a0314,
    0x00000001, 0x009a0200, 0x028f9002, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e,
    0x000003e8, 0x00250021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78c8fe7,
    0x009a0d40, 0x0001e020, 0x009a0800, 0x00000000, 0x001373f0, 0x00000003, 0x009a0830, 0x00679090,
    0x001373f4, 0x00011111, 0x001373f4, 0x00011110, 0x001373f4, 0x00011100, 0x00132020, 0x20030000,
    0x00137320, 0x00000000, 0x00132030, 0x00000002, 0x00132034, 0xfcb50000, 0x00132024, 0x00053301,
    0x0013202c, 0x00000100, 0x00132028, 0x10080010, 0x00132020, 0x20030001, 0x00020000, 0x00020000,
    0x00020001, 0x00137390, 0x00030015, 0x00020000, 0x0000fa00, 0x000d0021, 0x0013202c, 0x00000300,
    0x00132028, 0x10040010, 0x001373f4, 0x00001100, 0x00132000, 0x98010000, 0x00132004, 0x00011201,
    0x00132000, 0x98010001, 0x00020000, 0x00000002, 0x00020001, 0x00137390, 0x00030015, 0x00000002,
    0x0000fa00, 0x001b0021, 0x001373f4, 0x00001110, 0x001373ec, 0x00030000, 0x001373f0, 0x00000002,
    0x001373f4, 0x00001112, 0x001373f4, 0x00000012, 0x009a0808, 0x48080070, 0x009a0200, 0x028f1002,
    0x009a0824, 0xf78c8fe5, 0x009a0808, 0x4aa80070, 0x009a0824, 0xf78c8f85, 0x009a1f38, 0x00010000,
    0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x00020013, 0x0000012c, 0x00030021, 0x009a065c,
    0x00000022, 0x00020013, 0x0000012c, 0x003b0021, 0x009a082c, 0x00050000, 0x009a0830, 0x0067a090,
    0x009a0248, 0x19144444, 0x009a0290, 0x13408a33, 0x009a0294, 0x30f54391, 0x009a0298, 0x55140700,
    0x009a029c, 0x2200294a, 0x009a02a0, 0x6d830032, 0x009a02a4, 0x747270a2, 0x009a02a8, 0x51000608,
    0x009a02cc, 0x0a053400, 0x009a02e8, 0x00000007, 0x009a0200, 0x02871003, 0x009a0614, 0x60066e77,
    0x009a0610, 0x60066e77, 0x00100778, 0x82000666, 0x009a024c, 0x190405ea, 0x009a1f30, 0x002c1803,
    0x009a0590, 0x0b020f08, 0x009a08e0, 0x00000011, 0x009a0390, 0x2a80052a, 0x009a0508, 0x80000001,
    0x009a082c, 0x00058000, 0x009a0b04, 0x33332946, 0x009a0b14, 0x3333e4e4, 0x009a0b08, 0x33339d34,
    0x009a0b18, 0x3333e4e4, 0x009a08d0, 0x000f000f, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0,
    0x000f0021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0390,
    0x2a80052b, 0x009a0338, 0x00300103, 0x009a0300, 0x00000067, 0x009a0354, 0x00800622, 0x0002002e,
    0x000003e8, 0x00030021, 0x009a0330, 0x00100094, 0x00020013, 0x000007d0, 0x000b0021, 0x009a0340,
    0x00500800, 0x009a0348, 0x00700000, 0x009a0200, 0x82871003, 0x009a0318, 0x00000001, 0x009a0200,
    0x02871003, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0978, 0x887e1e0f, 0x009a0910, 0xa40e0000,
    0x009a0914, 0xa40e0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974, 0x00030015, 0x0000000f,
    0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00908974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015, 0x0000000f, 0x0007a120,
    0x0002002e, 0x000003e8, 0x00070021, 0x009a0800, 0x00000004, 0x009a0910, 0x250c0000, 0x009a0914,
    0x250c0000, 0x00030020, 0x00000000, 0x00000000, 0x00030021, 0x0017e298, 0x15511554, 0x00020016,
    0x00000000,
];

/// Headless GTX 1080 `SEQ_1080_P8_TO_P0_B`: P0 PLL step B, final 5005 MHz (trace lines 24507144-24508996, script at 24508479).
pub const SEQ_1080_P8_TO_P0_B: [u32; 186] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0910, 0x240c0000, 0x009a0914, 0x240c0000,
    0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310, 0x00000001, 0x0002002e,
    0x000003e8, 0x000b0021, 0x009a0200, 0x82871003, 0x009a0314, 0x00000001, 0x009a0200, 0x02871003,
    0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8, 0x001f0021, 0x009a0698,
    0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78c8fe7, 0x009a0800, 0x00000000, 0x001373f4,
    0x00001112, 0x001373f4, 0x00001110, 0x001373f4, 0x00001100, 0x00132020, 0x20030000, 0x00137320,
    0x00000000, 0x00132030, 0x10001005, 0x00132034, 0x0c3a1000, 0x00132024, 0x00063a01, 0x0013202c,
    0x00000100, 0x00132028, 0x10080010, 0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001,
    0x00137390, 0x00030015, 0x00020000, 0x0000fa00, 0x000b0021, 0x0013202c, 0x00000300, 0x00132028,
    0x10040010, 0x00132000, 0x98030000, 0x00132004, 0x00011101, 0x00132000, 0x98030001, 0x00020000,
    0x00000002, 0x00020001, 0x00137390, 0x00030015, 0x00000002, 0x0000fa00, 0x00130021, 0x001373f4,
    0x00001110, 0x001373ec, 0x00030000, 0x001373f4, 0x00001112, 0x001373f4, 0x00000012, 0x009a0824,
    0xf78c8fe5, 0x009a0824, 0xf78c8f85, 0x009a1f38, 0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34,
    0x00000000, 0x00020013, 0x0000012c, 0x00030021, 0x009a065c, 0x00000022, 0x00020013, 0x0000012c,
    0x00090021, 0x009a08e0, 0x00000011, 0x009a0390, 0x2a80052a, 0x009a0b14, 0x3333e3e3, 0x009a0090,
    0x4000007e, 0x0002002e, 0x000007d0, 0x00090021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001,
    0x009a0210, 0x80000000, 0x009a0300, 0x00000067, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0200,
    0x82871003, 0x009a0318, 0x00000001, 0x009a0200, 0x02871003, 0x0002002e, 0x000003e8, 0x00070021,
    0x009a0978, 0x887e1e0f, 0x009a0910, 0xa40e0000, 0x009a0914, 0xa40e0000, 0x00020000, 0x00000000,
    0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0800,
    0x00000004, 0x009a0910, 0x250c0000, 0x009a0914, 0x250c0000, 0x00030020, 0x00000000, 0x00000000,
    0x00020016, 0x00000000,
];

/// Headless GTX 1080 `SEQ_1080_P0_TO_P5`: P0 -> P5 810 MHz (trace lines 29332310-29334311, script at 29332553).
pub const SEQ_1080_P0_TO_P5: [u32; 279] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0910, 0x240c0000, 0x009a0914, 0x240c0000,
    0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310, 0x00000001, 0x0002002e,
    0x000003e8, 0x000b0021, 0x009a0200, 0x82871003, 0x009a0314, 0x00000001, 0x009a0200, 0x02871003,
    0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8, 0x00350021, 0x009a0698,
    0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78f8f85, 0x009a1f38, 0x00010000, 0x009a1f34,
    0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xf78f8fe7, 0x009a0d40, 0x0001e000, 0x009a0824,
    0x40878fe7, 0x009a0808, 0x4aa00070, 0x009a0200, 0x02879003, 0x009a0830, 0x01672090, 0x009a0830,
    0x00672090, 0x001373f4, 0x00001112, 0x001373f4, 0x00001110, 0x001373f4, 0x00001100, 0x00132000,
    0x98030000, 0x00132000, 0x98030002, 0x00132020, 0x20030000, 0x00137320, 0x00000000, 0x00132030,
    0x10000006, 0x00132034, 0x06671000, 0x00132024, 0x00023b01, 0x0013202c, 0x00000100, 0x00132028,
    0x10080010, 0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015,
    0x00020000, 0x0000fa00, 0x001f0021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4,
    0x00011100, 0x001373f4, 0x00011110, 0x001373f0, 0x00000001, 0x001373ec, 0x00010000, 0x001373f4,
    0x00011111, 0x001373f4, 0x00001111, 0x009a0830, 0x00272091, 0x009a065c, 0x00000011, 0x009a0670,
    0xb4081306, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0694, 0x060c060c, 0x009a0824,
    0x40848fe7, 0x00020013, 0x0000012c, 0x0002002e, 0x00002710, 0x003f0021, 0x009a0670, 0x34081306,
    0x009a0590, 0x0b000f08, 0x009a082c, 0x00158000, 0x009a0830, 0x00271091, 0x009a0248, 0x09144444,
    0x009a0290, 0x07162d12, 0x009a0294, 0x2411c289, 0x009a0298, 0xaa070411, 0x009a029c, 0x2200194a,
    0x009a02a0, 0xd3618032, 0x009a02a4, 0xa6b270a2, 0x009a02a8, 0x0100860b, 0x009a02cc, 0x0a023900,
    0x009a02e8, 0x00000006, 0x009a0200, 0x028f9002, 0x009a0614, 0x30033e77, 0x009a0610, 0x30033e77,
    0x009a0808, 0x4aa00050, 0x00100778, 0x82000333, 0x009a024c, 0x090405ea, 0x009a1f30, 0x002c1603,
    0x009a08e0, 0x00000000, 0x009a0390, 0x0000092a, 0x009a0508, 0x8000000a, 0x009a082c, 0x00150000,
    0x009a0b04, 0x55552a45, 0x009a0b14, 0x5555e0e0, 0x009a0b08, 0x55559e35, 0x009a0b18, 0x5555e0e0,
    0x009a08d0, 0x00330033, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0, 0x000f0021, 0x009a0314,
    0x00000001, 0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0390, 0x0000092a, 0x009a0338,
    0x00300123, 0x009a0300, 0x00000325, 0x009a0354, 0x00800400, 0x0002002e, 0x000003e8, 0x000b0021,
    0x009a0330, 0x00100030, 0x009a0340, 0x005002c0, 0x009a0348, 0x007000c8, 0x0000d638, 0x00003000,
    0x0000d604, 0x00000001, 0x0002002e, 0x00004e20, 0x00070021, 0x009a0200, 0x828f9002, 0x009a0318,
    0x00000001, 0x009a0200, 0x028f9002, 0x0002002e, 0x000003e8, 0x00090021, 0x009a0978, 0x887a1e0b,
    0x009a0830, 0x00271091, 0x009a0910, 0x980a0000, 0x009a0914, 0x980a0000, 0x00020000, 0x00000000,
    0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x00090021, 0x009a0830, 0x01271091, 0x009a0830,
    0x00271091, 0x009a0910, 0x19080000, 0x009a0914, 0x19080000, 0x00030020, 0x00000000, 0x00000000,
    0x00050021, 0x009a0200, 0x028f9802, 0x0017e298, 0x00000000, 0x00020016, 0x00000000,
];

/// Headless GTX 1080 `SEQ_1080_P5_TO_P8`: P5 -> P8 405 MHz (trace lines 30606740-30615397, script at 30609082).
pub const SEQ_1080_P5_TO_P8: [u32; 190] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x028f9002, 0x009a0910, 0x100c0000,
    0x009a0914, 0x100c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9002, 0x009a0314, 0x00000001,
    0x009a0200, 0x028f9002, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8,
    0x00230021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0x40878fe7, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xc08f8fe7, 0x009a0824,
    0x40878fe7, 0x001373f4, 0x00011111, 0x001373f4, 0x00011110, 0x001373f4, 0x00011100, 0x00132020,
    0x20030000, 0x00137320, 0x00000000, 0x00132024, 0x00043b01, 0x0013202c, 0x00000100, 0x00132028,
    0x10080010, 0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015,
    0x00020000, 0x0000fa00, 0x00170021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4,
    0x00011110, 0x001373ec, 0x00010000, 0x001373f4, 0x00011111, 0x001373f4, 0x00001111, 0x009a065c,
    0x00000000, 0x009a0698, 0x06060606, 0x009a069c, 0x06060606, 0x009a0694, 0x060c060c, 0x009a0824,
    0x40848fe7, 0x00020013, 0x0000012c, 0x00150021, 0x009a0248, 0x05144444, 0x009a0290, 0x040c170a,
    0x009a0294, 0x24110289, 0x009a0298, 0xaa040311, 0x009a02cc, 0x0a013900, 0x009a0808, 0x48000070,
    0x009a024c, 0x050405ea, 0x009a08e0, 0x00000000, 0x009a0b14, 0x5555e0e0, 0x009a0090, 0x4000007e,
    0x0002002e, 0x000007d0, 0x000b0021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001, 0x009a0210,
    0x80000000, 0x009a0338, 0x00300023, 0x009a0300, 0x00000025, 0x0002002e, 0x000003e8, 0x00090021,
    0x009a0340, 0x00500180, 0x009a0200, 0x828f9002, 0x009a0318, 0x00000001, 0x009a0200, 0x028f9002,
    0x0002002e, 0x000003e8, 0x00090021, 0x009a0978, 0x887a3e0f, 0x009a0830, 0x00271091, 0x009a0910,
    0x880a0000, 0x009a0914, 0x880a0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015, 0x0000000f,
    0x0007a120, 0x00050021, 0x009a0830, 0x01271091, 0x009a0830, 0x00271091, 0x00030020, 0x00000000,
    0x00000000, 0x00030021, 0x009a0200, 0x028f9802, 0x00020016, 0x00000000,
];

/// Cold FB init the stock driver ran at its first load after power-on (GTX 1080 cold trace
/// lines 3081447-3081715; interrupt, timer and display writes dropped). Unlike the 1070 Ti it
/// trains both FBIO shadow banks (`0x22222222` then `0x44444444`).
pub const COLD_FB_INIT_GTX_1080: [(u32, u32); 84] = [
    (0x00100d10, 0x0000c242),
    (0x00100d30, 0x0000c242),
    (0x00100d3c, 0x00000242),
    (0x00100d48, 0x0000c242),
    (0x00100c98, 0x00004242),
    (0x009a0000, 0x00000043),
    (0x0017e030, 0x00000044),
    (0x0017e040, 0x00000044),
    (0x0017e3e0, 0x00000044),
    (0x0017e3c8, 0x00000044),
    (0x00100d14, 0x00000000),
    (0x00100c9c, 0x00000000),
    (0x0017e050, 0x00000000),
    (0x0017e35c, 0x00000000),
    (0x009a0280, 0x00000000),
    (0x0013c824, 0x00000000),
    (0x0013dc08, 0x00000000),
    (0x0013c924, 0x00000000),
    (0x0013cbe4, 0x00000000),
    (0x0017e2bc, 0x090d0a07),
    (0x00984d98, 0x22222222),
    (0x00984d9c, 0x22222222),
    (0x00984da0, 0x22222222),
    (0x00984da4, 0x22222222),
    (0x00984da8, 0x22222222),
    (0x00984dac, 0x22222222),
    (0x00984d70, 0x00000000),
    (0x00984d74, 0x00000000),
    (0x00984d78, 0x00000000),
    (0x00984d7c, 0x00000000),
    (0x00984d80, 0x00000000),
    (0x00984d84, 0x00000000),
    (0x00984d88, 0x00000000),
    (0x00984d8c, 0x00000000),
    (0x00984d90, 0x00000000),
    (0x00984d94, 0x00000000),
    (0x009a08e0, 0x00000010),
    (0x00984d98, 0x44444444),
    (0x00984d9c, 0x44444444),
    (0x00984da0, 0x44444444),
    (0x00984da4, 0x44444444),
    (0x00984da8, 0x44444444),
    (0x00984dac, 0x44444444),
    (0x00984d70, 0x00000000),
    (0x00984d74, 0x00000000),
    (0x00984d78, 0x00000000),
    (0x00984d7c, 0x00000000),
    (0x00984d80, 0x00000000),
    (0x00984d84, 0x00000000),
    (0x00984d88, 0x00000000),
    (0x00984d8c, 0x00000000),
    (0x00984d90, 0x00000000),
    (0x00984d94, 0x00000000),
    (0x009a08e0, 0x00000000),
    (0x009a065c, 0x00000010),
    (0x0098467c, 0xfff10000),
    (0x00984708, 0x00030002),
    (0x009a070c, 0x00004848),
    (0x009006a0, 0x12121212),
    (0x009006a4, 0x12121212),
    (0x009046a0, 0x12121212),
    (0x009046a4, 0x12121212),
    (0x009086a0, 0x12121212),
    (0x009086a4, 0x12121212),
    (0x0090c6a0, 0x12121212),
    (0x0090c6a4, 0x12121212),
    (0x009846a8, 0x0f0f0f0f),
    (0x009846ac, 0x0f0f0f0f),
    (0x009a065c, 0x00000020),
    (0x0098467c, 0xffff0000),
    (0x00984708, 0x00030550),
    (0x009a070c, 0x00005353),
    (0x009006a0, 0x03030303),
    (0x009006a4, 0x03030303),
    (0x009046a0, 0x03030303),
    (0x009046a4, 0x03030303),
    (0x009086a0, 0x03030303),
    (0x009086a4, 0x03030303),
    (0x0090c6a0, 0x03030303),
    (0x0090c6a4, 0x03030303),
    (0x009846a8, 0x03030303),
    (0x009846ac, 0x03030303),
    (0x009a065c, 0x00000000),
    (0x009a0584, 0x04004000),
];

/// GDDR5X training pattern RAM (cold trace lines 3510508-3511467): `(pattern byte, word)` per
/// entry, written in the GP102 ten-write order (`gp10x_mclk_p0::pattern_ram_writes`).
pub const PATTERN_GTX_1080: [(u32, u32); 96] = [
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0x00, 0x0000ffff),
    (0xff, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
];

/// Headless cold-load P8 training at 405 MHz (cold trace lines 3510438-3512949).
pub const SEQ_1080_COLD_INIT: [u32; 168] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910, 0x000c0000,
    0x009a0914, 0x000c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000d0021, 0x009a035c, 0x00e00000, 0x009a0200, 0x828f9000,
    0x009a0314, 0x00000001, 0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f,
    0x0002002e, 0x000003e8, 0x002f0021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824,
    0x40878fe7, 0x009a1f38, 0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824,
    0xc08f8fe7, 0x009a0824, 0x40878fe7, 0x001373f4, 0x00010011, 0x001373f4, 0x00010010, 0x001373f4,
    0x00010000, 0x00132000, 0x18010000, 0x00132000, 0x18010002, 0x001373f4, 0x00010100, 0x001373f4,
    0x00010110, 0x001373ec, 0x00010000, 0x001373f4, 0x00010111, 0x001373f4, 0x00000111, 0x009a065c,
    0x00000000, 0x009a0698, 0x06060606, 0x009a069c, 0x06060606, 0x009a0694, 0x060c060c, 0x009a0824,
    0x40848fe7, 0x00020013, 0x0000012c, 0x000f0021, 0x009a0200, 0x028f9002, 0x009a1f30, 0x002c1603,
    0x009a08e0, 0x00000000, 0x009a0390, 0x0000092a, 0x009a0394, 0x00003041, 0x009a0b00, 0x22222206,
    0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0, 0x000d0021, 0x009a0314, 0x00000001, 0x009a0310,
    0x00000001, 0x009a0210, 0x80000000, 0x009a0390, 0x0000092a, 0x009a0338, 0x00300023, 0x009a0300,
    0x00000025, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0200, 0x828f9002, 0x009a0318, 0x00000001,
    0x009a0200, 0x028f9002, 0x0002002e, 0x000003e8, 0x00090021, 0x009a0978, 0x887a3e0f, 0x009a0830,
    0x00271091, 0x009a0910, 0x880a0000, 0x009a0914, 0x880a0000, 0x00020000, 0x00000000, 0x00020001,
    0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f,
    0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00050021, 0x009a0830, 0x01271091, 0x009a0830, 0x00271091,
    0x00030020, 0x00000000, 0x00000000, 0x00030021, 0x009a0200, 0x028f9802, 0x00020016, 0x00000000,
];

/// Headless cold P8 -> P0 5005 MHz from the power-on PLL state (cold trace 3517362-3519644).
pub const SEQ_1080_COLD_P8_TO_P0: [u32; 283] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0330, 0x00100014, 0x0000d638, 0x00006000,
    0x0000d604, 0x00000001, 0x0002002e, 0x00004e20, 0x00090021, 0x009a0200, 0x028f9002, 0x009a0910,
    0x080c0000, 0x009a0914, 0x080c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021,
    0x009a0310, 0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9002, 0x009a0314,
    0x00000001, 0x009a0200, 0x028f9002, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e,
    0x000003e8, 0x00250021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78c8fe7,
    0x009a0d40, 0x0001e020, 0x009a0800, 0x00000000, 0x001373f0, 0x00000003, 0x009a0830, 0x00679090,
    0x001373f4, 0x00010111, 0x001373f4, 0x00010110, 0x001373f4, 0x00010100, 0x00132020, 0x20030000,
    0x00137320, 0x00000000, 0x00132030, 0x00000002, 0x00132034, 0xfcb50000, 0x00132024, 0x00053301,
    0x0013202c, 0x00000100, 0x00132028, 0x10080010, 0x00132020, 0x20030001, 0x00020000, 0x00020000,
    0x00020001, 0x00137390, 0x00030015, 0x00020000, 0x0000fa00, 0x000d0021, 0x0013202c, 0x00000300,
    0x00132028, 0x10040010, 0x001373f4, 0x00000100, 0x00132000, 0x98010000, 0x00132004, 0x00011201,
    0x00132000, 0x98010001, 0x00020000, 0x00000002, 0x00020001, 0x00137390, 0x00030015, 0x00000002,
    0x0000fa00, 0x001d0021, 0x001373f4, 0x00001100, 0x001373f4, 0x00001110, 0x001373ec, 0x00030000,
    0x001373f0, 0x00000002, 0x001373f4, 0x00001112, 0x001373f4, 0x00000012, 0x009a0808, 0x48080070,
    0x009a0200, 0x028f1002, 0x009a0824, 0xf78c8fe5, 0x009a0808, 0x4aa80070, 0x009a0824, 0xf78c8f85,
    0x009a1f38, 0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x00020013, 0x0000012c,
    0x00030021, 0x009a065c, 0x00000022, 0x00020013, 0x0000012c, 0x003b0021, 0x009a082c, 0x00050000,
    0x009a0830, 0x0067a090, 0x009a0248, 0x19144444, 0x009a0290, 0x13408a33, 0x009a0294, 0x30f54391,
    0x009a0298, 0x55140700, 0x009a029c, 0x2200294a, 0x009a02a0, 0x6d830032, 0x009a02a4, 0x747270a2,
    0x009a02a8, 0x51000608, 0x009a02cc, 0x0a053400, 0x009a02e8, 0x00000007, 0x009a0200, 0x02871003,
    0x009a0614, 0x60066e77, 0x009a0610, 0x60066e77, 0x00100778, 0x82000666, 0x009a024c, 0x190405ea,
    0x009a1f30, 0x002c1803, 0x009a0590, 0x0b020f08, 0x009a08e0, 0x00000011, 0x009a0390, 0x2a80052a,
    0x009a0508, 0x80000001, 0x009a082c, 0x00058000, 0x009a0b04, 0x33330000, 0x009a0b14, 0x33330000,
    0x009a0b08, 0x33330000, 0x009a0b18, 0x33330000, 0x009a08d0, 0x000f000f, 0x009a0090, 0x4000007e,
    0x0002002e, 0x000007d0, 0x000f0021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001, 0x009a0210,
    0x80000000, 0x009a0390, 0x2a80052b, 0x009a0338, 0x00300103, 0x009a0300, 0x00000067, 0x009a0354,
    0x00800622, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0330, 0x00100094, 0x00020013, 0x000007d0,
    0x000b0021, 0x009a0340, 0x00500800, 0x009a0348, 0x00700000, 0x009a0200, 0x82871003, 0x009a0318,
    0x00000001, 0x009a0200, 0x02871003, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0978, 0x887e1e0f,
    0x009a0910, 0xa40e0000, 0x009a0914, 0xa40e0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015,
    0x0000000f, 0x0007a120, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0800, 0x00000004, 0x009a0910,
    0x250c0000, 0x009a0914, 0x250c0000, 0x00030020, 0x00000000, 0x00000000, 0x00030021, 0x0017e298,
    0x15511554, 0x00020016, 0x00000000,
];

// ---------------------------------------------------------------------------------------------
// Quadro P5000 (GP104GL A1, GDDR5X 16 GiB, 10de:1bb0) P8 (405 MHz) <-> P0 (4513 MHz).
//
// Evidence class: **original-driver mmiotrace observation**, owner-approved capture
// (2026-12-10, Quadro P5000 `10de:1bb0`, VBIOS 86.04.69.00.20, NVIDIA 580.173.02 inside a
// QEMU/KVM guest with the card passed through; `p5000-stock-cold-warm`: a cold load after a bus
// reset, then a warm reload, each with nvidia-smi, a CUDA load and ~46 s idle). No NVIDIA binary
// or firmware was disassembled. Extracted by `gen_p5000_mclk.py` (kept with the capture, not in
// this repository) with the GTX 1080 method: the stock driver wrote each script through BAR3 at
// offset 0x210f60, and the headless rule is the one above (drop the PDISP vblank preamble before
// `FB_STOP(1)`, every opcode `0x34`, and the `0x62c000` display write).
//
// What the trace shows for this board:
// - Every stock RmInitAdapter (5 of 5) retrains at P8 and then switches P8 -> P0 in ONE PLL step
//   (REFMPLL `0x132024 = 0x00063a01`, SDM `0x132034 = 0x0c3a1000`, 265.5 MHz; DRAMPLL
//   `0x132004 = 0x00011101` x17 is kept from the stock load and not rewritten = 4513.5 MHz).
//   The host steps around the scripts are the same in all five cycles.
// - Down: in both idle phases the stock driver went P0 -> P5 -> P8 (as traced on the GTX 1080);
//   `0x137270` was `0x87100006` during both scripts and went back to `0x87100003` at unload.
// - The `0x9a04xx` SAFE / P0 / P5 sets are the GP102 ones; the per-FBP `0x900050` speed field is
//   the GDDR5X `0x44` / `0x50` one. P8 entry state read by the stock driver: `0x132000 =
//   0x98010002`, `0x132024 = 0x00043b01` (`P8_ENTRY_*`). Strap `0x101000 = 0x00400080`, 4 FBPs,
//   `0x21c00 = 0`, `0x9a0590` = `0x0b000f08` at P8 and `0x0b020f08` at P0.
// - Every script keeps the live `PAD_CAL_REGS` lower halves (all 20 uploads: lower 16 bits equal
//   to the value read just before; upper 16 bits `0x3333` at P0, `0x5555` at P5/P8).
// - Every instance of each script agrees word for word outside those lower halves (P8 retrain
//   and P8 -> P0: 5 uploads each, P0 -> P5 and P5 -> P8: 2 each, cold and warm cycles).
// - No cold path: the traced cold load ran the stock driver's own devinit on an un-POSTed card,
//   which nvidia_rs does not do for this board, so a card not left at P8 by the stock driver is
//   refused (note 0x4c470243 = 1) and keeps its boot memory clock.
// ---------------------------------------------------------------------------------------------

pub const PCI_ID_QUADRO_P5000: u32 = 0x1bb0_10de;
/// `mclk_khz(2, 0x00063a01, 0x0c3a1000, 0x00011101)`; stock nvidia-smi reports 4513 MHz.
pub const MCLK_P0_KHZ_QUADRO_P5000: u32 = 4_513_500;

/// P8 -> P0 on the Quadro P5000: P8 retrain, then one PLL step. P5000 trace, warm load, lines
/// 4070674-4078930 (same steps at 1862634-1870843, 2938576-2946820, 5042649-5050906 and
/// 6119559-6127820).
pub const UP_P8_TO_P0_QUADRO_P5000: [Step; 17] = [
    Step::Fbpa050(false),
    Step::Write(0x0013_7270, 0x8710_0006),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    W137300,
    Step::SeqPad(&SEQ_P5000_P8_RETRAIN, 0x61),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    Step::Fbpa050(false),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    Step::Write(0x0013_2000, 0x9801_0000),
    W137300,
    Step::SeqPad(&SEQ_P5000_P8_TO_P0, 0x62),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_P0_GTX_1080),
    Step::Write(0x0013_7270, 0x8710_0003),
    Step::Fbpa050(true),
];

/// P0 -> P5 -> P8 on the Quadro P5000. P5000 trace, warm idle: `0x137270` at line 6288411,
/// P0 -> P5 6293633-6295156, P5 -> P8 6299990-6301956, `0x137270` at unload 6340466 (cold idle:
/// 3107478, 3112728-3121181, 3159871). The stock driver reads the training status after the
/// SAFE write that follows each down script, and the steps keep that order.
pub const DOWN_P0_TO_P8_QUADRO_P5000: [Step; 18] = [
    Step::Write(0x0013_7270, 0x8710_0006),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    W137300,
    Step::SeqPad(&SEQ_P5000_P0_TO_P5, 0x63),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_P5_GTX_1080),
    Step::Fbpa050(true),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    W137300,
    Step::SeqPad(&SEQ_P5000_P5_TO_P8, 0x64),
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE_GTX_1080),
    Step::Fbpa050(false),
    Step::Write(0x0013_7270, 0x8710_0003),
];

// ---------------------------------------------------------------------------------------------
// Quadro P5000 opt-in P0 memory clock (`gp104_mclk_p0_mhz`).
//
// Clock encoding (formula as decoded by `gp10x_mclk_p0::mclk_khz`, nvgpu gp106 `clk_gp106.c`):
// - REFMPLL `0x132024`: M = bits 7:0, N = bits 15:8, PL = bits 21:16; `0x132034` bits 15:0 are
//   a signed fraction of N in 1/4096 (every traced P8/P5/P0 word holds 0x1000 = +1.0).
//   f_ref = 27 MHz * (N + frac / 4096) / (M * PL).
// - DRAMPLL `0x132004`: same M / N / PL fields, f = f_ref * N / (M * PL); the DRAM runs from it
//   when `0x1373f0 & 3 == 2` (P0), from REFMPLL when it is 1 (P8, P5).
// - Checked against every traced table: P8 0x43b01 = 405.0, P5 0x23b01 = 810.0, P5000 P0
//   0x63a01 x 0x11101 = 265.5 * 17 = 4513.5 (stock nvidia-smi 4513), GP102 0x53201 x 0x11401 =
//   275.4 * 20 = 5508 (`gp10x_mclk_p0` tests), GTX 1070 Ti 0x53401 x 0x10e01 = 286.2 * 14 =
//   4006.8 (table: 4006). Not explained: the GTX 1080's final step uses the same 0x63a01 /
//   0x11101 words as the P5000 with `0x132000` bit 17 set (0x98030001), which this formula
//   decodes to 4513.5, not the 5005 MHz its table states; that path is not traced here and is
//   not used.
//
// What changes: the DRAMPLL N, and above 4513 MHz optionally the REFMPLL operating point.
// - DRAMPLL: written into the P8 -> P0 script at the place where the P5000's own cold-load
//   P8 -> P0 script writes it (`0x132000 = 0x98010000`, `0x132004`, `0x132000 = 0x98010001`;
//   P5000 trace line 897863, script at 898145).
// - REFMPLL: `0x132030` bits 15:0 and `0x132034` bits 31:16 follow no formula that fits every
//   traced point: N=50 -> 0001/0e5f (GP102 P0), N=51 -> 0002/fcb5 (GTX 1080 step A, frac 0),
//   N=52 -> 0004/0938 (1070 Ti P0), N=53 -> 1009/0e67 (1070 Ti P2, frac 0x1555), N=58 ->
//   1005/0c3a (P5000 and GTX 1080 P0), N=59 -> 0006/0667 (P8 and P5 on all four boards). They
//   are the same on every board for the same N, so only whole traced word triples from GP104
//   boards are used, never computed ones: 265.5 (P5000), 275.4 (GTX 1080 step A) and 286.2 MHz
//   (GTX 1070 Ti P0). The 1070 Ti P2 point is left out (its decode, 3814, misses its 3802).
// - The memory clock counter measured 4509 / 4774 / 5039 / 5305 MHz for 265.5 x 17..20 on this
//   card, which confirms the formula.
//
// Declared limits (this board's VBIOS, BIT 'C' PLL table, read by the stock driver through PROM
// in our trace): REFMPLL `0x132020` input 12-38, VCO 800-1620 MHz (every point used is inside);
// DRAMPLL `0x132000` input 250-300 MHz (every point used is inside), output 2500-5000 MHz.
// Everything above 5000 MHz is therefore outside the board's declared DRAMPLL range. It is not
// a hard stop (5310 MHz locked, trained and passed long memory tests on this card, and the GTX
// 1080 Ti runs the same PLL at 5508), but it is the reason every step above is opt-in.
// The script's PLL lock polls (0x137390, timeout 0xfa00) are the same in every traced script.
//
// Left as traced (cycle counts recorded for 4513.5 MHz): the FBPA timing words 0x9a0248 /
// 0x24c / 0x290..0x2a8 / 0x300 / 0x330..0x354 / 0x1f30, the FBIO P0 bank, `0x900050 = 0x50`.
// The P5000 and GTX 1080 P0 words differ in 0x9a0290 (0x123a7f2f vs 0x13408a33) and 0x9a0340
// (0x740 vs 0x800) by close to the clock ratio, so those fields are clock cycles: at a higher
// clock the same counts are proportionally shorter in time. That is what a memory overclock
// without a timing change does; it is the reason for the memory test at every step. Training
// (part of the script) re-runs at the new clock and is checked after the script.
// ---------------------------------------------------------------------------------------------

/// Traced P5000 P0 DRAMPLL coefficient (`0x132004`, read before every traced P8 -> P0).
pub const P5000_DRAMPLL_P0: u32 = 0x0001_1101;
/// Traced P5000 P0 REFMPLL output (`0x132024 = 0x00063a01`, `0x132034 = 0x0c3a1000`).
pub const P5000_REFMPLL_P0_KHZ: u32 = 265_500;
/// Accepted `gp104_mclk_p0_mhz` range for the P5000 (0 = the traced clock): up to 265.5 x 23.
pub const P5000_MCLK_REQ_MIN_MHZ: u32 = 4_513;
pub const P5000_MCLK_REQ_MAX_MHZ: u32 = 6_106;
/// DRAMPLL N range used: 17 is the traced value.
pub const P5000_DRAMPLL_N_MIN: u32 = 17;
pub const P5000_DRAMPLL_N_MAX: u32 = 23;

/// One traced REFMPLL operating point: the three words as one unit, and its output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefMpll {
    pub ssd0_132030: u32,
    pub ssd1_132034: u32,
    pub coeff_132024: u32,
    pub khz: u32,
}

/// Traced GP104 REFMPLL points (P5000 P0, GTX 1080 step A, GTX 1070 Ti P0); see above.
pub const REFMPLL_POINTS: [RefMpll; 3] = [
    RefMpll {
        ssd0_132030: 0x1000_1005,
        ssd1_132034: 0x0c3a_1000,
        coeff_132024: 0x0006_3a01,
        khz: P5000_REFMPLL_P0_KHZ,
    },
    RefMpll {
        ssd0_132030: 0x0000_0002,
        ssd1_132034: 0xfcb5_0000,
        coeff_132024: 0x0005_3301,
        khz: 275_400,
    },
    RefMpll {
        ssd0_132030: 0x1000_0004,
        ssd1_132034: 0x0938_1000,
        coeff_132024: 0x0005_3401,
        khz: 286_200,
    },
];

/// PLL words of one P0 memory clock: a traced REFMPLL point and a DRAMPLL coefficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MclkPll {
    pub refmpll: RefMpll,
    pub drampll: u32,
}

impl MclkPll {
    pub fn is_above_traced(&self) -> bool {
        self.refmpll != REFMPLL_POINTS[0] || self.drampll != P5000_DRAMPLL_P0
    }
}

/// What a `gp104_mclk_p0_mhz` request means for the P5000.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MclkRequest {
    /// 0: the traced switch, unchanged.
    Traced,
    /// PLL words for the switch and the resulting memory clock in kHz.
    Stepped { pll: MclkPll, khz: u32 },
    /// Outside 4513..=6106 MHz: refuse the switch (memory stays at its boot clock).
    Refused,
}

/// The highest clock at or below the request over every `REFMPLL_POINTS` x N = 17..=23.
pub fn p5000_mclk_request(mhz: u32) -> MclkRequest {
    if mhz == 0 {
        return MclkRequest::Traced;
    }
    if !(P5000_MCLK_REQ_MIN_MHZ..=P5000_MCLK_REQ_MAX_MHZ).contains(&mhz) {
        return MclkRequest::Refused;
    }
    // +999 kHz so that a clock's whole-MHz figure (4513, 5044, 5437, ...) selects it.
    let limit = mhz * 1000 + 999;
    let mut best = MclkRequest::Refused;
    let mut best_khz = 0;
    for refmpll in REFMPLL_POINTS {
        for n in P5000_DRAMPLL_N_MIN..=P5000_DRAMPLL_N_MAX {
            let khz = refmpll.khz * n;
            if khz <= limit && khz > best_khz {
                best_khz = khz;
                best = MclkRequest::Stepped {
                    pll: MclkPll {
                        refmpll,
                        drampll: 0x0001_0001 | (n << 8),
                    },
                    khz,
                };
            }
        }
    }
    best
}

/// A DRAMPLL coefficient this module may write: M = 1, PL = 1, N in the P5000 range.
pub const fn p5000_drampll_ok(coeff: u32) -> bool {
    let n = (coeff >> 8) & 0xff;
    coeff & 0xffc0_00ff == 0x0000_0001
        && (coeff >> 16) & 0x3f == 1
        && n >= P5000_DRAMPLL_N_MIN
        && n <= P5000_DRAMPLL_N_MAX
}

/// Sets the values of the script's only writes of `0x132030`, `0x132034`, `0x132024` and
/// `0x132004`. `None`, with the script unchanged, if it is malformed, any of the four is
/// missing or repeated, the REFMPLL point is not a traced one or the DRAMPLL coefficient is not
/// a P5000 one.
pub fn patch_mclk_pll(words: &mut [u32], pll: &MclkPll) -> Option<()> {
    if !p5000_drampll_ok(pll.drampll) || !REFMPLL_POINTS.contains(&pll.refmpll) {
        return None;
    }
    let targets = [
        (0x0013_2030, pll.refmpll.ssd0_132030),
        (0x0013_2034, pll.refmpll.ssd1_132034),
        (0x0013_2024, pll.refmpll.coeff_132024),
        (0x0013_2004, pll.drampll),
    ];
    let mut at = [0usize; 4];
    let mut i = 0usize;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        if n == 0 || i + n > words.len() {
            return None;
        }
        if words[i] & 0xffff == 0x0021 {
            let mut k = i + 1;
            while k + 1 < i + n {
                if let Some(t) = targets.iter().position(|&(reg, _)| reg == words[k]) {
                    if at[t] != 0 {
                        return None;
                    }
                    at[t] = k + 1;
                }
                k += 2;
            }
        }
        i += n;
    }
    if at.contains(&0) {
        return None;
    }
    for (&slot, &(_, value)) in at.iter().zip(targets.iter()) {
        words[slot] = value;
    }
    Some(())
}

/// `SEQ_P5000_P8_TO_P0` with `0x132004 = P5000_DRAMPLL_P0` inserted between
/// `0x132000 = 0x98010000` and `0x132000 = 0x98010001`, where the P5000 cold-load script has it.
const fn insert_drampll_write(src: &[u32; 283]) -> [u32; 285] {
    let mut out = [0u32; 285];
    let mut i = 0usize;
    let mut o = 0usize;
    let mut done = false;
    while i < src.len() {
        let hdr = src[i];
        let n = (hdr >> 16) as usize;
        assert!(n != 0 && i + n <= src.len());
        let mut at = 0usize;
        if !done && hdr & 0xffff == 0x0021 {
            let mut k = i + 1;
            while k + 3 < i + n {
                if src[k] == 0x0013_2000
                    && src[k + 1] == 0x9801_0000
                    && src[k + 2] == 0x0013_2000
                    && src[k + 3] == 0x9801_0001
                {
                    at = k + 2;
                }
                k += 2;
            }
        }
        if at != 0 {
            out[o] = hdr + (2 << 16);
            o += 1;
            let mut k = i + 1;
            while k < i + n {
                if k == at {
                    out[o] = 0x0013_2004;
                    out[o + 1] = P5000_DRAMPLL_P0;
                    o += 2;
                }
                out[o] = src[k];
                o += 1;
                k += 1;
            }
            done = true;
        } else {
            let mut k = i;
            while k < i + n {
                out[o] = src[k];
                o += 1;
                k += 1;
            }
        }
        i += n;
    }
    assert!(done && o == 285);
    out
}

/// P8 -> P0 script carrying a DRAMPLL write (PLL words patched per switch by `patch_mclk_pll`).
pub const SEQ_P5000_P8_TO_P0_DRAMPLL: [u32; 285] = insert_drampll_write(&SEQ_P5000_P8_TO_P0);

/// `UP_P8_TO_P0_QUADRO_P5000` with the DRAMPLL-carrying P8 -> P0 script; every other step as
/// traced.
pub const UP_P8_TO_P0_QUADRO_P5000_DRAMPLL: [Step; 17] = {
    let mut steps = UP_P8_TO_P0_QUADRO_P5000;
    steps[12] = Step::SeqPadDram(&SEQ_P5000_P8_TO_P0_DRAMPLL, 0x65);
    steps
};

/// Headless Quadro P5000 `SEQ_P5000_P8_RETRAIN`: P8 (405 MHz) retrain ahead of the P8 -> P0 switch.
///
/// Evidence class: original-driver mmiotrace observation (P5000 stock 580.173.02
/// trace, warm_smi, 0x137300 at line 4071751, script uploaded at 4071955; identical outside the
/// live `PAD_CAL_REGS` lower halves in the other 4 upload(s) at 1863712, 2939654, 5043727, 6120637).
pub const SEQ_P5000_P8_RETRAIN: [u32; 148] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x02cf9002, 0x009a0910, 0x080c0000,
    0x009a0914, 0x080c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x82cf9002, 0x009a0314, 0x00000001,
    0x009a0200, 0x02cf9002, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8,
    0x00290021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0x00838fe7, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0x808b8fe7, 0x009a0824,
    0x00878fe7, 0x001373f4, 0x00011111, 0x001373f4, 0x00011110, 0x001373f4, 0x00011100, 0x001373f4,
    0x00011110, 0x001373ec, 0x00010000, 0x001373f4, 0x00011111, 0x001373f4, 0x00001111, 0x009a065c,
    0x00000000, 0x009a0698, 0x06060606, 0x009a069c, 0x06060606, 0x009a0694, 0x060c060c, 0x009a0824,
    0x00808fe7, 0x00020013, 0x0000012c, 0x00070021, 0x009a08e0, 0x00000000, 0x009a0b14, 0x5555213c,
    0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0, 0x00090021, 0x009a0314, 0x00000001, 0x009a0310,
    0x00000001, 0x009a0210, 0x80000000, 0x009a0300, 0x00000025, 0x0002002e, 0x000003e8, 0x00070021,
    0x009a0200, 0x82cf9002, 0x009a0318, 0x00000001, 0x009a0200, 0x02cf9002, 0x0002002e, 0x000003e8,
    0x00090021, 0x009a0978, 0x88fa3e0f, 0x009a0830, 0x00271091, 0x009a0910, 0x880a0000, 0x009a0914,
    0x880a0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x00050021,
    0x009a0830, 0x01271091, 0x009a0830, 0x00271091, 0x00030020, 0x00000000, 0x00000000, 0x00030021,
    0x009a0200, 0x02cf9802, 0x00020016, 0x00000000,
];

/// Headless Quadro P5000 `SEQ_P5000_P8_TO_P0`: P8 (405 MHz) -> P0 (4513 MHz), one PLL step.
///
/// Evidence class: original-driver mmiotrace observation (P5000 stock 580.173.02
/// trace, warm_smi, 0x137300 at line 4077908, script uploaded at 4078191; identical outside the
/// live `PAD_CAL_REGS` lower halves in the other 4 upload(s) at 1869821, 2945798, 5049888, 6126802).
pub const SEQ_P5000_P8_TO_P0: [u32; 283] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0330, 0x00100024, 0x0000d638, 0x00006000,
    0x0000d604, 0x00000001, 0x0002002e, 0x00004e20, 0x00090021, 0x009a0200, 0x02cf9002, 0x009a0910,
    0x080c0000, 0x009a0914, 0x080c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021,
    0x009a0310, 0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x82cf9002, 0x009a0314,
    0x00000001, 0x009a0200, 0x02cf9002, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e,
    0x000003e8, 0x00270021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf7888fe7,
    0x009a0d40, 0x0001e020, 0x009a0824, 0xf78c8fe7, 0x009a0800, 0x00000000, 0x001373f0, 0x00000003,
    0x009a0830, 0x00679090, 0x001373f4, 0x00011111, 0x001373f4, 0x00011110, 0x001373f4, 0x00011100,
    0x00132020, 0x20030000, 0x00137320, 0x00000000, 0x00132030, 0x10001005, 0x00132034, 0x0c3a1000,
    0x00132024, 0x00063a01, 0x0013202c, 0x00000100, 0x00132028, 0x10080010, 0x00132020, 0x20030001,
    0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015, 0x00020000, 0x0000fa00, 0x000b0021,
    0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4, 0x00001100, 0x00132000, 0x98010000,
    0x00132000, 0x98010001, 0x00020000, 0x00000002, 0x00020001, 0x00137390, 0x00030015, 0x00000002,
    0x0000fa00, 0x001b0021, 0x001373f4, 0x00001110, 0x001373ec, 0x00030000, 0x001373f0, 0x00000002,
    0x001373f4, 0x00001112, 0x001373f4, 0x00000012, 0x009a0808, 0x48080070, 0x009a0200, 0x02cf1002,
    0x009a0824, 0xf78c8fe5, 0x009a0808, 0x4aa80070, 0x009a0824, 0xf78c8f85, 0x009a1f38, 0x00010000,
    0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x00020013, 0x0000012c, 0x00050021, 0x009a065c,
    0x00000022, 0x009a0824, 0xf7888f85, 0x00020013, 0x0000012c, 0x003b0021, 0x009a082c, 0x00050000,
    0x009a0830, 0x0067a090, 0x009a0248, 0x17144444, 0x009a0290, 0x123a7f2f, 0x009a0294, 0x30e50290,
    0x009a0298, 0x55130700, 0x009a029c, 0x2200294a, 0x009a02a0, 0x6d830032, 0x009a02a4, 0x747270a2,
    0x009a02a8, 0x51000608, 0x009a02cc, 0x0a053400, 0x009a02e8, 0x00000007, 0x009a0200, 0x02c71003,
    0x009a0614, 0x60066e77, 0x009a0610, 0x60066e77, 0x00100778, 0x82000666, 0x009a024c, 0x170405ea,
    0x009a1f30, 0x002c1c03, 0x009a0590, 0x0b020f08, 0x009a08e0, 0x00000011, 0x009a0390, 0x2a80052a,
    0x009a0508, 0x80000001, 0x009a082c, 0x00058000, 0x009a0b04, 0x33332b4d, 0x009a0b14, 0x3333213c,
    0x009a0b08, 0x3333952a, 0x009a0b18, 0x33332944, 0x009a08d0, 0x000f000f, 0x009a0090, 0x4000007e,
    0x0002002e, 0x000007d0, 0x000f0021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001, 0x009a0210,
    0x80000000, 0x009a0390, 0x2a80052b, 0x009a0338, 0x00300103, 0x009a0300, 0x00000f5d, 0x009a0354,
    0x00800620, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0330, 0x001000a4, 0x00020013, 0x000007d0,
    0x000b0021, 0x009a0340, 0x00500740, 0x009a0348, 0x00700000, 0x009a0200, 0x82c71003, 0x009a0318,
    0x00000001, 0x009a0200, 0x02c71003, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0978, 0x88fe1e0f,
    0x009a0910, 0xa40e0000, 0x009a0914, 0xa40e0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015,
    0x0000000f, 0x0007a120, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0800, 0x00000004, 0x009a0910,
    0x250c0000, 0x009a0914, 0x250c0000, 0x00030020, 0x00000000, 0x00000000, 0x00030021, 0x0017e298,
    0x15511554, 0x00020016, 0x00000000,
];

/// Headless Quadro P5000 `SEQ_P5000_P0_TO_P5`: P0 (4513 MHz) -> P5 (810 MHz).
///
/// Evidence class: original-driver mmiotrace observation (P5000 stock 580.173.02
/// trace, warm_idle, 0x137300 at line 6293731, script uploaded at 6294011; identical outside the
/// live `PAD_CAL_REGS` lower halves in the other 1 upload(s) at 3112826).
pub const SEQ_P5000_P0_TO_P5: [u32; 279] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0910, 0x240c0000, 0x009a0914, 0x240c0000,
    0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310, 0x00000001, 0x0002002e,
    0x000003e8, 0x000b0021, 0x009a0200, 0x82c71003, 0x009a0314, 0x00000001, 0x009a0200, 0x02c71003,
    0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8, 0x00350021, 0x009a0698,
    0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78b8f85, 0x009a1f38, 0x00010000, 0x009a1f34,
    0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xf78b8fe7, 0x009a0d40, 0x0001e000, 0x009a0824,
    0x00878fe7, 0x009a0808, 0x4aa00070, 0x009a0200, 0x02c79003, 0x009a0830, 0x01672090, 0x009a0830,
    0x00672090, 0x001373f4, 0x00001112, 0x001373f4, 0x00001110, 0x001373f4, 0x00001100, 0x00132000,
    0x98030000, 0x00132000, 0x98030002, 0x00132020, 0x20030000, 0x00137320, 0x00000000, 0x00132030,
    0x10000006, 0x00132034, 0x06671000, 0x00132024, 0x00023b01, 0x0013202c, 0x00000100, 0x00132028,
    0x10080010, 0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015,
    0x00020000, 0x0000fa00, 0x001f0021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4,
    0x00011100, 0x001373f4, 0x00011110, 0x001373f0, 0x00000001, 0x001373ec, 0x00010000, 0x001373f4,
    0x00011111, 0x001373f4, 0x00001111, 0x009a0830, 0x00272091, 0x009a065c, 0x00000011, 0x009a0670,
    0xb4081306, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0694, 0x060c060c, 0x009a0824,
    0x00808fe7, 0x00020013, 0x0000012c, 0x0002002e, 0x00002710, 0x003f0021, 0x009a0670, 0x34081306,
    0x009a0590, 0x0b000f08, 0x009a082c, 0x00158000, 0x009a0830, 0x00271091, 0x009a0248, 0x09144444,
    0x009a0290, 0x07162d12, 0x009a0294, 0x2411c289, 0x009a0298, 0xaa070411, 0x009a029c, 0x2200194a,
    0x009a02a0, 0xd3618032, 0x009a02a4, 0xa6b270a2, 0x009a02a8, 0x0100860b, 0x009a02cc, 0x0a023900,
    0x009a02e8, 0x00000006, 0x009a0200, 0x02cf9002, 0x009a0614, 0x40044e77, 0x009a0610, 0x40044e77,
    0x009a0808, 0x4aa00050, 0x00100778, 0x82000444, 0x009a024c, 0x090405ea, 0x009a1f30, 0x002c1803,
    0x009a08e0, 0x00000000, 0x009a0390, 0x0000092a, 0x009a0508, 0x8000000a, 0x009a082c, 0x00150000,
    0x009a0b04, 0x5555ab4d, 0x009a0b14, 0x555520bc, 0x009a0b08, 0x5555152b, 0x009a0b18, 0x555529c4,
    0x009a08d0, 0x00330033, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0, 0x000f0021, 0x009a0314,
    0x00000001, 0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0390, 0x0000092a, 0x009a0338,
    0x00300123, 0x009a0300, 0x00000325, 0x009a0354, 0x00800400, 0x0002002e, 0x000003e8, 0x000b0021,
    0x009a0330, 0x00100030, 0x009a0340, 0x005002c0, 0x009a0348, 0x00700088, 0x0000d638, 0x00003000,
    0x0000d604, 0x00000001, 0x0002002e, 0x00004e20, 0x00070021, 0x009a0200, 0x82cf9002, 0x009a0318,
    0x00000001, 0x009a0200, 0x02cf9002, 0x0002002e, 0x000003e8, 0x00090021, 0x009a0978, 0x88fa1e0b,
    0x009a0830, 0x00271091, 0x009a0910, 0x980a0000, 0x009a0914, 0x980a0000, 0x00020000, 0x00000000,
    0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x00090021, 0x009a0830, 0x01271091, 0x009a0830,
    0x00271091, 0x009a0910, 0x19080000, 0x009a0914, 0x19080000, 0x00030020, 0x00000000, 0x00000000,
    0x00050021, 0x009a0200, 0x02cf9802, 0x0017e298, 0x00000000, 0x00020016, 0x00000000,
];

/// Headless Quadro P5000 `SEQ_P5000_P5_TO_P8`: P5 (810 MHz) -> P8 (405 MHz).
///
/// Evidence class: original-driver mmiotrace observation (P5000 stock 580.173.02
/// trace, warm_idle, 0x137300 at line 6300911, script uploaded at 6301143; identical outside the
/// live `PAD_CAL_REGS` lower halves in the other 1 upload(s) at 3120130).
pub const SEQ_P5000_P5_TO_P8: [u32; 190] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x02cf9002, 0x009a0910, 0x100c0000,
    0x009a0914, 0x100c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x82cf9002, 0x009a0314, 0x00000001,
    0x009a0200, 0x02cf9002, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8,
    0x00230021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0x00838fe7, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0x808b8fe7, 0x009a0824,
    0x00878fe7, 0x001373f4, 0x00011111, 0x001373f4, 0x00011110, 0x001373f4, 0x00011100, 0x00132020,
    0x20030000, 0x00137320, 0x00000000, 0x00132024, 0x00043b01, 0x0013202c, 0x00000100, 0x00132028,
    0x10080010, 0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015,
    0x00020000, 0x0000fa00, 0x00170021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4,
    0x00011110, 0x001373ec, 0x00010000, 0x001373f4, 0x00011111, 0x001373f4, 0x00001111, 0x009a065c,
    0x00000000, 0x009a0698, 0x06060606, 0x009a069c, 0x06060606, 0x009a0694, 0x060c060c, 0x009a0824,
    0x00808fe7, 0x00020013, 0x0000012c, 0x00150021, 0x009a0248, 0x05144444, 0x009a0290, 0x040c170a,
    0x009a0294, 0x24110289, 0x009a0298, 0xaa040311, 0x009a02cc, 0x0a013900, 0x009a0808, 0x48000070,
    0x009a024c, 0x050405ea, 0x009a08e0, 0x00000000, 0x009a0b14, 0x555520bc, 0x009a0090, 0x4000007e,
    0x0002002e, 0x000007d0, 0x000b0021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001, 0x009a0210,
    0x80000000, 0x009a0338, 0x00300023, 0x009a0300, 0x00000025, 0x0002002e, 0x000003e8, 0x00090021,
    0x009a0340, 0x00500180, 0x009a0200, 0x82cf9002, 0x009a0318, 0x00000001, 0x009a0200, 0x02cf9002,
    0x0002002e, 0x000003e8, 0x00090021, 0x009a0978, 0x88fa3e0f, 0x009a0830, 0x00271091, 0x009a0910,
    0x880a0000, 0x009a0914, 0x880a0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015, 0x0000000f,
    0x0007a120, 0x00050021, 0x009a0830, 0x01271091, 0x009a0830, 0x00271091, 0x00030020, 0x00000000,
    0x00000000, 0x00030021, 0x009a0200, 0x02cf9802, 0x00020016, 0x00000000,
];

#[cfg(test)]
mod gtx1080_tests {
    use super::*;

    fn well_formed(words: &[u32]) -> bool {
        let mut i = 0usize;
        let mut last = 0u32;
        while i < words.len() {
            let n = (words[i] >> 16) as usize;
            if n == 0 || i + n > words.len() {
                return false;
            }
            last = words[i] & 0xffff;
            i += n;
        }
        i == words.len() && last == 0x0016
    }

    #[test]
    fn gtx_1080_scripts_are_headless_and_fit_the_seq_surface() {
        for script in [
            &SEQ_1080_P8_TO_P0_A[..],
            &SEQ_1080_P8_TO_P0_B[..],
            &SEQ_1080_P0_TO_P5[..],
            &SEQ_1080_P5_TO_P8[..],
            &SEQ_1080_COLD_INIT[..],
            &SEQ_1080_COLD_P8_TO_P0[..],
        ] {
            assert!(well_formed(script));
            assert_eq!(&script[..3], &[0x0003_0020, 1, 0]);
            assert!(script.len() <= super::super::gp10x_mclk_p0::SEQ_MAX_WORDS);
            assert!(!script.iter().any(|&w| w & 0xffff == 0x0034 && w >> 16 == 2));
        }
    }

    #[test]
    fn board_table_selects_per_pci_id() {
        assert_eq!(board_for(PCI_ID_GTX_1070_TI).map(|b| b.gddr5x), Some(false));
        assert_eq!(board_for(PCI_ID_GTX_1080).map(|b| b.gddr5x), Some(true));
        assert!(board_for(0x1b81_10de).is_none());
        let b = board_for(PCI_ID_GTX_1080).unwrap();
        assert_eq!(b.fbpa_050_rmw(0xff10_50fd, false), 0xff10_44fd);
        assert_eq!(b.fbpa_050_rmw(0xff10_44fd, true), 0xff10_50fd);
        let t = board_for(PCI_ID_GTX_1070_TI).unwrap();
        assert_eq!(t.fbpa_050_rmw(0xff10_10fd, false), 0xff10_04fd);
    }

    #[test]
    fn gtx_1080_scope_matches_the_traced_board() {
        let probe = ScopeProbe {
            boot0: 0x1340_00a1,
            pci_id: PCI_ID_GTX_1080,
            strap: 0x0040_0080,
            fbp_count: 4,
            fuse_subp0: 0,
        };
        assert!(gp104_gddr5_scope(&probe));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            fbp_count: 3,
            ..probe
        }));
    }

    #[test]
    fn pad_cal_keeps_the_live_lower_half() {
        // Traced: read 0x55552ac6 / 0x55559db4 / 0x5555fefe x2, script wrote 0x3333 + the same lows.
        let mut s = SEQ_1080_P8_TO_P0_A;
        let live = [0x5555_2ac6u32, 0x5555_9db4, 0x5555_fefe, 0x5555_fefe];
        patch_pad_cal(&mut s, |reg| {
            PAD_CAL_REGS.iter().position(|&r| r == reg).map(|i| live[i])
        })
        .unwrap();
        let find = |reg: u32| s.windows(2).find(|w| w[0] == reg).map(|w| w[1]);
        assert_eq!(find(0x009a_0b04), Some(0x3333_2ac6));
        assert_eq!(find(0x009a_0b08), Some(0x3333_9db4));
        assert_eq!(find(0x009a_0b14), Some(0x3333_fefe));
        assert_eq!(find(0x009a_0b18), Some(0x3333_fefe));
        assert!(patch_pad_cal(&mut s, |_| Some(0xbadf_1100)).is_none());
    }

    #[test]
    fn gtx_1080_cold_prewrites_accept_power_on_values() {
        let power_on = |reg: u32| match reg {
            0x0013_71c8 => Some(2),
            0x0013_7c00 => Some(0x104),
            0x0013_7450 => Some(0x8000_032a),
            0x0013_7434 => Some(0),
            _ => None,
        };
        assert!(cold_prewrite_state_ok_for(
            &UP_COLD_P8_TO_P0_GTX_1080,
            power_on
        ));
        assert!(!cold_prewrite_state_ok_for(
            &UP_COLD_P8_TO_P0_GTX_1080,
            |r| if r == 0x0013_7434 {
                Some(7)
            } else {
                power_on(r)
            }
        ));
    }
}

#[cfg(test)]
mod p5000_tests {
    use super::super::gp10x_mclk_p0::{mclk_khz, SEQ_MAX_WORDS};
    use super::*;

    const P5000_SCRIPTS: [&[u32]; 4] = [
        &SEQ_P5000_P8_RETRAIN,
        &SEQ_P5000_P8_TO_P0,
        &SEQ_P5000_P0_TO_P5,
        &SEQ_P5000_P5_TO_P8,
    ];

    fn writes(words: &[u32]) -> impl Iterator<Item = (u32, u32)> + '_ {
        let mut out = [(0u32, 0u32); 256];
        let mut len = 0;
        let mut i = 0;
        while i < words.len() {
            let n = (words[i] >> 16) as usize;
            if words[i] & 0xffff == 0x21 {
                let mut k = i + 1;
                while k + 1 < i + n {
                    out[len] = (words[k], words[k + 1]);
                    len += 1;
                    k += 2;
                }
            }
            i += n;
        }
        (0..len).map(move |j| out[j])
    }

    fn last_write(words: &[u32], reg: u32) -> Option<u32> {
        writes(words)
            .filter(|&(r, _)| r == reg)
            .map(|(_, v)| v)
            .last()
    }

    #[test]
    fn p5000_board_entry_is_gddr5x_with_its_own_steps() {
        let b = board_for(PCI_ID_QUADRO_P5000).expect("P5000 board entry");
        assert!(b.gddr5x);
        assert_eq!(b.mclk_p0_khz, MCLK_P0_KHZ_QUADRO_P5000);
        assert!(b.cold_up.is_none());
        assert_eq!(b.up.len(), UP_P8_TO_P0_QUADRO_P5000.len());
        assert_eq!(b.down.len(), DOWN_P0_TO_P8_QUADRO_P5000.len());
        // Traced 0x900050: 0xff1044fd at P8/safe, 0xff1050fd at P0/P5.
        assert_eq!(b.fbpa_050_rmw(0xff10_50fd, false), 0xff10_44fd);
        assert_eq!(b.fbpa_050_rmw(0xff10_44ed, true), 0xff10_50ed);
        // The other GP104 boards keep their own tables.
        assert_eq!(
            board_for(PCI_ID_GTX_1080).unwrap().up,
            &UP_P8_TO_P0_GTX_1080[..]
        );
        assert_ne!(b.up, board_for(PCI_ID_GTX_1080).unwrap().up);
        assert_ne!(b.down, board_for(PCI_ID_GTX_1080).unwrap().down);
        assert!(board_for(0x1bb1_10de).is_none());
    }

    #[test]
    fn p5000_scope_matches_the_traced_board() {
        // P5000 trace: BOOT0 0x134000a1, strap 0x00400080, 0x22438 = 4, 0x21c00 = 0.
        let probe = ScopeProbe {
            boot0: 0x1340_00a1,
            pci_id: PCI_ID_QUADRO_P5000,
            strap: 0x0040_0080,
            fbp_count: 4,
            fuse_subp0: 0,
        };
        assert!(gp104_gddr5_scope(&probe));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            fbp_count: 3,
            ..probe
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            fuse_subp0: 2,
            ..probe
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            strap: 0xbadf_1100,
            ..probe
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            boot0: 0x1320_00a1,
            ..probe
        }));
    }

    #[test]
    fn p5000_scripts_are_headless_and_fit_the_seq_surface() {
        for script in P5000_SCRIPTS {
            let mut i = 0usize;
            let mut last = 0;
            while i < script.len() {
                let n = (script[i] >> 16) as usize;
                assert!(n != 0 && i + n <= script.len());
                assert_ne!(script[i] & 0xffff, 0x0034);
                last = script[i] & 0xffff;
                i += n;
            }
            assert_eq!(last, 0x0016);
            assert_eq!(&script[..3], &[0x0003_0020, 1, 0]);
            assert!(script.len() <= SEQ_MAX_WORDS);
            assert!(writes(script).all(|(r, _)| !(0x0061_0000..0x0064_0000).contains(&r)));
        }
    }

    #[test]
    fn p5000_scripts_program_the_traced_clocks() {
        // P8 -> P0 in one step: REFMPLL 265.5 MHz, mux to DRAMPLL (x17, kept from the stock load).
        let up = &SEQ_P5000_P8_TO_P0[..];
        assert_eq!(last_write(up, 0x0013_2024), Some(0x0006_3a01));
        assert_eq!(last_write(up, 0x0013_2034), Some(0x0c3a_1000));
        assert_eq!(last_write(up, 0x0013_73f0), Some(2));
        assert_eq!(last_write(up, 0x0013_2004), None);
        assert_eq!(last_write(up, 0x009a_0590), Some(0x0b02_0f08));
        assert_eq!(
            mclk_khz(2, 0x0006_3a01, 0x0c3a_1000, 0x0001_1101),
            Some(MCLK_P0_KHZ_QUADRO_P5000)
        );
        // Down: P5 on REFMPLL 810 MHz, then P8 on REFMPLL 405 MHz (the P8 entry value).
        let p5 = last_write(&SEQ_P5000_P0_TO_P5, 0x0013_2024).unwrap();
        let p5_sdm = last_write(&SEQ_P5000_P0_TO_P5, 0x0013_2034).unwrap();
        assert_eq!(mclk_khz(1, p5, p5_sdm, 0), Some(810_000));
        assert_eq!(
            last_write(&SEQ_P5000_P5_TO_P8, 0x0013_2024),
            Some(P8_ENTRY_REFMPLL)
        );
        // SDM read by the stock driver before its P8 -> P0 (line 4077975).
        assert_eq!(mclk_khz(1, P8_ENTRY_REFMPLL, 0x0667_1000, 0), Some(405_000));
        // The retrain changes no PLL.
        assert!(
            writes(&SEQ_P5000_P8_RETRAIN).all(|(r, _)| !(0x0013_2000..0x0013_3000).contains(&r))
        );
    }

    #[test]
    fn p5000_pad_cal_keeps_the_live_lower_half() {
        // Traced warm_smi: read 0x55552b4d / 0x5555952a / 0x5555213c / 0x55552944 before the
        // P8 -> P0 upload, which wrote 0x3333 + the same lower halves.
        let mut s = SEQ_P5000_P8_TO_P0;
        let live = [0x5555_1234u32, 0x5555_5678, 0x5555_9abc, 0x5555_def0];
        patch_pad_cal(&mut s, |reg| {
            PAD_CAL_REGS.iter().position(|&r| r == reg).map(|i| live[i])
        })
        .unwrap();
        assert_eq!(last_write(&s, 0x009a_0b04), Some(0x3333_1234));
        assert_eq!(last_write(&s, 0x009a_0b08), Some(0x3333_5678));
        assert_eq!(last_write(&s, 0x009a_0b14), Some(0x3333_9abc));
        assert_eq!(last_write(&s, 0x009a_0b18), Some(0x3333_def0));
        // Only the pad-cal words changed.
        let changed = s
            .iter()
            .zip(SEQ_P5000_P8_TO_P0.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(changed <= 4);
        // Every P5000 script goes through the live patch (no plain `Seq`).
        for steps in [
            &UP_P8_TO_P0_QUADRO_P5000[..],
            &DOWN_P0_TO_P8_QUADRO_P5000[..],
        ] {
            assert!(!steps.iter().any(|s| matches!(s, Step::Seq(..))));
            assert_eq!(
                steps
                    .iter()
                    .filter(|s| matches!(s, Step::SeqPad(..)))
                    .count(),
                2
            );
            assert_eq!(
                steps
                    .iter()
                    .filter(|s| matches!(s, Step::CheckTraining))
                    .count(),
                2
            );
        }
    }

    #[test]
    fn p5000_steps_start_and_end_in_the_traced_states() {
        // Up ends at P0 (P0 0x9a04xx set, high-speed 0x900050); down ends at P8 safe/low speed.
        assert_eq!(
            UP_P8_TO_P0_QUADRO_P5000[14],
            Step::Pairs(&FBPA_04XX_P0_GTX_1080)
        );
        assert_eq!(UP_P8_TO_P0_QUADRO_P5000[16], Step::Fbpa050(true));
        assert_eq!(
            DOWN_P0_TO_P8_QUADRO_P5000[15],
            Step::Pairs(&FBPA_04XX_SAFE_GTX_1080)
        );
        assert_eq!(DOWN_P0_TO_P8_QUADRO_P5000[16], Step::Fbpa050(false));
        // The P8 entry guard is the one the stock driver read before every P5000 P8 -> P0.
        assert!(p8_entry_state_ok(0x9801_0002, 0x0004_3b01, 405_000));
        assert!(!cold_entry_state_ok(0x9801_0002, 0x0004_3b01, 405_000));
    }

    #[test]
    fn clock_formula_reproduces_every_traced_table() {
        // REFMPLL from the scripts in this file, DRAMPLL as the stock driver read or wrote it.
        let refm = |s: &[u32]| {
            (
                last_write(s, 0x0013_2024).unwrap(),
                last_write(s, 0x0013_2034).unwrap(),
            )
        };
        let (r, sdm) = refm(&SEQ_P5000_P8_TO_P0);
        assert_eq!(mclk_khz(2, r, sdm, P5000_DRAMPLL_P0), Some(4_513_500));
        let (r, sdm) = refm(&SEQ_P5000_P0_TO_P5);
        assert_eq!(mclk_khz(1, r, sdm, 0), Some(810_000));
        // GTX 1070 Ti P0: 286.2 MHz * 14 (table: 4006 MHz).
        let (r, sdm) = refm(&SEQ_P8_TO_P0);
        assert_eq!(
            mclk_khz(2, r, sdm, last_write(&SEQ_P8_TO_P0, 0x0013_2004).unwrap()),
            Some(4_006_800)
        );
        // GTX 1080 step A: 275.4 MHz * 18. Step B: same words as the P5000 (bit 17 of
        // 0x132000 set), which this formula does not turn into the table's 5005 MHz.
        let (r, sdm) = refm(&SEQ_1080_P8_TO_P0_A);
        assert_eq!(
            mclk_khz(
                2,
                r,
                sdm,
                last_write(&SEQ_1080_P8_TO_P0_A, 0x0013_2004).unwrap()
            ),
            Some(4_957_200)
        );
        let (r, sdm) = refm(&SEQ_1080_P8_TO_P0_B);
        assert_eq!(
            mclk_khz(
                2,
                r,
                sdm,
                last_write(&SEQ_1080_P8_TO_P0_B, 0x0013_2004).unwrap()
            ),
            Some(4_513_500)
        );
        // P8 entry (REFMPLL 405 MHz with the SDM word the stock driver read).
        assert_eq!(mclk_khz(1, P8_ENTRY_REFMPLL, 0x0667_1000, 0), Some(405_000));
    }

    fn stepped(mhz: u32) -> (MclkPll, u32) {
        match p5000_mclk_request(mhz) {
            MclkRequest::Stepped { pll, khz } => (pll, khz),
            other => panic!("{mhz}: {other:?}"),
        }
    }

    #[test]
    fn refmpll_points_are_whole_traced_triples() {
        for (point, script) in REFMPLL_POINTS.iter().zip([
            &SEQ_P5000_P8_TO_P0[..],
            &SEQ_1080_P8_TO_P0_A[..],
            &SEQ_P8_TO_P0[..],
        ]) {
            assert_eq!(last_write(script, 0x0013_2030), Some(point.ssd0_132030));
            assert_eq!(last_write(script, 0x0013_2034), Some(point.ssd1_132034));
            assert_eq!(last_write(script, 0x0013_2024), Some(point.coeff_132024));
            assert_eq!(
                mclk_khz(1, point.coeff_132024, point.ssd1_132034, 0),
                Some(point.khz)
            );
            // VBIOS PLL table: DRAMPLL input 250..=300 MHz.
            assert!((250_000..=300_000).contains(&point.khz));
        }
    }

    #[test]
    fn mclk_request_picks_the_highest_traced_step_at_or_below() {
        assert_eq!(p5000_mclk_request(0), MclkRequest::Traced);
        for bad in [1, 4_000, 4_512, 6_107, 9_999, u32::MAX] {
            assert_eq!(p5000_mclk_request(bad), MclkRequest::Refused, "{bad}");
        }
        for (mhz, khz, refmpll, drampll) in [
            (4_513, 4_513_500, 0, 0x0001_1101),
            (4_779, 4_779_000, 0, 0x0001_1201),
            (5_044, 5_044_500, 0, 0x0001_1301),
            (5_310, 5_310_000, 0, 0x0001_1401),
            (5_436, 5_310_000, 0, 0x0001_1401),
            (5_437, 5_437_800, 2, 0x0001_1301),
            (5_508, 5_508_000, 1, 0x0001_1401),
            (5_575, 5_575_500, 0, 0x0001_1501),
            (5_724, 5_724_000, 2, 0x0001_1401),
            (5_783, 5_783_400, 1, 0x0001_1501),
            (5_841, 5_841_000, 0, 0x0001_1601),
            (6_010, 6_010_200, 2, 0x0001_1501),
            (6_058, 6_058_800, 1, 0x0001_1601),
            (6_106, 6_106_500, 0, 0x0001_1701),
        ] {
            let (pll, got) = stepped(mhz);
            assert_eq!(got, khz, "{mhz}");
            assert_eq!(pll.refmpll, REFMPLL_POINTS[refmpll], "{mhz}");
            assert_eq!(pll.drampll, drampll, "{mhz}");
        }
        for mhz in P5000_MCLK_REQ_MIN_MHZ..=P5000_MCLK_REQ_MAX_MHZ {
            let (pll, khz) = stepped(mhz);
            assert!(khz <= mhz * 1000 + 999 && khz >= 4_513_500);
            assert!(p5000_drampll_ok(pll.drampll));
            // What telemetry will decode from the programmed registers.
            assert_eq!(
                mclk_khz(
                    2,
                    pll.refmpll.coeff_132024,
                    pll.refmpll.ssd1_132034,
                    pll.drampll
                ),
                Some(khz)
            );
        }
    }

    #[test]
    fn drampll_script_differs_from_the_traced_one_by_the_cold_load_write_only() {
        let dram = &SEQ_P5000_P8_TO_P0_DRAMPLL[..];
        let pos = dram
            .windows(6)
            .position(|w| {
                w == [
                    0x0013_2000,
                    0x9801_0000,
                    0x0013_2004,
                    P5000_DRAMPLL_P0,
                    0x0013_2000,
                    0x9801_0001,
                ]
            })
            .expect("inserted where the cold-load script has it");
        // Removing the pair and restoring the list header gives back the traced script.
        let mut back = [0u32; 283];
        let mut o = 0;
        for (i, &w) in dram.iter().enumerate() {
            if i == pos + 2 || i == pos + 3 {
                continue;
            }
            back[o] = w;
            o += 1;
        }
        let hdr = (0..pos)
            .rev()
            .find(|&i| back[i] & 0xffff == 0x0021)
            .unwrap();
        back[hdr] -= 2 << 16;
        assert_eq!(back, SEQ_P5000_P8_TO_P0);
        assert_eq!(writes(dram).filter(|&(r, _)| r == 0x0013_2004).count(), 1);
    }

    #[test]
    fn patch_mclk_pll_writes_only_the_four_pll_words() {
        for mhz in [4_513, 5_310, 5_437, 5_508, 6_106] {
            let (pll, _) = stepped(mhz);
            let mut s = SEQ_P5000_P8_TO_P0_DRAMPLL;
            patch_mclk_pll(&mut s, &pll).unwrap();
            let mut a = writes(&s);
            let mut b = writes(&SEQ_P5000_P8_TO_P0_DRAMPLL);
            for _ in 0..writes(&s).count() {
                let ((ra, va), (rb, vb)) = (a.next().unwrap(), b.next().unwrap());
                assert_eq!(ra, rb);
                let want = match ra {
                    0x0013_2030 => pll.refmpll.ssd0_132030,
                    0x0013_2034 => pll.refmpll.ssd1_132034,
                    0x0013_2024 => pll.refmpll.coeff_132024,
                    0x0013_2004 => pll.drampll,
                    _ => vb,
                };
                assert_eq!(va, want, "{ra:#x}");
            }
        }
        // 4513 through the patch is the traced script plus the cold-load DRAMPLL write.
        let mut s = SEQ_P5000_P8_TO_P0_DRAMPLL;
        patch_mclk_pll(&mut s, &stepped(4_513).0).unwrap();
        assert_eq!(s, SEQ_P5000_P8_TO_P0_DRAMPLL);

        let good = stepped(5_310).0;
        let refused = |pll: MclkPll| {
            let mut t = SEQ_P5000_P8_TO_P0_DRAMPLL;
            assert!(patch_mclk_pll(&mut t, &pll).is_none(), "{pll:x?}");
            assert_eq!(t, SEQ_P5000_P8_TO_P0_DRAMPLL);
        };
        for drampll in [
            0x0001_1001,
            0x0001_1801,
            0x0002_1201,
            0x0001_1202,
            0x8001_1201,
            0,
        ] {
            refused(MclkPll { drampll, ..good });
        }
        // A REFMPLL point with one word from another point is not a traced triple.
        refused(MclkPll {
            refmpll: RefMpll {
                ssd0_132030: REFMPLL_POINTS[1].ssd0_132030,
                ..REFMPLL_POINTS[0]
            },
            ..good
        });
        // The traced warm script has no DRAMPLL write to patch.
        let mut w = SEQ_P5000_P8_TO_P0;
        assert!(patch_mclk_pll(&mut w, &good).is_none());
        assert_eq!(w, SEQ_P5000_P8_TO_P0);
    }

    #[test]
    fn drampll_up_list_differs_only_in_the_p8_to_p0_script() {
        let b = board_for(PCI_ID_QUADRO_P5000).unwrap();
        assert_eq!(b.p0_drampll, Some(P5000_DRAMPLL_P0));
        let up_dram = b.up_dram.unwrap();
        assert_eq!(up_dram.len(), b.up.len());
        for (i, (a, d)) in b.up.iter().zip(up_dram).enumerate() {
            if i == 12 {
                assert_eq!(*a, Step::SeqPad(&SEQ_P5000_P8_TO_P0, 0x62));
                assert_eq!(*d, Step::SeqPadDram(&SEQ_P5000_P8_TO_P0_DRAMPLL, 0x65));
            } else {
                assert_eq!(a, d, "step {i}");
            }
        }
        for other in [PCI_ID_GTX_1070_TI, PCI_ID_GTX_1080] {
            let o = board_for(other).unwrap();
            assert!(o.up_dram.is_none() && o.p0_drampll.is_none());
        }
    }
}
