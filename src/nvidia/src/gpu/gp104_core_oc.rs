//! Opt-in Quadro P5000 (`10de:1bb0`) core clock above 1733 MHz at the stock voltage, and the
//! board power cap that goes with it.
//!
//! Evidence (stock 580.173.02 mmiotrace of this card, `p5000-stock-cold-warm`, and the VBIOS the
//! stock driver read in it; clocks are GPC2CLK, twice the GPC clock):
//! - Read from VBIOS tables: the P0 entry caps GPC2CLK at 3467 MHz (XBAR2 3366, SYS2 3138) and
//!   the GPC domain's offset limits are 0 / 0, which is why NVML offers no offset range.
//! - The PMU-evaluated V/F curve the stock driver read back has 80 GPC points up to 3822 MHz at
//!   1.10 V; 3467 MHz is point 48 at 931.25 mV. Above it: 3493 at 943.75, 3518 at 950, 3594 at
//!   981.25, 3695 at 1025, 3796 MHz at 1081.25 mV. The reliability voltage it read is 1068.75 mV.
//! - The curve moves with temperature. The GPC equation (VFE equations 13..18 the stock driver
//!   uploads: chip-speed fuse, temperature, voltage) reproduces the 3467 MHz point of all eight
//!   curve snapshots in the trace (44-52 C) with one fitted fuse value. It puts 3467 MHz at
//!   931.25 mV up to about 52.7 C, 943.75 mV above that, 950 mV from 67.7 C and 962.5 mV from
//!   79.7 C. The stock driver re-reads the curve while running and reissues its request (trace
//!   lines 2112881 and 2113609). The trace ends below 52 C, so its 931.25 mV is the cool value.
//! - Stock requests 3467 MHz with XBAR2 3341 and SYS2 3113 MHz. It is stopped by the table's
//!   frequency cap, not by voltage or power (115 W under an FMA load).
//!
//! So the steps above 1733 MHz run at the voltage the live curve gives for 1733 MHz at that
//! moment, the one stock would use, and never more. They are outside the curve NVIDIA set for
//! the card: this module spends timing margin. XBAR and SYS keep their 1733 MHz values.

use super::{
    gp107_clock_fll::FllScale,
    gp107_clock_transition::{FllClocks, OperatingPoint},
};

/// Stock P0 maximum, GPC2CLK MHz.
pub const RATED_GPC2_MHZ: u32 = 3_467;
/// Where the live curve may put 3467 MHz between 20 and 89 C by the card's own equation. Outside
/// it the steps are withheld: lower would mean the curve moved with our offset, higher that the
/// card is hotter than it may run.
pub const RATED_UV_MIN: u32 = 912_500;
pub const RATED_UV_MAX: u32 = 962_500;
/// FLL coefficients (405 / 16 MHz of GPC2CLK each): 137 is 3467 MHz, 157 is 3974 MHz, the
/// highest GPC2CLK this driver ever requests (`MAX_BOOST3_GPC2_MHZ`).
pub const RATED_COEFFICIENT: u32 = 137;
pub const MAX_COEFFICIENT: u32 = 157;
/// Largest accepted `gp104_gpc_mhz`; 1988..=2000 round down to 1987.
pub const MAX_REQUEST_MHZ: u32 = 2_000;

/// VBIOS TOTAL_GPU policy of this board (BIT `P` +0x2c entry 2): 90 / 180 / 180 W.
pub const POWER_LIMIT_MW: u32 = 180_000;
/// Fixed current the stock power topology adds to the two board inputs (58 mA at 12.1 V).
pub const BOARD_POWER_OFFSET_MW: u32 = 702;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreRequest {
    /// 0: stock clock.
    Stock,
    Target {
        gpc2_mhz: u16,
    },
    /// Not a step above 1733 MHz or above 2000 MHz: stay at the stock clock.
    Refused,
}

const fn coefficient_mhz(coefficient: u32) -> u32 {
    coefficient * 405 / 16
}

/// Rounds a `gp104_gpc_mhz` request down to an FLL step (12.66 MHz of GPC clock).
pub const fn core_request(mhz: u32) -> CoreRequest {
    if mhz == 0 {
        return CoreRequest::Stock;
    }
    if mhz > MAX_REQUEST_MHZ {
        return CoreRequest::Refused;
    }
    let mut coefficient = MAX_COEFFICIENT;
    while coefficient > RATED_COEFFICIENT {
        let gpc2_mhz = coefficient_mhz(coefficient);
        if gpc2_mhz / 2 <= mhz {
            return CoreRequest::Target {
                gpc2_mhz: gpc2_mhz as u16,
            };
        }
        coefficient -= 1;
    }
    CoreRequest::Refused
}

/// GPC2CLK offset for the PMU clock-domain group, kHz.
pub const fn offset_khz(request: CoreRequest) -> i32 {
    match request {
        CoreRequest::Target { gpc2_mhz } => (gpc2_mhz as i32 - RATED_GPC2_MHZ as i32) * 1000,
        _ => 0,
    }
}

/// True when the live rated point is the stock one this module may step up from.
pub const fn rated_point_ok(rated: OperatingPoint) -> bool {
    rated.clocks.gpc_khz == RATED_GPC2_MHZ * 1000
        && rated.rail.target_uv >= RATED_UV_MIN
        && rated.rail.target_uv <= RATED_UV_MAX
}

/// The `step`-th operating point above the rated one (1-based), all at the live rated voltage
/// with the rated XBAR and SYS clocks; `None` past `target_gpc2_mhz`.
pub fn step_point(
    rated: OperatingPoint,
    scale: FllScale,
    step: usize,
    target_gpc2_mhz: u16,
) -> Option<OperatingPoint> {
    if !rated_point_ok(rated) || step == 0 {
        return None;
    }
    let coefficient = RATED_COEFFICIENT + u32::try_from(step).ok()?;
    if coefficient > MAX_COEFFICIENT {
        return None;
    }
    let gpc2_mhz = scale.coefficient_mhz(coefficient as u16);
    // The board's own FLL table must have the granularity the request was rounded with.
    if gpc2_mhz != coefficient_mhz(coefficient) || gpc2_mhz > u32::from(target_gpc2_mhz) {
        return None;
    }
    Some(OperatingPoint {
        clocks: FllClocks {
            gpc_khz: gpc2_mhz * 1000,
            ..rated.clocks
        },
        rail: rated.rail,
    })
}

/// Lowest FLL coefficient the power controller goes down to: 127 is 3214 MHz (1607 MHz), the
/// base clock the stock driver itself runs in P0. 136..=127 follow the live stock curve.
pub const FLOOR_COEFFICIENT: u32 = 127;
pub const STEPS_BELOW: usize = (RATED_COEFFICIENT - FLOOR_COEFFICIENT) as usize;

/// The controller goes up only with this much room below the limit: one step is about 4-5 W at
/// full load, so a step up cannot land above the limit and come straight back.
pub const UP_MARGIN_MW: u32 = 8_000;
/// Below this the next step up comes at every sample, otherwise after `UP_SAMPLES`.
pub const FAST_UP_MW: u32 = 150_000;
pub const UP_SAMPLES: u32 = 10;

/// Power and temperature controller over single 12.66 MHz steps. Position 0 is 1733 MHz,
/// positive positions are the fixed-voltage steps, negative ones the stock curve below it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepControl {
    position: i32,
    good: u32,
}

impl StepControl {
    pub const fn new() -> Self {
        Self {
            position: 0,
            good: 0,
        }
    }

    pub const fn position(&self) -> i32 {
        self.position
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Telemetry fault or thermal denial: give up any overclock, keep any step below 1733 MHz.
    pub fn fault(&mut self) {
        self.position = self.position.min(0);
        self.good = 0;
    }

    /// One 200 ms sample. `top` and `bottom` are the steps available right now.
    pub fn step(
        &mut self,
        power_mw: u32,
        temp_c: u32,
        temp_target_c: u32,
        top: i32,
        bottom: i32,
    ) -> i32 {
        let over = power_mw.saturating_sub(POWER_LIMIT_MW);
        if over > 0 || temp_c >= temp_target_c {
            self.good = 0;
            self.position = if over > 25_000 {
                // Far over: leave the overclock at once.
                self.position.min(0) - 2
            } else if over > 10_000 {
                self.position - 2
            } else {
                self.position - 1
            };
        } else if power_mw <= POWER_LIMIT_MW - UP_MARGIN_MW && temp_c + 2 <= temp_target_c {
            self.good += 1;
            if power_mw <= FAST_UP_MW || self.good >= UP_SAMPLES {
                self.good = 0;
                self.position += 1;
            }
        } else {
            self.good = 0;
        }
        self.position = self.position.min(top).max(bottom);
        self.position
    }
}

#[cfg(test)]
mod tests {
    use super::super::gp107_clock_transition::LogicRail;
    use super::*;

    fn rated(uv: u32) -> OperatingPoint {
        OperatingPoint {
            clocks: FllClocks {
                gpc_khz: 3_467_000,
                xbar_khz: 3_341_000,
                sys_khz: 3_113_000,
            },
            rail: LogicRail {
                target_uv: uv,
                minimum_uv: 768_750,
            },
        }
    }

    #[test]
    fn requests_round_down_to_fll_steps_and_fail_closed() {
        assert_eq!(coefficient_mhz(RATED_COEFFICIENT), RATED_GPC2_MHZ);
        assert_eq!(coefficient_mhz(MAX_COEFFICIENT), 3_974);
        assert_eq!(core_request(0), CoreRequest::Stock);
        for bad in [1, 1_000, 1_733, 1_745, 2_001, 3_500, u32::MAX] {
            assert_eq!(core_request(bad), CoreRequest::Refused, "{bad}");
        }
        for (mhz, gpc2) in [
            (1_746, 3_493),
            (1_758, 3_493),
            (1_759, 3_518),
            (1_784, 3_569),
            (1_847, 3_695),
            (1_987, 3_974),
            (2_000, 3_974),
        ] {
            assert_eq!(
                core_request(mhz),
                CoreRequest::Target { gpc2_mhz: gpc2 },
                "{mhz}"
            );
        }
        assert_eq!(offset_khz(core_request(1_784)), 102_000);
        assert_eq!(offset_khz(core_request(0)), 0);
        assert_eq!(offset_khz(core_request(2_500)), 0);
    }

    #[test]
    fn steps_follow_the_live_rated_voltage_and_keep_xbar_and_sys() {
        let scale = FllScale::gp10x_gpc2_for_tests();
        for uv in [931_250, 943_750, 950_000, 962_500] {
            let mut last = 3_467_000;
            for step in 1..=20 {
                let p = step_point(rated(uv), scale, step, 3_974).unwrap();
                assert!(p.clocks.gpc_khz > last && p.clocks.gpc_khz <= 3_974_000);
                last = p.clocks.gpc_khz;
                assert_eq!(p.rail, rated(uv).rail);
                assert_eq!(p.clocks.xbar_khz, 3_341_000);
                assert_eq!(p.clocks.sys_khz, 3_113_000);
            }
            assert_eq!(last, 3_974_000);
        }
        let cool = rated(931_250);
        assert!(step_point(cool, scale, 21, 3_974).is_none());
        assert!(step_point(cool, scale, 0, 3_974).is_none());
        assert!(step_point(cool, scale, 2, 3_493).is_none());
        // 1911 MHz, the top of the card's own curve, is step 14.
        assert_eq!(core_request(1_911), CoreRequest::Target { gpc2_mhz: 3_822 });
        assert_eq!(
            step_point(cool, scale, 14, 3_822).unwrap().clocks.gpc_khz,
            3_822_000
        );
        for uv in [900_000, 975_000, 1_068_750] {
            assert!(step_point(rated(uv), scale, 1, 3_974).is_none());
        }
        let mut other = cool;
        other.clocks.gpc_khz = 3_442_000;
        assert!(step_point(other, scale, 1, 3_974).is_none());
    }

    #[test]
    fn controller_moves_one_step_at_a_time_and_holds_below_the_limit() {
        let (top, bottom) = (4, -(STEPS_BELOW as i32));
        let mut c = StepControl::new();
        // Light load: one step per sample up to the target.
        for want in [1, 2, 3, 4, 4] {
            assert_eq!(c.step(130_000, 60, 83, top, bottom), want);
        }
        // Slightly over: down one at a time, through 1733 MHz, never past the floor.
        for want in (bottom..4).rev() {
            assert_eq!(c.step(180_001, 60, 83, top, bottom), want);
        }
        assert_eq!(c.step(180_001, 60, 83, top, bottom), bottom);
        // Inside the margin: hold.
        for _ in 0..50 {
            assert_eq!(c.step(172_001, 60, 83, top, bottom), bottom);
        }
        // Room again: one step per two seconds.
        for _ in 1..UP_SAMPLES {
            assert_eq!(c.step(172_000, 60, 83, top, bottom), bottom);
        }
        assert_eq!(c.step(172_000, 60, 83, top, bottom), bottom + 1);
    }

    #[test]
    fn controller_settles_instead_of_toggling() {
        // 176 W at 1733 MHz, 4.5 W per step: the heavy soak of 2026-12-12 with a +4 target.
        let mut c = StepControl::new();
        let (mut low, mut high) = (i32::MAX, i32::MIN);
        for sample in 0..2_000 {
            let power = (176_000 + c.position() * 4_500) as u32;
            let p = c.step(power, 70, 83, 4, -10);
            if sample > 100 {
                low = low.min(p);
                high = high.max(p);
            }
        }
        assert!(high - low <= 1, "{low}..{high}");
        assert!(low >= -2, "{low}");
    }

    #[test]
    fn controller_backs_off_for_heat_overshoot_and_faults() {
        let mut c = StepControl::new();
        for _ in 0..10 {
            c.step(100_000, 60, 83, 10, -10);
        }
        assert_eq!(c.position(), 10);
        assert_eq!(c.step(100_000, 83, 83, 10, -10), 9);
        assert_eq!(c.step(100_000, 82, 83, 10, -10), 9);
        assert_eq!(c.step(191_000, 60, 83, 10, -10), 7);
        assert_eq!(c.step(206_000, 60, 83, 10, -10), -2);
        c.fault();
        assert_eq!(c.position(), -2);
        for _ in 0..5 {
            c.step(100_000, 60, 83, 10, -10);
        }
        assert_eq!(c.position(), 3);
        c.fault();
        assert_eq!(c.position(), 0);
        // Steps withheld: the target shrinks to 1733 MHz.
        c.step(100_000, 60, 83, 10, -10);
        assert_eq!(c.step(160_000, 60, 83, 0, -10), 0);
    }
}
