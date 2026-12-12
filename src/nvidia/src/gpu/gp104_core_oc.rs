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
//! - Every stock request for 3467 MHz used 931.25 mV with XBAR2 3341 and SYS2 3113 MHz. Stock is
//!   stopped by the table's frequency cap, not by voltage or power (115 W under an FMA load).
//!
//! So every clock above 1733 MHz at 931.25 mV is outside the curve NVIDIA characterised for the
//! card: this module spends timing margin and never adds voltage. XBAR and SYS keep their stock
//! 1733 MHz values.

use super::{
    gp107_clock_fll::FllScale,
    gp107_clock_transition::{FllClocks, LogicRail, OperatingPoint},
};

/// Stock P0 maximum, GPC2CLK MHz, and the voltage of every stock request for it.
pub const RATED_GPC2_MHZ: u32 = 3_467;
pub const RATED_UV: u32 = 931_250;
/// The live curve must still put 3467 MHz in this range, or the steps are withheld: a lower
/// value would mean the PMU's own curve moved with our offset, a higher one that the card
/// currently needs more voltage than stock used in the trace.
pub const RATED_UV_MIN: u32 = 912_500;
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
        && rated.rail.target_uv <= RATED_UV
}

/// The `step`-th operating point above the rated one (1-based), all at `RATED_UV` with the rated
/// XBAR and SYS clocks; `None` past `target_gpc2_mhz`.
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
        rail: LogicRail {
            target_uv: RATED_UV,
            ..rated.rail
        },
    })
}

/// Where the power cap goes when the board exceeds its limit at the stock clock: the base point
/// the stock driver itself runs in P0 (1607 MHz at 862.5 mV; 4 of 6 loads in the trace).
pub const fn power_cap_point(rated: OperatingPoint) -> OperatingPoint {
    OperatingPoint {
        clocks: FllClocks {
            gpc_khz: 3_214_000,
            xbar_khz: 3_113_000,
            sys_khz: 2_885_000,
        },
        rail: LogicRail {
            target_uv: 862_500,
            minimum_uv: rated.rail.minimum_uv,
        },
    }
}

/// Samples (200 ms each) above the limit before capping, and at or below `RELEASE_MW` before
/// going back to the stock clock.
pub const CAP_SAMPLES: u32 = 3;
pub const RELEASE_SAMPLES: u32 = 25;
pub const RELEASE_MW: u32 = 150_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapAction {
    None,
    Engage,
    Release,
}

/// Board power cap below the overclock ladder. Above the stock clock the governor already steps
/// down on power; this handles more than 180 W at the stock clock itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PowerCap {
    active: bool,
    streak: u32,
}

impl PowerCap {
    pub const fn new() -> Self {
        Self {
            active: false,
            streak: 0,
        }
    }

    pub const fn is_active(&self) -> bool {
        self.active
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// `at_rated`: the core is at (not above) the stock clock. A missing reading never releases.
    pub fn step(&mut self, power_mw: Option<u32>, at_rated: bool) -> CapAction {
        let hit = match power_mw {
            Some(mw) if self.active => mw <= RELEASE_MW,
            Some(mw) => at_rated && mw > POWER_LIMIT_MW,
            None => false,
        };
        if !hit {
            self.streak = 0;
            return CapAction::None;
        }
        self.streak += 1;
        let needed = if self.active {
            RELEASE_SAMPLES
        } else {
            CAP_SAMPLES
        };
        if self.streak < needed {
            return CapAction::None;
        }
        self.streak = 0;
        self.active = !self.active;
        if self.active {
            CapAction::Engage
        } else {
            CapAction::Release
        }
    }
}

#[cfg(test)]
mod tests {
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
    fn steps_never_add_voltage_or_move_xbar_and_sys() {
        let scale = FllScale::gp10x_gpc2_for_tests();
        let mut last = 3_467_000;
        for step in 1..=20 {
            let p = step_point(rated(925_000), scale, step, 3_974).unwrap();
            assert!(p.clocks.gpc_khz > last && p.clocks.gpc_khz <= 3_974_000);
            last = p.clocks.gpc_khz;
            assert_eq!(p.rail.target_uv, RATED_UV);
            assert_eq!(p.clocks.xbar_khz, 3_341_000);
            assert_eq!(p.clocks.sys_khz, 3_113_000);
        }
        assert_eq!(last, 3_974_000);
        assert!(step_point(rated(RATED_UV), scale, 21, 3_974).is_none());
        assert!(step_point(rated(RATED_UV), scale, 0, 3_974).is_none());
        assert!(step_point(rated(RATED_UV), scale, 2, 3_493).is_none());
        // A rated point that moved withholds every step.
        for uv in [900_000, 943_750, 1_068_750] {
            assert!(step_point(rated(uv), scale, 1, 3_974).is_none());
        }
        let mut other = rated(RATED_UV);
        other.clocks.gpc_khz = 3_442_000;
        assert!(step_point(other, scale, 1, 3_974).is_none());
        let cap = power_cap_point(rated(RATED_UV));
        assert!(cap.rail.target_uv < RATED_UV && cap.clocks.gpc_khz < 3_467_000);
    }

    #[test]
    fn power_cap_engages_at_the_stock_clock_and_never_releases_blind() {
        let mut cap = PowerCap::new();
        // Above the stock clock the governor steps down; the cap waits.
        for _ in 0..10 {
            assert_eq!(cap.step(Some(200_000), false), CapAction::None);
        }
        assert_eq!(cap.step(Some(180_001), true), CapAction::None);
        assert_eq!(cap.step(Some(180_001), true), CapAction::None);
        assert_eq!(cap.step(Some(180_001), true), CapAction::Engage);
        assert!(cap.is_active());
        for _ in 0..RELEASE_SAMPLES * 2 {
            assert_eq!(cap.step(None, true), CapAction::None);
            assert_eq!(cap.step(Some(150_001), true), CapAction::None);
        }
        for _ in 1..RELEASE_SAMPLES {
            assert_eq!(cap.step(Some(150_000), true), CapAction::None);
        }
        assert_eq!(cap.step(Some(150_000), true), CapAction::Release);
        assert!(!cap.is_active());
        // Exactly at the limit is allowed.
        for _ in 0..10 {
            assert_eq!(cap.step(Some(180_000), true), CapAction::None);
        }
    }
}
