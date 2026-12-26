/*
 * Copyright (C) 2026 The PenguinOS Project
 * SPDX-License-Identifier: Apache-2.0
 */

//! Laminar's per-session floor controller: how frame reports move the uclamp.min floor of the
//! session's threads and its step on the shared GPU frequency floor. No side effects here.

use std::time::{Duration, Instant};

pub const MAX_FLOOR: i32 = 1024;
const CEILING: i32 = 640;
const EFFICIENT_CEILING: i32 = 384;
const GRAPHICS_FLOOR: i32 = 192;
const FUTILE_FRAMES: i32 = 8;
// A frame over target raises the floor by this much of the full range per unit of overrun.
const RAISE_GAIN: f64 = 1.5;
// Frames with room lower it more gently, so one quick frame does not drop a busy session.
const LOWER_GAIN: f64 = 0.6;
// Frames under this share of the target count as having room.
const ROOM_RATIO: f64 = 0.75;
const QUIET_FRAMES_BEFORE_LOWERING: i32 = 2;
const MIN_STEP: i32 = 24;
const APPLY_THRESHOLD: i32 = 16;
const LOAD_UP_FLOOR: i32 = 384;
// Floor for the first frames after CPU_LOAD_RESET, which have no history.
const RESET_FLOOR: i32 = 256;
// A burst that starts this soon after the previous one ended likely needs a similar floor.
const BURST_MEMORY: Duration = Duration::from_millis(500);

// Frames with GPU time under this share of the target count as having room.
const GPU_ROOM_RATIO: f64 = 0.5;
// GPU limited: SurfaceFlinger composes on the GPU after its CPU work, so both add up.
const GPU_LATE_SHARE: f64 = 0.5;
pub(crate) const GPU_VOTE_LEASE: Duration = Duration::from_millis(150);
// Lower one step after 120 ms of easy frames at any refresh rate.
const GPU_QUIET_BEFORE_LOWERING: Duration = Duration::from_millis(120);

#[derive(Clone, Copy)]
pub enum GpuHint {
    Up,
    Down,
    Reset,
    Spike,
}

/// The floor limits of one kind of session, see laminar::policy().
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    pub ceiling: i32,
    pub reset_floor: i32,
    pub raise_gain: f64,
}

impl Default for Policy {
    fn default() -> Self {
        Policy { ceiling: CEILING, reset_floor: RESET_FLOOR, raise_gain: RAISE_GAIN }
    }
}

pub struct Floors {
    policy: Policy,
    target_nanos: i64,
    pub floor: i32,
    power_efficient: bool,
    graphics_pipeline: bool,
    quiet_frames: i32,
    futile_frames: i32,
    // Highest floor of the current burst, and of the last one once the session went idle.
    burst_peak: i32,
    last_burst_peak: i32,
    last_burst_end: Option<Instant>,
    pub gpu_level: usize,
    gpu_quiet_since: Option<Instant>,
    last_gpu_report: Option<Instant>,
}

impl Default for Floors {
    fn default() -> Self {
        Floors::new(Policy::default())
    }
}

impl Floors {
    pub fn new(policy: Policy) -> Self {
        Floors {
            policy,
            target_nanos: 16_666_666,
            floor: 0,
            power_efficient: false,
            graphics_pipeline: false,
            quiet_frames: 0,
            futile_frames: 0,
            burst_peak: 0,
            last_burst_peak: 0,
            last_burst_end: None,
            gpu_level: 0,
            gpu_quiet_since: None,
            last_gpu_report: None,
        }
    }

    pub fn policy(&self) -> Policy {
        self.policy
    }

    pub fn set_policy(&mut self, policy: Policy) {
        if policy != self.policy {
            self.policy = policy;
            self.floor = self.floor.min(self.ceiling());
        }
    }

    pub fn set_target(&mut self, target_nanos: i64) {
        if target_nanos > 0 {
            self.target_nanos = target_nanos;
        }
    }

    pub fn target_nanos(&self) -> i64 {
        self.target_nanos
    }

    pub fn set_power_efficiency(&mut self, enabled: bool) {
        self.power_efficient = enabled;
        self.floor = self.floor.min(self.ceiling());
        self.futile_frames = 0;
    }

    pub fn set_graphics_pipeline(&mut self, enabled: bool) {
        self.graphics_pipeline = enabled;
    }

    fn ceiling(&self) -> i32 {
        if self.power_efficient {
            EFFICIENT_CEILING.min(self.policy.ceiling)
        } else {
            self.policy.ceiling
        }
    }

    fn graphics_floor(&self) -> i32 {
        if self.graphics_pipeline && !self.power_efficient { GRAPHICS_FLOOR.min(self.ceiling()) } else { 0 }
    }

    fn recent_burst(&self, now: Instant) -> bool {
        self.last_burst_end.is_some_and(|end| now.saturating_duration_since(end) < BURST_MEMORY)
    }

    /// A frame report. `cpu_nanos` and `gpu_nanos` are the split of `actual_nanos` when the
    /// session reports it, else 0. Returns the session's new GPU step when it reported GPU time.
    pub fn report(
        &mut self,
        now: Instant,
        actual_nanos: i64,
        cpu_nanos: i64,
        gpu_nanos: i64,
        gpu_max_level: usize,
    ) -> Option<usize> {
        let ceiling = self.ceiling();
        let graphics_floor = self.graphics_floor();
        // First frame after the session went idle. Sessions that send no CPU_LOAD_RESET, like
        // SurfaceFlinger's, start from the last burst's floor here like rebaseline() does.
        if self.floor == 0 && self.burst_peak == 0 && self.last_burst_peak > 0 && self.recent_burst(now)
        {
            self.floor = ceiling.min(self.last_burst_peak * 3 / 4);
        }

        // The utilization floor only helps the CPU part of the work. When the session reports the
        // split, GPU bound frames must not raise it.
        let cpu_work = if cpu_nanos > 0 { cpu_nanos } else { actual_nanos };
        let ratio = cpu_work as f64 / self.target_nanos as f64;
        if ratio > 1.0 {
            self.quiet_frames = 0;
            self.futile_frames += i32::from(self.floor >= ceiling);
            if self.floor >= ceiling && self.futile_frames >= FUTILE_FRAMES {
                self.floor = ceiling / 2;
                self.futile_frames = 0;
            } else {
                let step =
                    MIN_STEP.max((self.policy.raise_gain * (ratio - 1.0) * MAX_FLOOR as f64) as i32);
                self.floor = ceiling.min(self.floor.saturating_add(step));
            }
        } else if ratio < ROOM_RATIO {
            self.futile_frames = 0;
            self.quiet_frames += 1;
            if self.quiet_frames >= QUIET_FRAMES_BEFORE_LOWERING {
                let step = (MIN_STEP / 2)
                    .max((LOWER_GAIN * (ROOM_RATIO - ratio) * MAX_FLOOR as f64) as i32);
                self.floor = 0.max(self.floor - step);
            }
        } else {
            self.quiet_frames = 0;
            self.futile_frames = 0;
        }
        self.floor = self.floor.max(graphics_floor);
        self.burst_peak = self.burst_peak.max(self.floor);

        if gpu_nanos <= 0 {
            self.gpu_quiet_since = None;
            return None;
        }
        if self.last_gpu_report.replace(now).is_some_and(|last| {
            now.saturating_duration_since(last) >= GPU_VOTE_LEASE
        }) {
            // The shared GPU vote has expired. Assess this workload from the baseline.
            self.gpu_level = 0;
            self.gpu_quiet_since = None;
        }
        let gpu_ratio = gpu_nanos as f64 / self.target_nanos as f64;
        let actual_ratio = actual_nanos as f64 / self.target_nanos as f64;
        if gpu_ratio > 1.0 || (actual_ratio > 1.0 && gpu_ratio >= GPU_LATE_SHARE) {
            let far_behind = gpu_ratio > 1.5 || actual_ratio > 1.5;
            self.gpu_level = gpu_max_level.min(self.gpu_level + if far_behind { 2 } else { 1 });
            self.gpu_quiet_since = None;
        } else if gpu_ratio < GPU_ROOM_RATIO && actual_ratio < ROOM_RATIO {
            let since = *self.gpu_quiet_since.get_or_insert(now);
            if now.saturating_duration_since(since) >= GPU_QUIET_BEFORE_LOWERING {
                self.gpu_level = self.gpu_level.saturating_sub(1);
                self.gpu_quiet_since = Some(now);
            }
        } else {
            self.gpu_quiet_since = None;
        }
        Some(self.gpu_level)
    }

    pub fn load_up(&mut self) {
        self.floor = self.floor.max(LOAD_UP_FLOOR.min(self.ceiling()));
    }

    pub fn load_spike(&mut self) {
        self.floor = self.ceiling();
    }

    pub fn load_down(&mut self) {
        self.floor = (self.floor / 2).max(self.graphics_floor());
        self.quiet_frames = 0;
        self.futile_frames = 0;
    }

    /// CPU_LOAD_RESUME: the work from before the session went idle is back.
    pub fn resume(&mut self) {
        let previous = self.burst_peak.max(self.last_burst_peak);
        self.floor = self.floor.max(self.ceiling().min(previous));
        self.burst_peak = self.burst_peak.max(self.floor);
    }

    /// Like the CPU hints, repeating a GPU hint does not raise the step further. `up` and `spike`
    /// are the steps GPU_LOAD_UP and GPU_LOAD_SPIKE raise the session to at least.
    pub fn gpu_hint(&mut self, hint: GpuHint, up: usize, spike: usize, gpu_max_level: usize) -> usize {
        let level = match hint {
            GpuHint::Up => self.gpu_level.max(up),
            GpuHint::Down => self.gpu_level.saturating_sub(1),
            GpuHint::Reset => 1,
            GpuHint::Spike => self.gpu_level.max(spike),
        };
        self.gpu_level = level.min(gpu_max_level);
        self.gpu_quiet_since = None;
        self.gpu_level
    }

    /// CPU_LOAD_RESET: the coming work is unknown, start from a baseline floor.
    pub fn rebaseline(&mut self, now: Instant) {
        let mut floor = self.policy.reset_floor;
        if self.recent_burst(now) {
            floor = floor.max(self.last_burst_peak * 3 / 4);
        }
        self.floor = self.ceiling().min(floor);
        self.futile_frames = 0;
        self.quiet_frames = 0;
        self.burst_peak = self.floor;
    }

    /// The session stopped reporting frames: remember the burst and drop the floors.
    pub fn end_burst(&mut self, now: Instant) {
        self.last_burst_peak = self.burst_peak;
        self.last_burst_end = Some(now);
        self.burst_peak = 0;
        self.reset();
    }

    pub fn reset(&mut self) {
        self.floor = 0;
        self.quiet_frames = 0;
        self.gpu_level = 0;
        self.gpu_quiet_since = None;
        self.last_gpu_report = None;
    }
}

/// Whether a floor change is worth the sched_setattr calls. `applied` is None before the first.
pub fn should_apply(applied: Option<i32>, value: i32) -> bool {
    match applied {
        None => true,
        Some(applied) if value == applied => false,
        Some(applied) => value == 0 || (value - applied).abs() >= APPLY_THRESHOLD,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TARGET: i64 = 10_000_000;

    fn floors() -> Floors {
        let mut f = Floors::default();
        f.set_target(TARGET);
        f
    }

    #[test]
    fn overrun_raises_by_gain() {
        let mut f = floors();
        f.report(Instant::now(), TARGET * 3 / 2, 0, 0, 0);
        // 1.5 * 0.5 * 1024
        assert_eq!(f.floor, 768.min(CEILING));
        let mut f = floors();
        f.report(Instant::now(), TARGET + TARGET / 100, 0, 0, 0);
        assert_eq!(f.floor, MIN_STEP);
    }

    #[test]
    fn room_lowers_after_two_quiet_frames() {
        let mut f = floors();
        f.load_spike();
        let now = Instant::now();
        f.report(now, TARGET / 4, 0, 0, 0);
        assert_eq!(f.floor, CEILING);
        f.report(now, TARGET / 4, 0, 0, 0);
        let expected_drop = (LOWER_GAIN * (ROOM_RATIO - 0.25) * MAX_FLOOR as f64) as i32;
        assert_eq!(f.floor, CEILING - expected_drop);
    }

    #[test]
    fn cpu_split_keeps_gpu_bound_frames_from_raising() {
        let mut f = floors();
        f.report(Instant::now(), TARGET * 3 / 2, TARGET / 2, TARGET * 6 / 5, 5);
        assert_eq!(f.floor, 0);
        assert_eq!(f.gpu_level, 1);
    }

    #[test]
    fn futile_frames_at_ceiling_halve_the_floor() {
        let mut f = floors();
        f.load_spike();
        let now = Instant::now();
        for _ in 0..FUTILE_FRAMES - 1 {
            f.report(now, TARGET * 2, 0, 0, 0);
            assert_eq!(f.floor, CEILING);
        }
        f.report(now, TARGET * 2, 0, 0, 0);
        assert_eq!(f.floor, CEILING / 2);
    }

    #[test]
    fn gpu_far_behind_climbs_two_and_caps() {
        let mut f = floors();
        let now = Instant::now();
        assert_eq!(f.report(now, TARGET * 2, TARGET / 2, TARGET * 2, 3), Some(2));
        assert_eq!(f.report(now, TARGET * 2, TARGET / 2, TARGET * 2, 3), Some(3));
    }

    #[test]
    fn new_gpu_work_does_not_restore_an_expired_floor() {
        let mut f = floors();
        let now = Instant::now();
        assert_eq!(f.report(now, TARGET * 2, TARGET / 2, TARGET * 2, 5), Some(2));
        assert_eq!(
            f.report(now + Duration::from_millis(100), TARGET / 2, TARGET / 2, 0, 5),
            None
        );
        assert_eq!(
            f.report(now + GPU_VOTE_LEASE, TARGET / 2, TARGET / 4, TARGET / 4, 5),
            Some(0)
        );
    }

    #[test]
    fn gpu_decay_uses_the_same_quiet_time_at_60_and_120_hz() {
        for hz in [60, 120] {
            let mut f = floors();
            let now = Instant::now();
            assert_eq!(f.report(now, TARGET * 2, TARGET / 2, TARGET * 2, 3), Some(2));

            let quiet_frames = (hz * GPU_QUIET_BEFORE_LOWERING.as_millis() as u64) / 1000;
            for frame in 0..quiet_frames {
                let at = now + Duration::from_nanos(frame * 1_000_000_000 / hz);
                assert_eq!(f.report(at, TARGET / 4, TARGET / 8, TARGET / 8, 3), Some(2));
            }

            let deadline = now + GPU_QUIET_BEFORE_LOWERING;
            assert_eq!(f.report(deadline, TARGET / 4, TARGET / 8, TARGET / 8, 3), Some(1));
            assert_eq!(f.report(deadline, TARGET / 4, TARGET / 8, TARGET / 8, 3), Some(1));
        }
    }

    #[test]
    fn burst_memory_seeds_the_next_burst() {
        let mut f = floors();
        let now = Instant::now();
        f.load_spike();
        f.report(now, TARGET, 0, 0, 0);
        f.end_burst(now);
        assert_eq!(f.floor, 0);
        f.report(now + Duration::from_millis(200), TARGET * 4 / 5, 0, 0, 0);
        assert_eq!(f.floor, CEILING * 3 / 4);

        let mut f = floors();
        f.load_spike();
        f.report(now, TARGET, 0, 0, 0);
        f.end_burst(now);
        f.report(now + BURST_MEMORY, TARGET * 4 / 5, 0, 0, 0);
        assert_eq!(f.floor, 0);
    }

    #[test]
    fn rebaseline_uses_reset_floor_or_last_burst() {
        let mut f = floors();
        let now = Instant::now();
        f.rebaseline(now);
        assert_eq!(f.floor, RESET_FLOOR);
        f.load_spike();
        f.report(now, TARGET, 0, 0, 0);
        f.end_burst(now);
        f.rebaseline(now);
        assert_eq!(f.floor, RESET_FLOOR.max(CEILING * 3 / 4));
    }

    #[test]
    fn efficiency_lowers_an_existing_floor_and_caps_future_spikes() {
        let mut f = floors();
        f.load_spike();
        f.set_power_efficiency(true);
        assert_eq!(f.floor, EFFICIENT_CEILING);
        f.load_up();
        f.report(Instant::now(), TARGET * 3 / 2, 0, 0, 0);
        assert_eq!(f.floor, EFFICIENT_CEILING);
        f.set_power_efficiency(false);
        f.load_spike();
        assert_eq!(f.floor, CEILING);
    }

    #[test]
    fn graphics_floor_requires_active_reports_and_yields_to_efficiency() {
        let mut f = floors();
        let now = Instant::now();
        f.set_graphics_pipeline(true);
        assert_eq!(f.floor, 0);
        f.report(now, TARGET, 0, 0, 0);
        assert_eq!(f.floor, GRAPHICS_FLOOR);
        f.end_burst(now);
        assert_eq!(f.floor, 0);
        f.set_power_efficiency(true);
        f.report(now + BURST_MEMORY, TARGET, 0, 0, 0);
        assert_eq!(f.floor, 0);
        f.set_power_efficiency(false);
        f.set_graphics_pipeline(false);
        f.report(now + BURST_MEMORY, TARGET, 0, 0, 0);
        assert_eq!(f.floor, 0);
    }

    #[test]
    fn load_down_halves_but_keeps_the_graphics_floor() {
        let mut f = floors();
        f.load_spike();
        f.load_down();
        assert_eq!(f.floor, CEILING / 2);
        f.set_graphics_pipeline(true);
        f.load_down();
        f.load_down();
        assert_eq!(f.floor, GRAPHICS_FLOOR);
    }

    #[test]
    fn resume_returns_to_the_last_burst_at_any_age() {
        let mut f = floors();
        let now = Instant::now();
        f.resume();
        assert_eq!(f.floor, 0);
        f.load_up();
        f.report(now, TARGET * 4 / 5, 0, 0, 0);
        f.end_burst(now);
        f.resume();
        assert_eq!(f.floor, LOAD_UP_FLOOR);
        f.set_power_efficiency(true);
        f.resume();
        assert_eq!(f.floor, EFFICIENT_CEILING);
    }

    #[test]
    fn repeated_gpu_hints_do_not_ratchet() {
        let mut f = floors();
        assert_eq!(f.gpu_hint(GpuHint::Down, 2, 4, 5), 0);
        for _ in 0..3 {
            assert_eq!(f.gpu_hint(GpuHint::Spike, 2, 4, 5), 4);
        }
        assert_eq!(f.gpu_hint(GpuHint::Up, 2, 4, 5), 4);
        assert_eq!(f.gpu_hint(GpuHint::Reset, 2, 4, 5), 1);
        assert_eq!(f.gpu_hint(GpuHint::Up, 2, 4, 5), 2);
        assert_eq!(f.gpu_hint(GpuHint::Up, 2, 4, 5), 2);
        assert_eq!(f.gpu_hint(GpuHint::Down, 2, 4, 5), 1);
        // No frequency table: no GPU votes at all.
        assert_eq!(f.gpu_hint(GpuHint::Reset, 0, 0, 0), 0);
    }

    #[test]
    fn policy_sets_ceiling_reset_floor_and_gain() {
        let policy = Policy { ceiling: 800, reset_floor: 512, raise_gain: 3.0 };
        let mut f = Floors::new(policy);
        f.set_target(TARGET);
        f.rebaseline(Instant::now());
        assert_eq!(f.floor, 512);
        // 3.0 * 0.05 * 1024
        f.report(Instant::now(), TARGET * 105 / 100, 0, 0, 0);
        assert_eq!(f.floor, 512 + 153);
        f.load_spike();
        assert_eq!(f.floor, 800);
        f.set_power_efficiency(true);
        assert_eq!(f.floor, EFFICIENT_CEILING);
    }

    #[test]
    fn tiny_target_does_not_overflow() {
        let mut f = Floors::default();
        f.set_target(1);
        let now = Instant::now();
        f.report(now, 5_000_000, 0, 5_000_000, 3);
        f.report(now, 5_000_000, 0, 5_000_000, 3);
        assert_eq!(f.floor, CEILING);
        assert_eq!(f.gpu_level, 3);
    }

    #[test]
    fn apply_threshold() {
        assert!(should_apply(None, 0));
        assert!(!should_apply(Some(100), 100));
        assert!(!should_apply(Some(100), 110));
        assert!(should_apply(Some(100), 116));
        assert!(should_apply(Some(100), 0));
    }
}
