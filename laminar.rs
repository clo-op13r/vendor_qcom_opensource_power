/*
 * Copyright (C) 2026 The PenguinOS Project
 * SPDX-License-Identifier: Apache-2.0
 */

//! Laminar keeps a hint session's threads on time by raising their scheduler utilization floor
//! (uclamp.min) when frames run over the target and lowering it again when they have room.
//! Sessions that report GPU time (SurfaceFlinger) also vote for a GPU frequency floor.

use crate::cpu::{ApplyError, CpuFloorVotes};
use crate::floors::{should_apply, Floors, GpuHint, Policy, MAX_FLOOR};
use crate::gpu::{self, Owner};
use android_hardware_power::aidl::android::hardware::power::{
    SessionMode::SessionMode, SessionTag::SessionTag,
};
use log::warn;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread;
use std::time::{Duration, Instant};

// A session that stops reporting frames is idle; its floor drops back after this long.
const IDLE_RESET: Duration = Duration::from_millis(150);
// The expensive rendering vote lasts only while frames keep being reported.
const EXPENSIVE_RENDERING_LEASE: Duration = Duration::from_millis(100);
// Vote only for a stream of blurred frames. Single composites, like the ones region sampling
// causes a few times a second on an idle screen, are not worth a GPU floor.
const EXPENSIVE_STREAM_GAP: Duration = Duration::from_millis(50);
// Blurred frames vote for the share of the maximum GPU clock in this property, or the lowest step
// without it. Large panels set it: the governor ramps too slowly for a shade animation over blur,
// whose own frames need most of the GPU there.
const EXPENSIVE_RENDERING_GPU_PERCENT_PROP: &str = "ro.vendor.power.laminar.blur_gpu_percent";
// GPU_LOAD_UP and GPU_LOAD_SPIKE raise the session's GPU step to these shares of the maximum clock.
const GPU_LOAD_UP_PERCENT: i64 = 60;
const GPU_LOAD_SPIKE_PERCENT: i64 = 80;
// Input events renew the touch vote about every 100 ms while a finger is down.
const INTERACTION_GPU_LEASE: Duration = Duration::from_millis(150);
const MAX_INTERACTION_GPU_LEASE: Duration = Duration::from_millis(1000);

const SCHED_FLAG_KEEP_ALL: u64 = 0x18;
const SCHED_FLAG_UTIL_CLAMP_MIN: u64 = 0x20;

#[repr(C)]
#[derive(Default)]
struct SchedAttr {
    size: u32,
    sched_policy: u32,
    sched_flags: u64,
    sched_nice: i32,
    sched_priority: u32,
    sched_runtime: u64,
    sched_deadline: u64,
    sched_period: u64,
    sched_util_min: u32,
    sched_util_max: u32,
}

fn set_util_min(tid: i32, value: i32) -> Result<(), ApplyError> {
    let attr = SchedAttr {
        size: std::mem::size_of::<SchedAttr>() as u32,
        sched_flags: SCHED_FLAG_KEEP_ALL | SCHED_FLAG_UTIL_CLAMP_MIN,
        sched_util_min: value as u32,
        sched_util_max: MAX_FLOOR as u32,
        ..Default::default()
    };
    // sys_sched_setattr reads task params for SCHED_FLAG_KEEP_PARAMS before
    // locking the runqueue, so a concurrent SCHED_FIFO <-> SCHED_NORMAL
    // transition (e.g. RenderThread) can transiently return EINVAL.
    for attempt in 0..3 {
        // SAFETY: `attr` is a valid sched_attr that outlives the call; the kernel only reads it.
        if unsafe { libc::syscall(libc::SYS_sched_setattr, tid, &attr as *const SchedAttr, 0) }
            == 0
        {
            return Ok(());
        }
        let error = std::io::Error::last_os_error();
        match error.raw_os_error() {
            Some(libc::ESRCH) => return Err(ApplyError::Gone),
            Some(libc::EAGAIN | libc::EINTR | libc::EBUSY) => return Err(ApplyError::Retry),
            Some(libc::EINVAL) if attempt < 2 => continue,
            Some(libc::EINVAL) => {
                warn!("sched_setattr uclamp.min {value} on {tid}: {error}");
                return Err(ApplyError::Retry);
            }
            _ => {
                warn!("sched_setattr uclamp.min {value} on {tid}: {error}");
                return Err(ApplyError::Rejected);
            }
        }
    }
    Err(ApplyError::Retry)
}

#[derive(Default)]
struct ExpensiveRendering {
    enabled: bool,
    last_frame: Option<Instant>,
    renewals: u64,
}

impl ExpensiveRendering {
    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.last_frame = None;
        }
    }

    fn report(&mut self, tag: SessionTag, now: Instant) -> bool {
        if !self.enabled || tag != SessionTag::SURFACEFLINGER {
            return false;
        }
        let last = self.last_frame.replace(now);
        if last.is_some_and(|last| now.saturating_duration_since(last) < EXPENSIVE_STREAM_GAP) {
            self.renewals += 1;
            return true;
        }
        false
    }
}

static EXPENSIVE_RENDERING: OnceLock<Mutex<ExpensiveRendering>> = OnceLock::new();

fn expensive_rendering() -> &'static Mutex<ExpensiveRendering> {
    EXPENSIVE_RENDERING.get_or_init(Mutex::default)
}

fn expensive_rendering_step() -> usize {
    static STEP: OnceLock<usize> = OnceLock::new();
    *STEP.get_or_init(|| {
        let percent = crate::perf::get_prop_int(EXPENSIVE_RENDERING_GPU_PERCENT_PROP, 0);
        if (1..=100).contains(&percent) { gpu::step_at_percent(percent as i64).max(1) } else { 1 }
    })
}

/// Sent just before SurfaceFlinger composes blur or a color conversion on the GPU.
pub fn set_expensive_rendering(expected: bool) {
    let mut state = expensive_rendering().lock().unwrap();
    state.set_enabled(expected);
    if !expected {
        gpu::vote(Owner::ExpensiveRendering, 0, EXPENSIVE_RENDERING_LEASE);
    }
}

/// Touch input: hold a GPU floor briefly so the first frames of a gesture do not wait for the
/// GPU clock to ramp up.
pub fn interaction(duration_ms: i32) {
    let lease = INTERACTION_GPU_LEASE
        .max(Duration::from_millis(duration_ms.max(0) as u64))
        .min(MAX_INTERACTION_GPU_LEASE);
    gpu::vote(Owner::Interaction, 1, lease);
}

/// Clears transient GPU floors when the display turns off.
pub fn set_interactive(enabled: bool) {
    if !enabled {
        gpu::vote(Owner::Interaction, 0, Duration::ZERO);
        gpu::vote(Owner::ExpensiveRendering, 0, Duration::ZERO);
    }
}

fn tag_name(tag: SessionTag) -> &'static str {
    match tag {
        SessionTag::SURFACEFLINGER => "sf",
        SessionTag::HWUI => "hwui",
        SessionTag::GAME => "game",
        SessionTag::APP => "app",
        SessionTag::SYSUI => "sysui",
        _ => "other",
    }
}

fn system_prop_int(name: &str, default: i32) -> i32 {
    let Ok(name) = std::ffi::CString::new(name) else { return default };
    let mut value = [0 as libc::c_char; libc::PROP_VALUE_MAX as usize];
    // SAFETY: `name` is NUL terminated and `value` holds PROP_VALUE_MAX bytes.
    let len = unsafe { libc::__system_property_get(name.as_ptr(), value.as_mut_ptr()) };
    if len <= 0 {
        return default;
    }
    // SAFETY: the property value is NUL terminated within `value`.
    let value = unsafe { std::ffi::CStr::from_ptr(value.as_ptr()) };
    value.to_str().ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

extern "C" {
    // bionic: changes whenever any system property changes.
    fn __system_property_area_serial() -> u32;
}

/// The floor policy of a session tag: the defaults, or vendor.power.laminar.<tag>.ceiling,
/// .reset_floor and .raise_gain_percent where a device or a test sets them. Read again after
/// properties change, so live sessions follow.
fn policy(tag: SessionTag) -> Policy {
    static CACHE: Mutex<Option<(u32, HashMap<i32, Policy>)>> = Mutex::new(None);
    // SAFETY: no arguments; reads the property area's serial.
    let serial = unsafe { __system_property_area_serial() };
    let mut cache = CACHE.lock().unwrap();
    if cache.as_ref().is_none_or(|(cached, _)| *cached != serial) {
        *cache = Some((serial, HashMap::new()));
    }
    let (_, policies) = cache.as_mut().unwrap();
    *policies.entry(tag.0).or_insert_with(|| read_policy(tag))
}

fn read_policy(tag: SessionTag) -> Policy {
    let defaults = Policy::default();
    let prop = |name: &str, default: i32| {
        system_prop_int(&format!("vendor.power.laminar.{}.{name}", tag_name(tag)), default)
    };
    let ceiling = prop("ceiling", defaults.ceiling).clamp(0, MAX_FLOOR);
    let reset_floor = prop("reset_floor", defaults.reset_floor).clamp(0, ceiling);
    let gain_percent = prop("raise_gain_percent", (defaults.raise_gain * 100.0).round() as i32);
    Policy { ceiling, reset_floor, raise_gain: f64::from(gain_percent.clamp(10, 1000)) / 100.0 }
}

fn cpu_votes() -> &'static Mutex<CpuFloorVotes> {
    static VOTES: OnceLock<Mutex<CpuFloorVotes>> = OnceLock::new();
    VOTES.get_or_init(Mutex::default)
}

fn sessions() -> &'static Mutex<HashMap<u64, Weak<Laminar>>> {
    static SESSIONS: OnceLock<Mutex<HashMap<u64, Weak<Laminar>>>> = OnceLock::new();
    SESSIONS.get_or_init(Mutex::default)
}

pub fn dump(output: &mut dyn std::io::Write) -> std::io::Result<()> {
    let stats = cpu_votes().lock().unwrap().counts;
    let (enabled, renewals) = {
        let state = expensive_rendering().lock().unwrap();
        (state.enabled, state.renewals)
    };
    writeln!(
        output,
        "CPU floor changes: requested={} applied={} failed={} expired_sessions={}",
        stats.requested, stats.applied, stats.failed, stats.expired
    )?;
    writeln!(output, "Expensive rendering: enabled={enabled} compositor_renewals={renewals}")?;
    let mut live: Vec<Arc<Laminar>> =
        sessions().lock().unwrap().values().filter_map(Weak::upgrade).collect();
    live.sort_by_key(|session| session.id);
    writeln!(output, "Sessions: {}", live.len())?;
    for session in live {
        let state = session.state.lock().unwrap();
        writeln!(
            output,
            "  id={} tag={} threads={:?} cpu_floor={} gpu_step={} target_ns={} policy={:?}",
            session.id,
            format!("{:?}", session.tag).trim_start_matches("r#"),
            state.threads,
            state.requested.unwrap_or(0),
            state.floors.gpu_level,
            state.floors.target_nanos(),
            state.floors.policy(),
        )?;
    }
    Ok(())
}

struct State {
    threads: Vec<i32>,
    floors: Floors,
    requested: Option<i32>,
    last_activity: Instant,
}

impl State {
    fn update_votes<'a>(
        id: u64, threads: impl Iterator<Item = &'a i32>, value: i32,
    ) {
        let mut votes = cpu_votes().lock().unwrap();
        let now = Instant::now();
        let mut retry = false;
        for &tid in threads.filter(|&&tid| tid > 0) {
            retry |= votes.update(tid, id, value, now, &mut set_util_min);
        }
        drop(votes);
        if retry {
            let timer = idle_timer();
            let _deadlines = timer.deadlines.lock().unwrap();
            timer.changed.notify_one();
        }
    }

    fn apply(&mut self, id: u64, value: i32) {
        if should_apply(self.requested, value) {
            Self::update_votes(id, self.threads.iter(), value);
            self.requested = Some(value);
        }
    }
}

pub struct Laminar {
    id: u64,
    owner: Owner,
    tag: SessionTag,
    state: Mutex<State>,
}

impl Laminar {
    pub fn new(id: u64, threads: &[i32], tag: SessionTag) -> Arc<Laminar> {
        let laminar = Arc::new(Laminar {
            id,
            owner: Owner::Session(id),
            tag,
            state: Mutex::new(State {
                threads: threads.to_vec(),
                floors: Floors::new(policy(tag)),
                requested: None,
                last_activity: Instant::now(),
            }),
        });
        sessions().lock().unwrap().insert(id, Arc::downgrade(&laminar));
        laminar
    }

    pub fn set_threads(&self, threads: &[i32]) {
        let mut state = self.state.lock().unwrap();
        let floor = state.requested.unwrap_or(0);
        State::update_votes(self.id, state.threads.iter().filter(|tid| !threads.contains(tid)), 0);
        State::update_votes(self.id, threads.iter().filter(|tid| !state.threads.contains(tid)), floor);
        state.threads = threads.to_vec();
    }

    pub fn set_target(&self, target_nanos: i64) {
        self.state.lock().unwrap().floors.set_target(target_nanos);
    }

    pub fn set_mode(&self, mode: SessionMode, enabled: bool) {
        let mut state = self.state.lock().unwrap();
        match mode {
            SessionMode::POWER_EFFICIENCY => state.floors.set_power_efficiency(enabled),
            SessionMode::GRAPHICS_PIPELINE => state.floors.set_graphics_pipeline(enabled),
            _ => return,
        }
        let floor = state.floors.floor;
        if state.requested.is_some_and(|requested| floor < requested) {
            State::update_votes(self.id, state.threads.iter(), floor);
            state.requested = Some(floor);
        }
    }

    pub fn report(self: &Arc<Self>, actual_nanos: i64, cpu_nanos: i64, gpu_nanos: i64) {
        if self.tag == SessionTag::SURFACEFLINGER {
            let mut rendering = expensive_rendering().lock().unwrap();
            if rendering.report(self.tag, Instant::now()) {
                gpu::vote(
                    Owner::ExpensiveRendering,
                    expensive_rendering_step(),
                    EXPENSIVE_RENDERING_LEASE,
                );
            }
        }
        {
            let mut state = self.state.lock().unwrap();
            let now = Instant::now();
            state.last_activity = now;
            state.floors.set_policy(policy(self.tag));
            let max_level = gpu::steps_hz().len() - 1;
            let gpu_level = state.floors.report(now, actual_nanos, cpu_nanos, gpu_nanos, max_level);
            let floor = state.floors.floor;
            state.apply(self.id, floor);
            // Under the session lock, so an older report cannot resurrect a vote after reset().
            if let Some(level) = gpu_level {
                gpu::vote(self.owner, level, gpu::DEFAULT_LEASE);
            }
        }
        self.arm_idle();
    }

    fn update(self: &Arc<Self>, change: impl FnOnce(&mut Floors, Instant)) {
        {
            let mut state = self.state.lock().unwrap();
            let now = Instant::now();
            state.last_activity = now;
            state.floors.set_policy(policy(self.tag));
            change(&mut state.floors, now);
            let floor = state.floors.floor;
            state.apply(self.id, floor);
        }
        self.arm_idle();
    }

    pub fn load_up(self: &Arc<Self>) {
        self.update(|f, _| f.load_up());
    }

    pub fn load_spike(self: &Arc<Self>) {
        self.update(|f, _| f.load_spike());
    }

    pub fn rebaseline(self: &Arc<Self>) {
        self.update(Floors::rebaseline);
    }

    pub fn load_down(self: &Arc<Self>) {
        self.update(|f, _| f.load_down());
    }

    pub fn resume(self: &Arc<Self>) {
        self.update(|f, _| f.resume());
    }

    pub fn gpu_hint(self: &Arc<Self>, hint: GpuHint) {
        {
            let mut state = self.state.lock().unwrap();
            state.last_activity = Instant::now();
            let level = state.floors.gpu_hint(
                hint,
                gpu::step_at_percent(GPU_LOAD_UP_PERCENT),
                gpu::step_at_percent(GPU_LOAD_SPIKE_PERCENT),
                gpu::steps_hz().len() - 1,
            );
            gpu::vote(self.owner, level, gpu::DEFAULT_LEASE);
        }
        self.arm_idle();
    }

    pub fn reset(&self) {
        let mut state = self.state.lock().unwrap();
        state.floors.reset();
        state.apply(self.id, 0);
        gpu::vote(self.owner, 0, gpu::DEFAULT_LEASE);
    }

    fn reset_if_idle(&self) {
        let mut state = self.state.lock().unwrap();
        let now = Instant::now();
        // A report that raced the idle timer keeps the session busy.
        if now.saturating_duration_since(state.last_activity) < IDLE_RESET {
            return;
        }
        if state.requested.is_some_and(|floor| floor > 0) {
            cpu_votes().lock().unwrap().counts.expired += 1;
        }
        state.floors.end_burst(now);
        state.apply(self.id, 0);
        gpu::vote(self.owner, 0, gpu::DEFAULT_LEASE);
    }

    fn arm_idle(self: &Arc<Self>) {
        let timer = idle_timer();
        let mut deadlines = timer.deadlines.lock().unwrap();
        deadlines.insert(self.owner, (Instant::now() + IDLE_RESET, Arc::downgrade(self)));
        timer.changed.notify_one();
    }
}

impl Drop for Laminar {
    fn drop(&mut self) {
        self.reset();
        sessions().lock().unwrap().remove(&self.id);
    }
}

struct IdleTimer {
    deadlines: Mutex<HashMap<Owner, (Instant, Weak<Laminar>)>>,
    changed: Condvar,
}

fn idle_timer() -> &'static IdleTimer {
    static TIMER: OnceLock<IdleTimer> = OnceLock::new();
    TIMER.get_or_init(|| {
        thread::Builder::new()
            .name("laminar-idle".to_owned())
            .spawn(idle_loop)
            .expect("Failed to start the Laminar idle thread");
        IdleTimer { deadlines: Mutex::default(), changed: Condvar::new() }
    })
}

fn idle_loop() {
    let timer = idle_timer();
    let mut deadlines = timer.deadlines.lock().unwrap();
    loop {
        let now = Instant::now();
        let mut expired = Vec::new();
        deadlines.retain(|_, (deadline, session)| {
            if *deadline > now {
                return true;
            }
            expired.extend(session.upgrade());
            false
        });
        let retry = cpu_votes().lock().unwrap().next_retry();
        let retry_due = retry.is_some_and(|at| now >= at);
        if !expired.is_empty() || retry_due {
            drop(deadlines);
            if retry_due {
                cpu_votes().lock().unwrap().retry(now, set_util_min);
            }
            // Session locks are never taken under the timer lock.
            for session in expired {
                session.reset_if_idle();
            }
            deadlines = timer.deadlines.lock().unwrap();
            continue;
        }
        deadlines = match deadlines.values().map(|&(deadline, _)| deadline).chain(retry).min() {
            Some(next) => {
                timer.changed.wait_timeout(deadlines, next.saturating_duration_since(now)).unwrap().0
            }
            None => timer.changed.wait(deadlines).unwrap(),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_frames_cannot_start_or_renew_expensive_rendering() {
        let mut state = ExpensiveRendering::default();
        state.set_enabled(true);
        let now = Instant::now();
        assert!(!state.report(SessionTag::HWUI, now));
        assert!(!state.report(SessionTag::SURFACEFLINGER, now + Duration::from_millis(8)));
        assert!(!state.report(SessionTag::APP, now + Duration::from_millis(16)));
        assert_eq!(state.renewals, 0);
        assert!(state.report(SessionTag::SURFACEFLINGER, now + Duration::from_millis(24)));
        assert_eq!(state.renewals, 1);
    }

    #[test]
    fn only_consecutive_compositor_frames_renew_a_lease() {
        let mut state = ExpensiveRendering::default();
        let now = Instant::now();
        assert!(!state.report(SessionTag::SURFACEFLINGER, now));
        state.set_enabled(true);
        assert!(!state.report(SessionTag::SURFACEFLINGER, now));
        assert!(!state.report(SessionTag::SURFACEFLINGER, now + EXPENSIVE_STREAM_GAP));
        assert!(state.report(SessionTag::SURFACEFLINGER, now + EXPENSIVE_STREAM_GAP * 3 / 2));
        state.set_enabled(false);
        assert!(!state.report(SessionTag::SURFACEFLINGER, now + EXPENSIVE_STREAM_GAP * 3 / 2));
        state.set_enabled(true);
        assert!(!state.report(SessionTag::SURFACEFLINGER, now + EXPENSIVE_STREAM_GAP * 3 / 2));
        assert_eq!(state.renewals, 1);
    }
}
