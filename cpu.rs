/*
 * SPDX-License-Identifier: Apache-2.0
 */

use std::collections::HashMap;
use std::time::{Duration, Instant};

const RETRY_DELAY: Duration = Duration::from_millis(20);
const MAX_RETRIES: u8 = 3;

#[derive(Clone, Copy)]
pub enum ApplyError {
    Gone,
    Retry,
    Rejected,
}

#[derive(Clone, Copy, Default)]
pub struct Counters {
    pub requested: u64,
    pub applied: u64,
    pub failed: u64,
    pub expired: u64,
}

#[derive(Default)]
struct ThreadFloor {
    owners: HashMap<u64, i32>,
    applied: i32,
    desired: i32,
    retry_at: Option<Instant>,
    retries: u8,
}

impl ThreadFloor {
    fn apply(
        &mut self,
        tid: i32,
        now: Instant,
        counts: &mut Counters,
        write: &mut impl FnMut(i32, i32) -> Result<(), ApplyError>,
    ) -> bool {
        self.retry_at = None;
        if self.applied != self.desired {
            match write(tid, self.desired) {
                Ok(()) => {
                    self.applied = self.desired;
                    counts.applied += 1;
                }
                Err(ApplyError::Gone) => {
                    counts.failed += 1;
                    return false;
                }
                Err(error) => {
                    counts.failed += 1;
                    if matches!(error, ApplyError::Retry) && self.retries < MAX_RETRIES {
                        self.retries += 1;
                        self.retry_at = Some(now + RETRY_DELAY);
                    }
                }
            }
        }
        !self.owners.is_empty() || self.retry_at.is_some()
    }
}

#[derive(Default)]
pub struct CpuFloorVotes {
    threads: HashMap<i32, ThreadFloor>,
    pub counts: Counters,
}

impl CpuFloorVotes {
    pub fn update(
        &mut self,
        tid: i32,
        owner: u64,
        floor: i32,
        now: Instant,
        write: &mut impl FnMut(i32, i32) -> Result<(), ApplyError>,
    ) -> bool {
        let thread = self.threads.entry(tid).or_default();
        if floor == 0 {
            thread.owners.remove(&owner);
        } else {
            thread.owners.insert(owner, floor);
        }
        let desired = thread.owners.values().copied().max().unwrap_or(0);
        if thread.desired == desired {
            if thread.owners.is_empty() && thread.retry_at.is_none() {
                self.threads.remove(&tid);
            }
            return false;
        }
        thread.desired = desired;
        thread.retries = 0;
        self.counts.requested += 1;
        if !thread.apply(tid, now, &mut self.counts, write) {
            self.threads.remove(&tid);
            return false;
        }
        thread.retry_at.is_some()
    }

    pub fn next_retry(&self) -> Option<Instant> {
        self.threads
            .values()
            .filter_map(|floor| floor.retry_at)
            .min()
    }

    pub fn retry(
        &mut self,
        now: Instant,
        mut write: impl FnMut(i32, i32) -> Result<(), ApplyError>,
    ) {
        self.threads.retain(|&tid, floor| {
            floor.retry_at.is_none_or(|retry| now < retry)
                || floor.apply(tid, now, &mut self.counts, &mut write)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strongest_active_vote_survives_other_sessions_leaving() {
        let mut votes = CpuFloorVotes::default();
        let now = Instant::now();
        let mut writes = Vec::new();
        let mut write = |tid, value| {
            writes.push((tid, value));
            Ok(())
        };
        votes.update(42, 1, 384, now, &mut write);
        votes.update(42, 2, 640, now, &mut write);
        votes.update(42, 3, 320, now, &mut write);
        votes.update(42, 3, 0, now, &mut write);
        votes.update(43, 3, 320, now, &mut write);
        votes.update(42, 2, 0, now, &mut write);
        votes.update(42, 1, 0, now, &mut write);
        assert_eq!(
            writes,
            [(42, 384), (42, 640), (43, 320), (42, 384), (42, 0)]
        );
        assert_eq!(votes.counts.applied, 5);
    }

    #[test]
    fn transient_failure_retries_without_a_new_frame() {
        let mut votes = CpuFloorVotes::default();
        let now = Instant::now();
        assert!(votes.update(42, 1, 384, now, &mut |_, _| Err(ApplyError::Retry)));
        assert_eq!(votes.threads[&42].applied, 0);
        votes.retry(now + RETRY_DELAY, |_, floor| {
            assert_eq!(floor, 384);
            Ok(())
        });
        assert_eq!(votes.threads[&42].applied, 384);
        assert_eq!(votes.counts.failed, 1);
        assert_eq!(votes.counts.applied, 1);
        assert_eq!(votes.next_retry(), None);
    }

    #[test]
    fn failed_release_remains_pending_after_its_session_leaves() {
        let mut votes = CpuFloorVotes::default();
        let now = Instant::now();
        votes.update(42, 1, 384, now, &mut |_, _| Ok(()));
        assert!(votes.update(42, 1, 0, now, &mut |_, _| Err(ApplyError::Retry)));
        votes.retry(now + RETRY_DELAY, |_, floor| {
            assert_eq!(floor, 0);
            Ok(())
        });
        assert!(votes.threads.is_empty());
    }

    #[test]
    fn release_cancels_an_unapplied_raise() {
        let mut votes = CpuFloorVotes::default();
        let now = Instant::now();
        votes.update(42, 1, 384, now, &mut |_, _| Err(ApplyError::Retry));
        votes.update(42, 1, 0, now, &mut |_, _| {
            panic!("an unapplied floor needs no reset")
        });
        assert_eq!(votes.next_retry(), None);
    }

    #[test]
    fn gone_or_rejected_writes_do_not_loop() {
        let mut votes = CpuFloorVotes::default();
        let now = Instant::now();
        assert!(!votes.update(42, 1, 384, now, &mut |_, _| Err(ApplyError::Gone)));
        assert!(votes.threads.is_empty());
        assert!(!votes.update(42, 1, 384, now, &mut |_, _| Err(ApplyError::Rejected)));
        assert_eq!(votes.threads[&42].applied, 0);
        assert_eq!(votes.next_retry(), None);
    }

    #[test]
    fn retry_budget_is_bounded() {
        let mut votes = CpuFloorVotes::default();
        let now = Instant::now();
        votes.update(42, 1, 384, now, &mut |_, _| Err(ApplyError::Retry));
        for attempt in 1..=MAX_RETRIES {
            votes.retry(now + RETRY_DELAY * u32::from(attempt), |_, _| {
                Err(ApplyError::Retry)
            });
        }
        assert_eq!(votes.counts.failed, 1 + u64::from(MAX_RETRIES));
        assert_eq!(votes.next_retry(), None);
    }
}
