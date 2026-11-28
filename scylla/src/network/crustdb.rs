// Added by CRustDB; licensed like the rest of this crate (MIT OR Apache-2.0).
//! Advisory CRustDB executor routing, independent of the physical Scylla pool.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};

use tokio::sync::Notify;

use crate::routing::{ShardCount, Sharder};

pub(super) const EXTENSION: &str = "CRUSTDB_SHARDING";
const EFFECTIVE_SHARDS: &str = "CRUSTDB_NR_SHARDS";

/// One host's advisory P/E snapshot and a wakeup for its existing pool refiller.
#[derive(Default)]
pub(super) struct Sharding {
    layout: AtomicU32,
    pub(super) changed: Notify,
}

impl Sharding {
    /// Negotiates version one only when SUPPORTED includes a valid physical/effective pair.
    pub(super) fn negotiate(
        &self,
        supported: &HashMap<String, Vec<String>>,
        physical: Option<ShardCount>,
    ) -> bool {
        let layout = supported
            .get(EXTENSION)
            .filter(|versions| versions.iter().any(|version| version == "1"))
            .and(physical)
            .and_then(|physical| {
                let effective = supported.get(EFFECTIVE_SHARDS)?.first()?.parse().ok()?;
                Self::encode(physical.get(), effective)
            });
        self.publish(layout.unwrap_or(0));
        layout.is_some()
    }

    /// Accepts an advisory wire hint without copying the response's existing payload owner.
    pub(super) fn observe(&self, hint: &[u8]) {
        let Ok([p0, p1, e0, e1]) = <&[u8; 4]>::try_from(hint) else {
            return;
        };
        if let Some(layout) = Self::encode(
            u16::from_be_bytes([*p0, *p1]),
            u16::from_be_bytes([*e0, *e1]),
        ) {
            self.publish(layout);
        }
    }

    /// Uses the latest E for tokens while retaining the current pool's physical bounds.
    pub(super) fn route(&self, physical: &Sharder) -> Sharder {
        let effective = (self.layout.load(Ordering::Acquire) & 0xffff) as u16;
        Sharder::new(
            ShardCount::new(effective.min(physical.nr_shards.get())).unwrap_or(physical.nr_shards),
            physical.msb_ignore,
        )
    }

    /// Tests whether a fresh SUPPORTED probe is needed for the physical pool.
    pub(super) fn needs_refresh(&self, physical: Option<&Sharder>) -> bool {
        let requested = (self.layout.load(Ordering::Acquire) >> 16) as u16;
        requested != 0 && Some(requested) != physical.map(|sharder| sharder.nr_shards.get())
    }

    /// Encodes the approved bounded topology; malformed hints leave usable routing intact.
    fn encode(physical: u16, effective: u16) -> Option<u32> {
        (physical > 0 && physical <= 96 && effective > 0 && effective <= physical)
            .then_some((u32::from(physical) << 16) | u32::from(effective))
    }

    /// Updates only changed snapshots and wakes the pool owner only when P changes.
    fn publish(&self, layout: u32) {
        let previous = self.layout.load(Ordering::Acquire);
        if previous != layout {
            self.layout.store(layout, Ordering::Release);
            if previous >> 16 != layout >> 16 {
                self.changed.notify_one();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Keeps physical bounds during E changes, invalid hints and out-of-order advisory updates.
    #[test]
    fn effective_routing_is_bounded_by_the_current_physical_pool() {
        let state = Sharding::default();
        let physical = Sharder::new(ShardCount::new(8).unwrap(), 12);
        assert_eq!(state.route(&physical), physical);
        state.observe(&[0, 8, 0, 3]);
        assert_eq!(state.route(&physical).nr_shards.get(), 3);
        assert!(!state.needs_refresh(Some(&physical)));
        state.observe(&[0, 12, 0, 10]);
        assert_eq!(state.route(&physical).nr_shards.get(), 8);
        assert!(state.needs_refresh(Some(&physical)));
        for invalid in [&[0, 0, 0, 0][..], &[0, 8, 0, 9], &[0, 97, 0, 3], &[0, 8, 3]] {
            state.observe(invalid);
            assert_eq!(state.route(&physical).nr_shards.get(), 8);
        }
        state.observe(&[0, 8, 0, 2]);
        assert_eq!(state.route(&physical).nr_shards.get(), 2);
        assert!(!state.needs_refresh(Some(&physical)));
    }

    /// Negotiates only advertised version one and leaves ordinary Scylla routing unchanged.
    #[test]
    fn negotiation_requires_supported_version_and_valid_counts() {
        let state = Sharding::default();
        let physical = ShardCount::new(8);
        let mut supported = HashMap::from([
            (EXTENSION.to_owned(), vec!["1".to_owned()]),
            (EFFECTIVE_SHARDS.to_owned(), vec!["3".to_owned()]),
        ]);
        assert!(state.negotiate(&supported, physical));
        let sharder = Sharder::new(physical.unwrap(), 12);
        assert_eq!(state.route(&sharder).nr_shards.get(), 3);
        supported.remove(EXTENSION);
        assert!(!state.negotiate(&supported, physical));
        assert_eq!(state.route(&sharder), sharder);
    }
}
