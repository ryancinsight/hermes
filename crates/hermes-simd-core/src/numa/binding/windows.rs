//! Windows NUMA group selection and restoration using Themis affinity.

use super::NumaBindingCoverage;
use crate::numa::affinity;
use std::thread::{self, ThreadId};
use themis::{
    bind_current_thread_to, CpuTopology, ProcessorAffinityGroups, ProcessorGroupAffinity,
    ThreadAffinity,
};

pub(super) struct NodeAffinity {
    previous: ThreadAffinity,
    owner: ThreadId,
}

impl Drop for NodeAffinity {
    fn drop(&mut self) {
        // Keep the public guard's auto traits. Affinity can only be restored
        // on the original thread, so never modify a different thread on drop.
        if thread::current().id() == self.owner {
            let _ = affinity::restore(&self.previous);
        }
    }
}

pub(super) fn bind_node(node: u32) -> Option<(NodeAffinity, NumaBindingCoverage)> {
    let topology = CpuTopology::detect()?;
    let node = topology
        .numa_nodes()
        .iter()
        .find(|candidate| candidate.id.get() == node)?;
    bind_processors(&node.processors)
}

fn bind_processors(processors: &[u32]) -> Option<(NodeAffinity, NumaBindingCoverage)> {
    let node_processors = u32::try_from(processors.len()).ok()?;
    let (selection, node_groups) = select_group(processors)?;
    let requested = ThreadAffinity::from_group(selection);
    let change = bind_current_thread_to(&requested).ok()?;
    let coverage = coverage(
        selection.group(),
        change.effective().len(),
        node_processors,
        node_groups,
    );
    let previous = NodeAffinity {
        previous: change.previous().clone(),
        owner: thread::current().id(),
    };
    Some((previous, coverage))
}

// Themis resolves ties to the lowest group. Refuse an unrepresentable
// processor instead of claiming coverage for a truncated topology node.
fn select_group(processors: &[u32]) -> Option<(ProcessorGroupAffinity, u32)> {
    let affinities = ProcessorAffinityGroups::from_processors(processors.iter().copied());
    if !affinities.is_complete() {
        return None;
    }
    let groups = u32::try_from(affinities.groups().len()).ok()?;
    Some((affinities.largest_group()?, groups))
}

fn coverage(
    bound_group: u16,
    bound_processors: u32,
    node_processors: u32,
    node_groups: u32,
) -> NumaBindingCoverage {
    if node_groups == 1 && bound_processors == node_processors {
        NumaBindingCoverage::Complete
    } else {
        NumaBindingCoverage::Partial {
            bound_group,
            bound_processors,
            node_processors,
            node_groups,
        }
    }
}

#[cfg(all(test, not(miri)))]
mod binding_tests {
    use super::{bind_node, bind_processors, coverage, select_group, NumaBindingCoverage};
    use crate::numa::NumaBinding;
    use themis::{current_thread_affinity, ThreadAffinity};

    /// The defect this module exists to prevent, in its pure form.
    ///
    /// `GetNumaNodeProcessorMask` returns one group-0 mask, so a node whose
    /// processors live in group 1 came back either empty or wrong. The topology
    /// flattens as `group * 64 + number`, so ids 64..=66 are group 1 — a group
    /// the legacy query had no way to name.
    #[test]
    fn multi_group_node_selects_the_group_the_legacy_query_could_not_name() {
        let processors = [0u32, 1, 64, 65, 66];

        let (selection, groups) = select_group(&processors).expect("a non-empty node selects");

        assert_eq!(selection.group(), 1);
        assert_eq!(selection.mask(), 0b111);
        assert_eq!(groups, 2);
    }

    #[test]
    fn single_group_node_selects_every_processor() {
        let (selection, groups) = select_group(&[0u32, 1, 2, 3]).expect("a non-empty node selects");

        assert_eq!(selection.group(), 0);
        assert_eq!(selection.mask(), 0b1111);
        assert_eq!(groups, 1);
    }

    #[test]
    fn group_selection_is_deterministic_under_ties() {
        // Equal populations in groups 2 and 5; the lowest group wins, whichever
        // order the topology listed them in.
        let ascending = select_group(&[128u32, 129, 320, 321]).expect("selects");
        let descending = select_group(&[321u32, 320, 129, 128]).expect("selects");

        assert_eq!(ascending, descending);
        assert_eq!(ascending.0.group(), 2);
        assert_eq!(ascending.0.mask(), 0b11);
        assert_eq!(ascending.1, 2);
    }

    #[test]
    fn empty_node_selects_nothing() {
        assert_eq!(select_group(&[]), None);
    }

    #[test]
    fn unrepresentable_node_processor_rejects_the_whole_selection() {
        assert_eq!(select_group(&[0, u32::MAX]), None);
    }

    /// End-to-end against the live host: the mask the guard applies is the one
    /// the topology reports, and the previous affinity is restored.
    #[test]
    fn node_binding_matches_the_topology_table_and_restores() {
        let topology = themis::CpuTopology::detect().expect("Windows reports a CPU topology");
        let current = themis::try_current_numa_node().expect("the current node is queryable");
        let numa_node = topology
            .numa_nodes()
            .iter()
            .find(|candidate| candidate.id == current)
            .expect("the current node appears in the topology table");
        let (selection, node_groups) =
            select_group(&numa_node.processors).expect("a live node reports processors");
        let group = selection.group();
        let node_processors =
            u32::try_from(numa_node.processors.len()).expect("a node's processor count fits u32");
        let expected = ThreadAffinity::from_processors(
            numa_node
                .processors
                .iter()
                .copied()
                .filter(|id| *id / 64 == u32::from(group)),
        )
        .unwrap();
        let before = current_thread_affinity().expect("current affinity is queryable");
        let (previous, coverage) =
            bind_node(current.get()).expect("the current node must be bindable");
        let bound = current_thread_affinity().expect("bound affinity is queryable");

        assert_eq!(bound, expected);
        let expected_coverage = if node_groups == 1 && bound.len() == node_processors {
            NumaBindingCoverage::Complete
        } else {
            NumaBindingCoverage::Partial {
                bound_group: group,
                bound_processors: bound.len(),
                node_processors,
                node_groups,
            }
        };
        assert_eq!(coverage, expected_coverage);
        drop(previous);
        assert_eq!(current_thread_affinity(), Ok(before));
    }

    #[test]
    fn dropping_the_guard_restores_the_previous_affinity() {
        let before = current_thread_affinity().expect("current affinity is queryable");
        let Some(processor) = before.processors().next() else {
            return;
        };
        let (previous, coverage) = bind_processors(&[processor]).expect("a live processor binds");
        let exact = ThreadAffinity::from_processors([processor]).unwrap();
        assert_eq!(current_thread_affinity(), Ok(exact));

        drop(NumaBinding {
            _affinity: Some(previous),
            coverage,
        });

        assert_eq!(current_thread_affinity(), Ok(before));
    }

    #[test]
    fn themis_refusal_leaves_affinity_untouched() {
        let before = current_thread_affinity().expect("current affinity is queryable");
        let absent_group_processor = u32::from(u16::MAX) * 64;
        assert!(bind_processors(&[absent_group_processor]).is_none());
        assert_eq!(current_thread_affinity(), Ok(before));
    }

    /// The coverage rule, pinned with inputs this host cannot produce: the
    /// live test derives its expectation from the same formula, so on a
    /// single-group, all-active host a rule that always answered `Complete`
    /// would pass it.
    #[test]
    fn coverage_is_complete_only_for_a_whole_single_group_node() {
        assert_eq!(coverage(0, 4, 4, 1), NumaBindingCoverage::Complete);
        assert_eq!(
            coverage(1, 3, 5, 2),
            NumaBindingCoverage::Partial {
                bound_group: 1,
                bound_processors: 3,
                node_processors: 5,
                node_groups: 2,
            },
            "a node spanning two groups is never Complete"
        );
        assert_eq!(
            coverage(0, 3, 4, 1),
            NumaBindingCoverage::Partial {
                bound_group: 0,
                bound_processors: 3,
                node_processors: 4,
                node_groups: 1,
            },
            "an inactive processor in a single-group node is a shortfall"
        );
    }

    #[test]
    fn binding_the_current_node_changes_no_affinity() {
        let current = themis::try_current_numa_node().expect("the current node is queryable");
        let before = current_thread_affinity().expect("current affinity is queryable");

        let binding = NumaBinding::bind(current.get());

        assert_eq!(binding.coverage(), NumaBindingCoverage::Unbound);
        assert_eq!(
            current_thread_affinity().expect("affinity is queryable"),
            before,
            "an already-local thread must not be re-confined"
        );
    }

    #[test]
    fn absent_node_leaves_affinity_untouched() {
        let before = current_thread_affinity().expect("current affinity is queryable");

        let binding = NumaBinding::bind(u32::MAX);

        assert_eq!(binding.coverage(), NumaBindingCoverage::Unbound);
        assert_eq!(
            current_thread_affinity().expect("affinity is queryable"),
            before,
            "a node the topology does not report must not change affinity"
        );
    }
}
