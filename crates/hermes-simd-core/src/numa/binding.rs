use crate::numa::locality::current_numa_node;

/// How completely a [`NumaBinding`] guard expresses its node's processor set.
///
/// Node membership is a topology fact; confining a thread to it is a platform
/// mechanism, and the two do not always have the same reach. Windows binds one
/// processor group per call, so a node whose processors span several groups
/// cannot be expressed whole. This type reports that shortfall instead of
/// letting the guard look complete.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum NumaBindingCoverage {
    /// The guard changed no affinity.
    ///
    /// Either the thread already ran on the requested node, the node is absent
    /// from the topology, or the target has no NUMA affinity backend.
    Unbound,
    /// The thread is confined to exactly the processors reported for the node.
    Complete,
    /// The thread is confined to a proper subset of the node's processors.
    ///
    /// On Windows a single affinity call names one processor
    /// group, so a node spanning several groups binds to the group holding the
    /// largest share of it. The thread stays on the node; it is confined more
    /// tightly than the node's full processor set.
    Partial {
        /// Processor group the thread was confined to.
        bound_group: u16,
        /// Processors of the node the thread was confined to.
        bound_processors: u32,
        /// Processors the topology reports for the node.
        node_processors: u32,
        /// Processor groups the node's processors span.
        node_groups: u32,
    },
}

/// RAII scope guard that binds the current thread to a specific NUMA node.
///
/// The node's processor set comes from the topology dependency
/// ([`themis`](https://docs.rs/themis-topology)), which is the single source of
/// truth for which processors belong to a node. On Windows Themis also owns
/// applying and reading back the mask. Drop the guard on the calling thread
/// to restore its previous affinity.
pub struct NumaBinding {
    #[cfg(all(target_os = "linux", feature = "libnuma"))]
    old_mask: *mut core::ffi::c_void,
    #[cfg(all(target_os = "windows", feature = "std", not(miri)))]
    _affinity: Option<windows::NodeAffinity>,
    coverage: NumaBindingCoverage,
}

impl NumaBinding {
    /// Bind the current thread to the specified NUMA node.
    ///
    /// Binding is best-effort: a node the topology does not report, or a
    /// platform without a NUMA affinity backend, leaves affinity untouched.
    /// Inspect [`NumaBinding::coverage`] to distinguish a complete binding from
    /// a partial one or from no binding at all — the guard never reports
    /// success it did not achieve.
    #[must_use]
    pub fn bind(node: u32) -> Self {
        if current_numa_node() == Some(node) {
            return Self::unbound();
        }

        #[cfg(all(target_os = "linux", feature = "libnuma"))]
        {
            #[link(name = "numa")]
            extern "C" {
                fn numa_allocate_nodemask() -> *mut core::ffi::c_void;
                fn numa_bitmask_setbit(mask: *mut core::ffi::c_void, bit: u32);
                fn numa_bind(mask: *mut core::ffi::c_void);
                fn numa_get_run_node_mask() -> *mut core::ffi::c_void;
                fn numa_bitmask_free(mask: *mut core::ffi::c_void);
            }
            unsafe {
                let old = numa_get_run_node_mask();
                let mask = numa_allocate_nodemask();
                if mask.is_null() {
                    return Self {
                        old_mask: old,
                        coverage: NumaBindingCoverage::Unbound,
                    };
                }
                numa_bitmask_setbit(mask, node);
                numa_bind(mask);
                numa_bitmask_free(mask);
                Self {
                    old_mask: old,
                    // `numa_bind` takes a node mask, so the whole node binds in
                    // one call; libnuma has no per-group shortfall.
                    coverage: NumaBindingCoverage::Complete,
                }
            }
        }
        #[cfg(all(target_os = "windows", feature = "std", not(miri)))]
        {
            match windows::bind_node(node) {
                Some((previous, coverage)) => Self {
                    _affinity: Some(previous),
                    coverage,
                },
                None => Self::unbound(),
            }
        }
        #[cfg(not(any(
            all(target_os = "linux", feature = "libnuma"),
            all(target_os = "windows", feature = "std", not(miri))
        )))]
        {
            let _ = node;
            Self::unbound()
        }
    }

    /// Report how completely this guard expresses its node's processor set.
    #[must_use]
    pub const fn coverage(&self) -> NumaBindingCoverage {
        self.coverage
    }

    /// A guard that changed no affinity and restores nothing on drop.
    const fn unbound() -> Self {
        Self {
            #[cfg(all(target_os = "linux", feature = "libnuma"))]
            old_mask: core::ptr::null_mut(),
            #[cfg(all(target_os = "windows", feature = "std", not(miri)))]
            _affinity: None,
            coverage: NumaBindingCoverage::Unbound,
        }
    }
}

#[cfg(all(target_os = "linux", feature = "libnuma"))]
impl Drop for NumaBinding {
    fn drop(&mut self) {
        if !self.old_mask.is_null() {
            #[link(name = "numa")]
            extern "C" {
                fn numa_bind(mask: *mut core::ffi::c_void);
                fn numa_bitmask_free(mask: *mut core::ffi::c_void);
            }
            unsafe {
                numa_bind(self.old_mask);
                numa_bitmask_free(self.old_mask);
            }
        }
    }
}

#[cfg(all(target_os = "windows", feature = "std", not(miri)))]
mod windows;
