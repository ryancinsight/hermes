/// Returns the index of the NUMA node the current thread is executing on.
///
/// Delegates to the themis topology SSOT. `None` means the platform did not
/// report a node — never a fabricated node 0.
#[must_use]
pub fn current_numa_node() -> Option<u32> {
    themis::try_current_numa_node().map(themis::NumaNodeId::get)
}

/// Refreshes and returns the current NUMA node index for the executing thread.
#[must_use]
pub fn refresh_numa_node() -> Option<u32> {
    current_numa_node()
}

#[cfg(feature = "std")]
#[derive(Copy, Clone)]
struct CacheEntry {
    ptr_start: usize,
    ptr_end: usize,
    node: u32,
    generation: u64,
}

#[cfg(feature = "std")]
struct LocalityCache {
    entries: [Option<CacheEntry>; 16],
    next_idx: usize,
}

#[cfg(feature = "std")]
impl LocalityCache {
    const fn new() -> Self {
        Self {
            entries: [None; 16],
            next_idx: 0,
        }
    }
}

#[cfg(feature = "std")]
thread_local! {
    #[cfg_attr(
        all(windows, target_env = "gnu"),
        expect(
            clippy::missing_const_for_thread_local,
            reason = "clippy 1.97 false positive on the windows-gnu thread_local expansion: the initializer is already a const block"
        )
    )]
    static LOCALITY_CACHE: core::cell::RefCell<LocalityCache> = const {
        core::cell::RefCell::new(LocalityCache::new())
    };
}

#[cfg(feature = "std")]
#[repr(align(64))]
struct CacheAlignedAtomicU64(core::sync::atomic::AtomicU64);

#[cfg(feature = "std")]
static ALLOC_GENERATION: CacheAlignedAtomicU64 =
    CacheAlignedAtomicU64(core::sync::atomic::AtomicU64::new(0));

/// Bump the global allocation generation counter.
///
/// This invalidates thread-local locality cache entries, preventing stale cache hits
/// when virtual memory addresses are deallocated and subsequently reallocated.
///
/// `Release` publishes the dealloc that precedes the bump; the paired `Acquire`
/// load in [`get_alloc_generation`] establishes the happens-before required for a
/// reader to never trust a cache entry tagged with a superseded generation.
#[inline]
pub fn bump_alloc_generation() {
    #[cfg(feature = "std")]
    ALLOC_GENERATION
        .0
        .fetch_add(1, core::sync::atomic::Ordering::Release);
}

/// Returns the current global allocation generation counter.
#[inline]
#[must_use]
pub fn get_alloc_generation() -> u64 {
    #[cfg(feature = "std")]
    {
        ALLOC_GENERATION
            .0
            .load(core::sync::atomic::Ordering::Acquire)
    }
    #[cfg(not(feature = "std"))]
    {
        0
    }
}

/// Verify if the physical memory backing a pointer range is resident on a specific node.
///
/// With `std`, successful checks also cover contained ranges on the same node
/// until the allocation generation changes. Failed checks are retried.
#[must_use]
pub fn verify_numa_locality(ptr: *const u8, size: usize, expected_node: u32) -> bool {
    #[cfg(feature = "std")]
    {
        verify_numa_locality_cached(
            ptr as usize,
            size,
            expected_node,
            get_alloc_generation(),
            || verify_numa_locality_os(ptr, size, expected_node),
        )
    }

    #[cfg(not(feature = "std"))]
    {
        verify_numa_locality_os(ptr, size, expected_node)
    }
}

#[cfg(feature = "std")]
fn verify_numa_locality_cached(
    ptr_start: usize,
    size: usize,
    expected_node: u32,
    generation: u64,
    probe: impl FnOnce() -> bool,
) -> bool {
    let ptr_end = ptr_start.saturating_add(size);
    let cached = LOCALITY_CACHE.with(|cache| {
        cache.borrow().entries.iter().flatten().any(|entry| {
            entry.node == expected_node
                && entry.generation == generation
                && ptr_start >= entry.ptr_start
                && ptr_end <= entry.ptr_end
        })
    });

    if cached {
        return true;
    }

    // A failed probe can cover a mixture of local and remote pages.
    if !probe() {
        return false;
    }

    // Keep the generation captured before the probe so a concurrent invalidation
    // makes this entry stale on the next lookup.
    LOCALITY_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let idx = cache.next_idx;
        cache.entries[idx] = Some(CacheEntry {
            ptr_start,
            ptr_end,
            node: expected_node,
            generation,
        });
        cache.next_idx = (idx + 1) % cache.entries.len();
    });

    true
}

#[expect(
    clippy::too_many_lines,
    reason = "The cfg-exclusive Windows and Linux FFI paths share one page-query contract boundary"
)]
fn verify_numa_locality_os(ptr: *const u8, size: usize, expected_node: u32) -> bool {
    #[cfg(target_os = "windows")]
    unsafe {
        use core::ffi::c_void;
        #[repr(C)]
        #[derive(Copy, Clone)]
        struct PsapiWorkingSetExInformation {
            virtual_address: *mut c_void,
            virtual_attributes: usize,
        }
        extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn K32QueryWorkingSetEx(hProcess: *mut c_void, pv: *mut c_void, cb: u32) -> i32;
        }
        const CHUNK_SIZE: usize = 64;
        let page_size = 4096;
        let start_page = (ptr as usize) & !(page_size - 1);
        let end_page = ((ptr as usize) + size + page_size - 1) & !(page_size - 1);
        let pages_count = (end_page - start_page) / page_size;
        if pages_count == 0 {
            return true;
        }

        let mut info_arr = [PsapiWorkingSetExInformation {
            virtual_address: core::ptr::null_mut(),
            virtual_attributes: 0,
        }; CHUNK_SIZE];

        let mut checked = 0;
        while checked < pages_count {
            let chunk_len = core::cmp::min(pages_count - checked, CHUNK_SIZE);
            for i in 0..chunk_len {
                info_arr[i].virtual_address =
                    (start_page + (checked + i) * page_size) as *mut c_void;
                info_arr[i].virtual_attributes = 0;
            }
            let cb = (chunk_len * core::mem::size_of::<PsapiWorkingSetExInformation>()) as u32;
            let res = K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info_arr.as_mut_ptr().cast::<c_void>(),
                cb,
            );
            if res != 0 {
                for i in 0..chunk_len {
                    let flags = info_arr[i].virtual_attributes;
                    let valid = (flags & 1) != 0;
                    if valid {
                        let node = (flags >> 16) & 0x3F;
                        if node as u32 != expected_node {
                            return false;
                        }
                    }
                }
            } else {
                return false;
            }
            checked += chunk_len;
        }
        true
    }

    #[cfg(all(target_os = "linux", feature = "libnuma"))]
    unsafe {
        #[link(name = "numa")]
        extern "C" {
            fn move_pages(
                pid: i32,
                count: usize,
                pages: *const *mut core::ffi::c_void,
                nodes: *const i32,
                status: *mut i32,
                flags: i32,
            ) -> i32;
        }
        const CHUNK_SIZE: usize = 64;
        let page_size = 4096;
        let start_page = (ptr as usize) & !(page_size - 1);
        let end_page = ((ptr as usize) + size + page_size - 1) & !(page_size - 1);
        let pages_count = (end_page - start_page) / page_size;
        if pages_count == 0 {
            return true;
        }

        let mut pages_arr = [core::ptr::null_mut(); CHUNK_SIZE];
        let mut status_arr = [0i32; CHUNK_SIZE];

        let mut checked = 0;
        while checked < pages_count {
            let chunk_len = core::cmp::min(pages_count - checked, CHUNK_SIZE);
            for i in 0..chunk_len {
                pages_arr[i] = (start_page + (checked + i) * page_size) as *mut core::ffi::c_void;
            }
            let res = move_pages(
                0,
                chunk_len,
                pages_arr.as_ptr(),
                core::ptr::null(),
                status_arr.as_mut_ptr(),
                0,
            );
            if res >= 0 {
                for i in 0..chunk_len {
                    let node = status_arr[i];
                    if node >= 0 && node as u32 != expected_node {
                        return false;
                    }
                }
            } else {
                return false;
            }
            checked += chunk_len;
        }
        return true;
    }

    #[cfg(all(target_os = "linux", not(feature = "libnuma")))]
    {
        let _ = ptr;
        let _ = size;
        let _ = expected_node;
        true
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = ptr;
        let _ = size;
        let _ = expected_node;
        true
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::verify_numa_locality_cached;

    #[test]
    fn failed_check_does_not_cover_a_local_subrange() {
        let start = 0x1000;
        let page_size = 0x1000;
        let node = 0;
        let generation = 0;

        assert!(!verify_numa_locality_cached(
            start,
            2 * page_size,
            node,
            generation,
            || false
        ));
        assert!(verify_numa_locality_cached(
            start + page_size,
            page_size,
            node,
            generation,
            || true
        ));
    }

    #[test]
    fn failed_check_can_be_retried() {
        let start = 0x1000;
        let size = 0x1000;
        let node = 0;
        let generation = 0;

        assert!(!verify_numa_locality_cached(
            start,
            size,
            node,
            generation,
            || false
        ));
        assert!(verify_numa_locality_cached(
            start,
            size,
            node,
            generation,
            || true
        ));
    }

    #[test]
    fn successful_check_covers_only_contained_ranges_on_the_same_node_and_generation() {
        let start = 0x1000;
        let page_size = 0x1000;
        let node = 0;
        let generation = 0;

        assert!(verify_numa_locality_cached(
            start,
            2 * page_size,
            node,
            generation,
            || true
        ));
        assert!(verify_numa_locality_cached(
            start + page_size,
            page_size,
            node,
            generation,
            || { panic!("a verified subrange should use the cache") }
        ));
        assert!(!verify_numa_locality_cached(
            start,
            3 * page_size,
            node,
            generation,
            || false
        ));
        assert!(!verify_numa_locality_cached(
            start,
            page_size,
            node + 1,
            generation,
            || false
        ));
        assert!(!verify_numa_locality_cached(
            start,
            page_size,
            node,
            generation + 1,
            || false
        ));
    }
}
