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
/// This invalidates observations tagged with an older allocation epoch. Hermes
/// advances the epoch before deallocation and after a successful move or shrink.
/// Release/Acquire orders epoch publication; callers still synchronize allocation
/// lifetimes. External allocation reuse and OS page migration are not tracked.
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
/// With `std`, successful native observations also cover contained ranges on the
/// same node until the allocation generation changes. This is a heuristic, not
/// a guarantee against external allocation reuse or OS page migration.
/// Failed or unknown native checks are retried. Unsupported configurations retain
/// the legacy permissive result without caching any observation.
/// Empty ranges are accepted; null or overflowing nonempty ranges are rejected.
#[must_use]
pub fn verify_numa_locality(ptr: *const u8, size: usize, expected_node: u32) -> bool {
    if size == 0 {
        return true;
    }
    if ptr.is_null() || ptr.addr().checked_add(size).is_none() {
        return false;
    }
    if !cfg!(all(
        not(miri),
        any(windows, all(target_os = "linux", feature = "libnuma"))
    )) {
        return true;
    }

    #[cfg(feature = "std")]
    {
        verify_numa_locality_cached(
            ptr.addr(),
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
    if size == 0 {
        return true;
    }
    if ptr_start == 0 {
        return false;
    }
    let Some(ptr_end) = ptr_start.checked_add(size) else {
        return false;
    };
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

#[cfg(any(
    all(test, feature = "std"),
    all(not(miri), any(windows, all(target_os = "linux", feature = "libnuma")))
))]
fn page_span(start: usize, size: usize, page_size: usize) -> Option<(usize, usize)> {
    if page_size == 0 {
        return None;
    }
    if size == 0 {
        return Some((0, 0));
    }
    if start == 0 {
        return None;
    }
    let end = start.checked_add(size)?;
    let first = start / page_size;
    let last = (end - 1) / page_size;
    Some((first * page_size, last - first + 1))
}

#[cfg(any(
    all(test, feature = "std"),
    all(target_os = "linux", feature = "libnuma", not(miri))
))]
fn linux_page_local(status: i32, expected_node: u32) -> bool {
    u32::try_from(status) == Ok(expected_node)
}

#[cfg(any(all(test, feature = "std"), all(windows, not(miri))))]
fn windows_page_local(flags: usize, expected_node: u32) -> bool {
    flags & 1 != 0
        && flags & (1 << 31) == 0
        && ((flags >> 16) & 0x3f)
            == usize::try_from(expected_node).expect("invariant: u32 fits usize")
}

#[cfg(all(windows, not(miri)))]
fn verify_numa_locality_os(ptr: *const u8, size: usize, expected_node: u32) -> bool {
    use core::ffi::c_void;
    #[repr(C)]
    #[derive(Copy, Clone)]
    struct WorkingSetEntry {
        virtual_address: *mut c_void,
        virtual_attributes: usize,
    }
    // SYSTEM_INFO starts with a four-byte union (OEM ID or two WORDs).
    #[repr(C)]
    struct SystemInfo {
        processor: u32,
        page_size: u32,
        minimum_address: *mut c_void,
        maximum_address: *mut c_void,
        active_processor_mask: usize,
        number_of_processors: u32,
        processor_type: u32,
        allocation_granularity: u32,
        processor_level: u16,
        processor_revision: u16,
    }
    extern "system" {
        fn GetSystemInfo(info: *mut SystemInfo);
        fn GetNumaHighestNodeNumber(highest: *mut u32) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn K32QueryWorkingSetEx(process: *mut c_void, entries: *mut c_void, bytes: u32) -> i32;
    }
    const CHUNK_SIZE: usize = 64;
    let mut highest = 0;
    // SAFETY: the API writes one ULONG through a valid exclusive pointer.
    if unsafe { GetNumaHighestNodeNumber(&raw mut highest) } == 0 || highest > 63 {
        // Working-set node IDs have only six bits; do not certify ambiguous IDs.
        return false;
    }
    let mut info = core::mem::MaybeUninit::<SystemInfo>::uninit();
    // SAFETY: the repr(C) structure matches SYSTEM_INFO; the call fills it.
    unsafe { GetSystemInfo(info.as_mut_ptr()) };
    let page_size = usize::try_from(unsafe { info.assume_init() }.page_size)
        .expect("invariant: u32 fits usize");
    let Some((start_page, pages_count)) = page_span(ptr.addr(), size, page_size) else {
        return false;
    };
    let mut entries = [WorkingSetEntry {
        virtual_address: core::ptr::null_mut(),
        virtual_attributes: 0,
    }; CHUNK_SIZE];
    let mut checked = 0;
    while checked < pages_count {
        let chunk_len = core::cmp::min(pages_count - checked, CHUNK_SIZE);
        for (offset, entry) in entries[..chunk_len].iter_mut().enumerate() {
            entry.virtual_address = core::ptr::null_mut::<c_void>()
                .with_addr(start_page + (checked + offset) * page_size);
            entry.virtual_attributes = 0;
        }
        let bytes = u32::try_from(chunk_len * core::mem::size_of::<WorkingSetEntry>())
            .expect("invariant: chunk byte count fits u32");
        // SAFETY: the buffer contains chunk_len initialized ABI-compatible
        // entries. The OS queries their addresses without dereferencing them here.
        let result = unsafe {
            K32QueryWorkingSetEx(GetCurrentProcess(), entries.as_mut_ptr().cast(), bytes)
        };
        if result == 0
            || !entries[..chunk_len]
                .iter()
                .all(|entry| windows_page_local(entry.virtual_attributes, expected_node))
        {
            return false;
        }
        checked += chunk_len;
    }
    true
}

#[cfg(all(target_os = "linux", feature = "libnuma", not(miri)))]
fn verify_numa_locality_os(ptr: *const u8, size: usize, expected_node: u32) -> bool {
    use core::ffi::c_void;
    #[link(name = "numa")]
    extern "C" {
        fn move_pages(
            pid: i32,
            count: usize,
            pages: *const *mut c_void,
            nodes: *const i32,
            status: *mut i32,
            flags: i32,
        ) -> i32;
    }
    extern "C" {
        fn getpagesize() -> i32;
    }
    const CHUNK_SIZE: usize = 64;
    // SAFETY: getpagesize takes no arguments and has no caller preconditions.
    let Ok(page_size) = usize::try_from(unsafe { getpagesize() }) else {
        return false;
    };
    let Some((start_page, pages_count)) = page_span(ptr.addr(), size, page_size) else {
        return false;
    };
    let mut pages = [core::ptr::null_mut(); CHUNK_SIZE];
    let mut statuses = [-1i32; CHUNK_SIZE];
    let mut checked = 0;
    while checked < pages_count {
        let chunk_len = core::cmp::min(pages_count - checked, CHUNK_SIZE);
        for (offset, address) in pages[..chunk_len].iter_mut().enumerate() {
            *address = core::ptr::null_mut::<c_void>()
                .with_addr(start_page + (checked + offset) * page_size);
        }
        statuses[..chunk_len].fill(-1);
        // SAFETY: both buffers cover chunk_len entries; a null nodes pointer
        // requests observation only, with no page migration.
        let result = unsafe {
            move_pages(
                0,
                chunk_len,
                pages.as_ptr(),
                core::ptr::null(),
                statuses.as_mut_ptr(),
                0,
            )
        };
        if result != 0
            || !statuses[..chunk_len]
                .iter()
                .all(|&status| linux_page_local(status, expected_node))
        {
            return false;
        }
        checked += chunk_len;
    }
    true
}

#[cfg(not(all(not(miri), any(windows, all(target_os = "linux", feature = "libnuma")))))]
fn verify_numa_locality_os(_ptr: *const u8, _size: usize, _expected_node: u32) -> bool {
    false
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::{linux_page_local, page_span, verify_numa_locality_cached, windows_page_local};

    #[test]
    fn native_status_must_report_local_residency() {
        for status in [-1, -2, -14, 1] {
            assert!(!linux_page_local(status, 0));
        }
        assert!(linux_page_local(0, 0));
        assert!(!windows_page_local(0, 0));
        assert!(!windows_page_local((1 << 31) | 1, 0));
        assert!(!windows_page_local(1 << 16, 1));
        assert!(!windows_page_local((1 << 16) | 1, 0));
        assert!(windows_page_local((1 << 16) | 1, 1));
    }

    #[test]
    fn page_spans_are_checked_and_use_native_granularity() {
        for page in [4096, 16384, 65536] {
            assert_eq!(page_span(page + 1, page - 1, page), Some((page, 1)));
            assert_eq!(page_span(page + 1, page, page), Some((page, 2)));
            assert_eq!(page_span(page, page * 65, page), Some((page, 65)));
            assert_eq!(page_span(usize::MAX - 7, 16, page), None);
        }
        assert_eq!(page_span(0, 0, 4096), Some((0, 0)));
        assert_eq!(page_span(0, 1, 4096), None);
    }

    #[test]
    fn invalid_and_empty_ranges_never_probe() {
        assert!(verify_numa_locality_cached(0, 0, 0, 0, || panic!("empty")));
        assert!(!verify_numa_locality_cached(0, 1, 0, 0, || panic!("null")));
        assert!(!verify_numa_locality_cached(
            usize::MAX - 7,
            16,
            0,
            0,
            || panic!("overflow")
        ));
    }

    #[test]
    fn resize_epoch_and_extent_bound_cached_evidence() {
        let start = 0x1000;
        let page = 0x1000;
        assert!(verify_numa_locality_cached(start, page, 0, 10, || true));
        assert!(!verify_numa_locality_cached(start, page * 2, 0, 10, || {
            false
        }));
        assert!(verify_numa_locality_cached(start, page * 2, 0, 10, || true));
        assert!(!verify_numa_locality_cached(
            start + page,
            page,
            0,
            11,
            || false
        ));
    }

    #[test]
    fn reentrant_probe_and_generation_change_are_safe() {
        assert!(verify_numa_locality_cached(0x1000, 0x1000, 0, 10, || {
            verify_numa_locality_cached(0x2000, 0x1000, 0, 11, || true)
        }));
        assert!(!verify_numa_locality_cached(0x1000, 0x1000, 0, 11, || {
            false
        }));
    }

    #[test]
    #[cfg(not(all(not(miri), any(windows, all(target_os = "linux", feature = "libnuma")))))]
    fn unsupported_fallback_does_not_cache() {
        let data = [0_u8; 8];
        assert!(super::verify_numa_locality(data.as_ptr(), data.len(), 0));
        assert!(super::LOCALITY_CACHE
            .with(|cache| { cache.borrow().entries.iter().all(Option::is_none) }));
    }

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
