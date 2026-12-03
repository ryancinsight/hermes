use crate::numa::binding::NumaBinding;
use core::alloc::Layout;

/// Trait representing a NUMA-aware memory allocator.
pub trait NumaAllocator: Send + Sync {
    /// Allocate memory on a specific NUMA node.
    ///
    /// # Safety
    /// - `layout` must have non-zero size.
    unsafe fn alloc_on_node(&self, layout: Layout, node: u32) -> *mut u8;

    /// Deallocate memory previously allocated by this allocator.
    ///
    /// # Safety
    /// - `ptr` must have been allocated by this allocator with `layout` on `node`.
    unsafe fn dealloc_on_node(&self, ptr: *mut u8, layout: Layout, node: u32);

    /// Reallocate memory previously allocated by this allocator on a specific NUMA node.
    ///
    /// Preserves the first `min(layout.size(), new_layout.size())` bytes. A null
    /// return leaves the original allocation owned by the caller.
    ///
    /// # Safety
    /// - `ptr` must have been allocated by this allocator with `layout` on `node`.
    /// - `new_layout` must have non-zero size.
    unsafe fn realloc_on_node(
        &self,
        ptr: *mut u8,
        layout: Layout,
        new_layout: Layout,
        node: u32,
    ) -> *mut u8 {
        realloc_with_copy(self, ptr, layout, new_layout, node)
    }
}

/// Resize by replacement when the allocator cannot reuse the old layout.
/// The caller upholds the `NumaAllocator::realloc_on_node` safety contract.
unsafe fn realloc_with_copy<A: NumaAllocator + ?Sized>(
    allocator: &A,
    ptr: *mut u8,
    layout: Layout,
    new_layout: Layout,
    node: u32,
) -> *mut u8 {
    // SAFETY: the caller supplies a valid original allocation and nonzero new
    // layout. On success the allocator provides distinct storage for the copy.
    unsafe {
        let new_ptr = allocator.alloc_on_node(new_layout, node);
        if !new_ptr.is_null() {
            let copy_size = core::cmp::min(layout.size(), new_layout.size());
            core::ptr::copy_nonoverlapping(ptr, new_ptr, copy_size);
            allocator.dealloc_on_node(ptr, layout, node);
        }
        new_ptr
    }
}

/// NUMA-associated allocator backed by Mnemosyne when `mnemosyne-memory` is enabled.
pub struct MnemosyneNumaAllocator;

impl NumaAllocator for MnemosyneNumaAllocator {
    unsafe fn alloc_on_node(&self, layout: Layout, node: u32) -> *mut u8 {
        let _binding = NumaBinding::bind(node);
        #[cfg(feature = "mnemosyne-memory")]
        {
            unsafe { core::alloc::GlobalAlloc::alloc(&mnemosyne::Mnemosyne, layout) }
        }
        #[cfg(not(feature = "mnemosyne-memory"))]
        {
            alloc::alloc::alloc(layout)
        }
    }

    unsafe fn dealloc_on_node(&self, ptr: *mut u8, layout: Layout, _node: u32) {
        super::locality::bump_alloc_generation();
        #[cfg(feature = "mnemosyne-memory")]
        {
            // No NUMA binding: Mnemosyne routes a free by the pointer's owning
            // segment, not the calling thread's node, so binding here only adds
            // an affinity round-trip with no placement effect.
            unsafe {
                core::alloc::GlobalAlloc::dealloc(&mnemosyne::Mnemosyne, ptr, layout);
            }
        }
        #[cfg(not(feature = "mnemosyne-memory"))]
        {
            alloc::alloc::dealloc(ptr, layout);
        }
    }

    unsafe fn realloc_on_node(
        &self,
        ptr: *mut u8,
        layout: Layout,
        new_layout: Layout,
        node: u32,
    ) -> *mut u8 {
        if layout.align() != new_layout.align() {
            // SAFETY: this method has the same contract as the copy helper.
            return unsafe { realloc_with_copy(self, ptr, layout, new_layout, node) };
        }

        let _binding = NumaBinding::bind(node);
        #[cfg(feature = "mnemosyne-memory")]
        // SAFETY: the caller owns `ptr` for `layout`; the new alignment
        // matches and the caller guarantees a nonzero size.
        let new_ptr = unsafe {
            core::alloc::GlobalAlloc::realloc(&mnemosyne::Mnemosyne, ptr, layout, new_layout.size())
        };
        #[cfg(not(feature = "mnemosyne-memory"))]
        // SAFETY: the original pointer came from the global allocator; the
        // caller supplies its layout and a nonzero new size at equal alignment.
        let new_ptr = unsafe { alloc::alloc::realloc(ptr, layout, new_layout.size()) };

        if !new_ptr.is_null() && (new_ptr != ptr || new_layout.size() < layout.size()) {
            // A moved block or released tail can invalidate cached residency.
            super::locality::bump_alloc_generation();
        }
        new_ptr
    }
}
