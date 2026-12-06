//! Count global allocations with the optional Mnemosyne route disabled.
#![cfg(not(feature = "mnemosyne-memory"))]

use hermes_simd::{Aligned, AlignedVec, Scalar, SimdCow};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

struct CountingAllocator;

thread_local! {
    static COUNT: Cell<Option<usize>> = const { Cell::new(None) };
}

fn record() {
    let _ = COUNT.try_with(|count| {
        if let Some(n) = count.get() {
            count.set(Some(n + 1));
        }
    });
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record();
        // SAFETY: forward the allocator caller's layout contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forward the allocator caller's pointer/layout contract.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record();
        // SAFETY: forward the allocator caller's pointer/layout contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record();
        // SAFETY: forward the allocator caller's layout contract.
        unsafe { System.alloc_zeroed(layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measured<T>(f: impl FnOnce() -> T) -> (T, usize) {
    COUNT.with(|count| count.set(Some(0)));
    let result = black_box(f());
    let count = COUNT.with(|count| count.replace(None).unwrap());
    (result, count)
}

#[test]
fn stable_l2_allocation_contract() {
    type Cow<'a> = SimdCow<'a, f32, Scalar, Aligned<64>>;
    let storage = AlignedVec::<f32, Aligned<64>>::from_slice(&[1e20; 257]);
    let cow = Cow::borrow_slice(storage.as_slice()).unwrap();
    assert_eq!(measured(|| cow.norm()).1, 0);
    assert_eq!(measured(|| cow.norm_sq()).1, 0);
    let (unit, count) = measured(|| cow.normalize());
    assert_eq!(count, 1);
    assert_eq!(unit.as_ref().len(), storage.len());
    assert_eq!(unit.as_ref().as_ptr().align_offset(64), 0);

    let zeros = AlignedVec::<f32, Aligned<64>>::from_slice(&[0.0; 33]);
    let zero = Cow::borrow_slice(zeros.as_slice()).unwrap();
    assert_eq!(measured(|| zero.normalize()).1, 1);
    let empty = Cow::borrow_slice(&storage.as_slice()[..0]).unwrap();
    assert_eq!(measured(|| empty.normalize()).1, 0);
}
