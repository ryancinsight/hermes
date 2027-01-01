//! Cross-crate check using the public backend without a reverse Core dependency.
use hermes_simd::{Scalar, TensorView, Unaligned};
use tracing::info_span;

#[test]
fn scalar_view_borrows_only_the_logical_prefix() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let data = info_span!("arrange").in_scope(|| [3_i32, 5, 11, 17, 101]);
    let view = info_span!("act").in_scope(|| {
        TensorView::<_, 1>::new(&data, [4])
            .unwrap()
            .into_simd_view::<Scalar, Unaligned>()
            .unwrap()
    });
    info_span!("assert").in_scope(|| {
        assert!(core::ptr::eq(view.as_slice(), &raw const data[..4]));
        for (n, stride) in [(0, 1), (3, 2), (2, 0)] {
            let t = TensorView::<_, 1>::with_strides(&data, [n], [stride]).unwrap();
            assert!(t.into_simd_view::<Scalar, Unaligned>().is_none());
        }
    });
}
