use core::{fmt, marker::PhantomData};

/// Operating-system logical processor index.
///
/// On Windows, indices use the same stable flattening as Hermes' topology
/// dependency: `processor_group * 64 + processor_number`. Construction does
/// not query the host; [`ProcessorBinding::bind`] validates availability before
/// changing the calling thread's affinity.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct ProcessorIndex(u32);

impl ProcessorIndex {
    /// Construct an operating-system logical processor index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Return the underlying operating-system index.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Query the logical processor currently executing this thread.
    ///
    /// # Errors
    ///
    /// Returns [`ProcessorBindingError::UnsupportedPlatform`] when Hermes has
    /// no exact-processor backend for the target. Returns
    /// [`ProcessorBindingError::Platform`] if the provider cannot report an ID.
    pub fn current() -> Result<Self, ProcessorBindingError> {
        #[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
        {
            themis::current_processor()
                .map(Self::new)
                .ok_or(ProcessorBindingError::Platform {
                    operation: "query current processor",
                    code: 0,
                })
        }
        #[cfg(not(all(any(target_os = "windows", target_os = "linux"), not(miri))))]
        {
            Err(ProcessorBindingError::UnsupportedPlatform)
        }
    }
}

/// Failure to query, bind, or restore exact processor affinity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ProcessorBindingError {
    /// The target has no Hermes exact-processor backend.
    UnsupportedPlatform,
    /// The requested logical processor is not active on this host.
    ProcessorUnavailable {
        /// Rejected processor index.
        processor: ProcessorIndex,
    },
    /// An operating-system affinity operation failed.
    Platform {
        /// Platform operation that failed.
        operation: &'static str,
        /// Operating-system error code, or zero when the provider supplies none.
        code: u32,
    },
}

impl fmt::Display for ProcessorBindingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => {
                formatter.write_str("exact processor binding is unsupported on this target")
            }
            Self::ProcessorUnavailable { processor } => write!(
                formatter,
                "logical processor {} is not active on this host",
                processor.get()
            ),
            Self::Platform { operation, code } => write!(
                formatter,
                "processor-affinity operation {operation} failed with operating-system error {code}"
            ),
        }
    }
}

impl core::error::Error for ProcessorBindingError {}

/// Thread-bound guard for exact logical-processor affinity.
///
/// Construction binds the calling thread to one processor. Scope exit restores
/// the prior affinity reported by Themis. On Windows, a previously unbound
/// thread spanning multiple processor groups reports only its primary group. The guard is neither `Send` nor `Sync` because
/// moving it to another thread would restore affinity on the wrong thread.
/// Use [`Self::restore`] when restoration failure must be observed explicitly;
/// [`Drop`] is the panic-free unwind fallback.
///
/// ```compile_fail
/// use hermes_simd_core::{ProcessorBinding, ProcessorIndex};
///
/// let guard = ProcessorBinding::bind(ProcessorIndex::new(0)).unwrap();
/// std::thread::spawn(move || drop(guard));
/// ```
#[must_use = "dropping the guard immediately restores the previous affinity"]
pub struct ProcessorBinding {
    processor: ProcessorIndex,
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    previous: themis::ThreadAffinity,
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    active: bool,
    thread_bound: PhantomData<*mut ()>,
}

impl ProcessorBinding {
    /// Bind the calling thread to `processor`.
    ///
    /// Validation completes before the platform affinity mutation. An invalid
    /// processor therefore leaves the calling thread unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`ProcessorBindingError::ProcessorUnavailable`] for an inactive
    /// index, [`ProcessorBindingError::UnsupportedPlatform`] when the target
    /// has no backend, or [`ProcessorBindingError::Platform`] when the operating
    /// system rejects the query or bind operation.
    pub fn bind(processor: ProcessorIndex) -> Result<Self, ProcessorBindingError> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            use themis::{bind_current_thread_to, ThreadAffinity};

            let requested = ThreadAffinity::from_processors([processor.get()])
                .map_err(|error| binding_error(error, processor, "build processor affinity"))?;
            // Keep Linux requests inside the calling thread's allowed set,
            // including an enclosing guard's narrower mask.
            #[cfg(target_os = "linux")]
            {
                let allowed = themis::current_thread_affinity().map_err(|error| {
                    binding_error(error, processor, "query current thread affinity")
                })?;
                if !allowed.contains(processor.get()) {
                    return Err(ProcessorBindingError::ProcessorUnavailable { processor });
                }
            }

            let change = bind_current_thread_to(&requested)
                .map_err(|error| binding_error(error, processor, "bind current thread"))?;
            if change.effective() != &requested {
                affinity::restore(change.previous())
                    .map_err(|error| platform_error(error, "restore current thread"))?;
                return Err(ProcessorBindingError::ProcessorUnavailable { processor });
            }
            Ok(Self {
                processor,
                previous: change.previous().clone(),
                active: true,
                thread_bound: PhantomData,
            })
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = processor;
            Err(ProcessorBindingError::UnsupportedPlatform)
        }
    }

    /// Return the processor requested when the guard was constructed.
    #[must_use]
    pub const fn processor(&self) -> ProcessorIndex {
        self.processor
    }

    /// Restore the calling thread's prior affinity before scope exit.
    ///
    /// A successful call makes subsequent calls and [`Drop`] no-ops.
    ///
    /// # Errors
    ///
    /// Returns [`ProcessorBindingError::Platform`] when the platform rejects
    /// or narrows the saved affinity. The guard remains active so the caller may retry;
    /// [`Drop`] also makes one final panic-free restoration attempt.
    pub fn restore(&mut self) -> Result<(), ProcessorBindingError> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            if self.active {
                affinity::restore(&self.previous)
                    .map_err(|error| platform_error(error, "restore current thread"))?;
                self.active = false;
            }
            Ok(())
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            Err(ProcessorBindingError::UnsupportedPlatform)
        }
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
use super::affinity;

#[cfg(any(target_os = "windows", target_os = "linux"))]
impl Drop for ProcessorBinding {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn binding_error(
    error: themis::BindError,
    processor: ProcessorIndex,
    operation: &'static str,
) -> ProcessorBindingError {
    match error {
        themis::BindError::OutOfRange { .. } | themis::BindError::NoActiveProcessor => {
            ProcessorBindingError::ProcessorUnavailable { processor }
        }
        other => platform_error(other, operation),
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn platform_error(error: themis::BindError, operation: &'static str) -> ProcessorBindingError {
    match error {
        themis::BindError::Unsupported => ProcessorBindingError::UnsupportedPlatform,
        themis::BindError::Os { code } => ProcessorBindingError::Platform {
            operation,
            code: u32::from_ne_bytes(code.to_ne_bytes()),
        },
        _ => ProcessorBindingError::Platform { operation, code: 0 },
    }
}

#[cfg(all(test, any(target_os = "windows", target_os = "linux"), not(miri)))]
mod processor_tests {
    use super::{ProcessorBinding, ProcessorBindingError, ProcessorIndex};
    use themis::{current_thread_affinity, ThreadAffinity};

    #[test]
    fn exact_binding_reports_processor_and_restores_on_drop() {
        let before = current_thread_affinity().expect("current affinity is queryable");
        let processor = ProcessorIndex::current().expect("the platform reports the processor");
        {
            let binding = ProcessorBinding::bind(processor).expect("current processor is bindable");
            let expected = ThreadAffinity::from_processors([processor.get()]).unwrap();
            assert_eq!(binding.processor(), processor);
            std::thread::yield_now();
            assert_eq!(ProcessorIndex::current(), Ok(processor));
            assert_eq!(current_thread_affinity(), Ok(expected));
        }
        assert_eq!(current_thread_affinity(), Ok(before));
    }

    #[test]
    fn explicit_restore_is_observable_and_idempotent() {
        let before = current_thread_affinity().expect("current affinity is queryable");
        let processor = ProcessorIndex::current().expect("the platform reports the processor");
        let mut binding = ProcessorBinding::bind(processor).expect("current processor is bindable");
        binding.restore().expect("saved affinity must restore");
        assert_eq!(current_thread_affinity(), Ok(before));
        binding
            .restore()
            .expect("an inactive guard restores as a no-op");
    }

    #[test]
    fn unavailable_processor_rejects_before_affinity_mutation() {
        let before = current_thread_affinity().expect("current affinity is queryable");
        let processor = ProcessorIndex::new(u32::MAX);
        assert!(matches!(
            ProcessorBinding::bind(processor),
            Err(ProcessorBindingError::ProcessorUnavailable { processor: rejected })
                if rejected == processor
        ));
        assert_eq!(current_thread_affinity(), Ok(before));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn nested_binding_cannot_widen_the_calling_thread_mask() {
        let before = current_thread_affinity().expect("current affinity is queryable");
        let processor = ProcessorIndex::current().expect("the platform reports the processor");
        let Some(other) = before.processors().find(|id| *id != processor.get()) else {
            return;
        };
        let other = ProcessorIndex::new(other);

        let _binding = ProcessorBinding::bind(processor).expect("current processor is bindable");
        assert!(matches!(
            ProcessorBinding::bind(other),
            Err(ProcessorBindingError::ProcessorUnavailable { processor: rejected })
                if rejected == other
        ));
        let expected = ThreadAffinity::from_processors([processor.get()]).unwrap();
        assert_eq!(current_thread_affinity(), Ok(expected));
    }
}

#[cfg(all(test, not(any(target_os = "windows", target_os = "linux"))))]
mod unsupported_processor_tests {
    use super::{ProcessorBinding, ProcessorBindingError, ProcessorIndex};

    #[test]
    fn exact_binding_is_explicitly_unsupported() {
        assert!(matches!(
            ProcessorIndex::current(),
            Err(ProcessorBindingError::UnsupportedPlatform)
        ));
        assert!(matches!(
            ProcessorBinding::bind(ProcessorIndex::new(0)),
            Err(ProcessorBindingError::UnsupportedPlatform)
        ));
    }
}
