//! Shared restoration of the affinity captured by Themis.

use themis::{bind_current_thread_to, BindError, ThreadAffinity};

pub(super) fn restore(previous: &ThreadAffinity) -> Result<(), BindError> {
    let restored = bind_current_thread_to(previous)?;
    if restored.effective() == previous {
        Ok(())
    } else {
        Err(BindError::NoActiveProcessor)
    }
}
