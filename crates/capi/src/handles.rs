//! Values that C holds by a number, its **handle**. A wrong one, one that was freed, or one in use is an error and not a crash.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// All kinds of handles share these numbers, and none is used twice. So a handle of another kind is a wrong one too.
static NEXT: AtomicU64 = AtomicU64::new(1);

/// None: this value is in use. The table itself is only locked for a moment, so threads can use different values at once.
pub struct Handles<T>(Mutex<BTreeMap<u64, Option<Box<T>>>>);

impl<T> Handles<T> {
    pub const fn new() -> Handles<T> {
        Handles(Mutex::new(BTreeMap::new()))
    }

    fn table(&self) -> MutexGuard<'_, BTreeMap<u64, Option<Box<T>>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn add(&self, value: T) -> u64 {
        let handle = NEXT.fetch_add(1, Ordering::Relaxed);
        self.table().insert(handle, Some(Box::new(value)));
        handle
    }

    /// Lends the value to `work`, which has it alone. It comes back also after a panic.
    pub fn with<R>(&self, handle: u64, work: impl FnOnce(&mut T) -> R) -> R {
        let place = self.table().get_mut(&handle).map(Option::take);
        let mut value = place.expect("no such handle, or it was freed").expect("this handle is in use");
        let result = catch_unwind(AssertUnwindSafe(|| work(&mut value)));
        self.table().insert(handle, Some(value));
        result.unwrap_or_else(|why| resume_unwind(why))
    }

    /// False if there is no such handle, or it is in use.
    pub fn free(&self, handle: u64) -> bool {
        let mut table = self.table();
        let value = if let Some(Some(_)) = table.get(&handle) { table.remove(&handle) } else { None };
        // Others need not wait while the memory is given back.
        drop(table);
        value.is_some()
    }
}
