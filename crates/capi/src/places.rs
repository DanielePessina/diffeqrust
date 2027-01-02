//! The arrays that the caller gives for results, cut into a place for each solve. Each thread fills the places of its own solves, so the results
//! of a batch are never held twice.

use super::COUNTERS;
use std::sync::Mutex;

/// Where the results of one solve go.
pub struct ResultBuffers<'a> {
    pub y: &'a mut [f64],
    pub states: &'a mut [f64],
    pub end: &'a mut f64,
    pub counters: &'a mut [usize; COUNTERS],
    pub code: &'a mut i32,
}

/// The code of a solve that did not end, as a panic stopped the batch.
pub const UNSOLVED: i32 = -1;

impl ResultBuffers<'_> {
    /// No number here may look like a result.
    fn leave(&mut self) {
        self.y.fill(f64::NAN);
        self.states.fill(f64::NAN);
        *self.end = f64::NAN;
        self.counters.fill(0);
    }
}

/// Those of all solves, for any thread. Each has a lock of its own: a common one cost 7 % with 100,000 small solves on 8 threads.
pub struct BatchResultBuffers<'a>(Vec<Mutex<Option<ResultBuffers<'a>>>>);

/// `all` in `count` equal parts, which may be empty.
fn cut<T>(mut all: &mut [T], count: usize) -> impl Iterator<Item = &mut [T]> {
    let size = all.len() / count;
    (0..count).map(move |_| all.split_off_mut(..size).expect("the parts are equal"))
}

impl<'a> BatchResultBuffers<'a> {
    /// Every code is `UNSOLVED` until the place has all its results.
    pub fn new(
        y: &'a mut [f64],
        states: &'a mut [f64],
        ends: &'a mut [f64],
        counters: &'a mut [usize],
        codes: &'a mut [i32],
    ) -> BatchResultBuffers<'a> {
        let count = codes.len();
        codes.fill(UNSOLVED);
        let (mut y, mut states) = (cut(y, count), cut(states, count));
        let mut counters = counters.as_chunks_mut().0.iter_mut();
        let place =
            |(end, code)| Some(Mutex::new(Some(ResultBuffers { y: y.next()?, states: states.next()?, end, counters: counters.next()?, code })));
        BatchResultBuffers(ends.iter_mut().zip(codes).filter_map(place).collect())
    }

    /// Each place can be taken once.
    pub fn take(&self, i: usize) -> ResultBuffers<'a> {
        self.0[i].lock().ok().and_then(|mut own| own.take()).expect("each solve ends once")
    }
}

impl Drop for BatchResultBuffers<'_> {
    /// Places that nobody took are left only by a panic.
    fn drop(&mut self) {
        for own in &mut self.0 {
            if let Some(place) = own.get_mut().unwrap_or_else(|e| e.into_inner()) {
                place.leave();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    #[test]
    fn each_thread_fills_places_of_its_own() {
        let count = 1000;
        let (mut y, mut states, mut ends) = (vec![0.0; count], vec![0.0; 3 * count], vec![0.0; count]);
        let (mut counters, mut codes) = (vec![0; COUNTERS * count], vec![0; count]);
        let places = BatchResultBuffers::new(&mut y, &mut states, &mut ends, &mut counters, &mut codes);
        bde::on_all_cores(
            count,
            || (),
            |i, ()| {
                let place = places.take(i);
                // Added, so that a second visit would show.
                place.y[0] += i as f64;
                place.states.iter_mut().for_each(|x| *x += i as f64);
                *place.end += i as f64;
                place.counters.iter_mut().for_each(|x| *x += i);
                *place.code += i as i32 - UNSOLVED;
            },
        );
        drop(places);
        for i in 0..count {
            let x = i as f64;
            assert!(y[i] == x && ends[i] == x && codes[i] == i as i32);
            assert!(states[3 * i..][..3] == [x; 3] && counters[COUNTERS * i..][..COUNTERS] == [i; COUNTERS]);
        }
    }

    #[test]
    fn no_place_is_given_twice() {
        let (mut ends, mut codes, mut counters) = ([0.0; 2], [0; 2], [0; 2 * COUNTERS]);
        let places = BatchResultBuffers::new(&mut [], &mut [], &mut ends, &mut counters, &mut codes);
        places.take(1);
        assert!(catch_unwind(AssertUnwindSafe(|| places.take(1).y.len())).is_err());
    }
}
