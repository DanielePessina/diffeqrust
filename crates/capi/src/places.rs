//! The arrays that the caller gives for results, cut into a place for each solve. Each thread fills the places of its own solves, so the results
//! of a batch are never held twice.

use super::COUNTERS;
use std::sync::Mutex;

/// Where the results of one solve go.
pub struct Place<'a> {
    pub y: &'a mut [f64],
    pub states: &'a mut [f64],
    pub end: &'a mut f64,
    pub counters: &'a mut [usize; COUNTERS],
    pub code: &'a mut i32,
    /// Empty if the solve is not recorded.
    pub recorded: &'a mut [u64],
}

/// Those of all solves, for any thread. Each has a lock of its own: a common one cost 7 % with 100,000 small solves on 8 threads.
pub struct Places<'a>(Vec<Mutex<Option<Place<'a>>>>);

/// `all` in `count` equal parts, which may be empty.
fn cut<T>(mut all: &mut [T], count: usize) -> impl Iterator<Item = &mut [T]> {
    let size = all.len() / count;
    (0..count).map(move |_| all.split_off_mut(..size).expect("the parts are equal"))
}

impl<'a> Places<'a> {
    pub fn new(
        y: &'a mut [f64],
        states: &'a mut [f64],
        ends: &'a mut [f64],
        counters: &'a mut [usize],
        codes: &'a mut [i32],
        recorded: &'a mut [u64],
    ) -> Places<'a> {
        let count = codes.len();
        let (mut y, mut states, mut recorded) = (cut(y, count), cut(states, count), cut(recorded, count));
        let mut counters = counters.as_chunks_mut().0.iter_mut();
        let place = |(end, code)| {
            Some(Mutex::new(Some(Place { y: y.next()?, states: states.next()?, end, counters: counters.next()?, code, recorded: recorded.next()? })))
        };
        Places(ends.iter_mut().zip(codes).filter_map(place).collect())
    }

    /// Each place can be taken once.
    pub fn take(&self, i: usize) -> Place<'a> {
        self.0[i].lock().ok().and_then(|mut own| own.take()).expect("each solve ends once")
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
        let places = Places::new(&mut y, &mut states, &mut ends, &mut counters, &mut codes, &mut []);
        solver::on_all_cores(
            count,
            || (),
            |i, ()| {
                let place = places.take(i);
                assert!(place.recorded.is_empty());
                // Added, so that a second visit would show.
                place.y[0] += i as f64;
                place.states.iter_mut().for_each(|x| *x += i as f64);
                *place.end += i as f64;
                place.counters.iter_mut().for_each(|x| *x += i);
                *place.code += i as i32;
            },
        );
        for i in 0..count {
            let x = i as f64;
            assert!(y[i] == x && ends[i] == x && codes[i] == i as i32);
            assert!(states[3 * i..][..3] == [x; 3] && counters[COUNTERS * i..][..COUNTERS] == [i; COUNTERS]);
        }
    }

    #[test]
    fn no_place_is_given_twice() {
        let (mut ends, mut codes, mut counters) = ([0.0; 2], [0; 2], [0; 2 * COUNTERS]);
        let places = Places::new(&mut [], &mut [], &mut ends, &mut counters, &mut codes, &mut []);
        places.take(1);
        assert!(catch_unwind(AssertUnwindSafe(|| places.take(1).y.len())).is_err());
    }
}
