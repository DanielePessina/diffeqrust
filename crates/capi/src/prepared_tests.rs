use super::*;
use crate::matrices::dot;
use crate::tests::{addresses, decaying, minus_p, minus_y, more, one, rate};
use bde::OdeProblem;

/// A wrong column of a recorded solve changes only the steps, so no gradient would show it.
#[test]
fn the_one_column_goes_through_a_stop_as_the_sum_of_all() {
    let handle = decaying();
    // df/dp, nothing for the event functions, and for the jump: dh/dt, dh/dy, dh/dp, the derivative of its delay, dh/damount.
    let functions = addresses(&[Some(minus_y), None, None, None, Some(more), Some(minus_p), Some(minus_y), Some(one), Some(rate)]);
    let (starts, rows) = ([0, 1].repeat(6), [0; 6]);
    // SAFETY: every length is that of its array.
    unsafe { bde_model_slopes(handle, 1, functions.as_ptr().cast(), functions.len(), starts.as_ptr(), starts.len(), rows.as_ptr(), rows.len()) };
    MODELS.with(handle, |ready| {
        // A column for the parameter with the weight 2, and one each for the time and the amount of the jump.
        let directions = SensitivityDirections { starts: vec![0, 1, 1, 1], which: vec![0], weights: vec![2.0], sizes: vec![] };
        let schedule = EventSchedule { stops: vec![0.5], which: vec![0], amounts: vec![3.0], by_time: vec![1], by_amount: vec![2], given: 0 };
        let mut model = CompiledProblem { state: CompiledModelState::new(&ready.model, &[0.7], directions, schedule), model: &ready.model };
        let (by, shift, mut each) = ([0.5, -2.0, 1.5], [0.3, 1.0, -0.4], [1.1, -0.6, 0.9]);
        let mut sum = [dot(&by, &each)];
        assert!(model.stop_sensitivity_along(0.5, &[1.3], &by, dot(&by, &shift), &mut sum));
        model.stop_sensitivities(0.5, &[1.3], &shift, &mut each);
        assert!((sum[0] - dot(&by, &each)).abs() < 1e-14, "{} is not {}", sum[0], dot(&by, &each));
        assert!(sum[0].abs() > 0.1);
    });
    assert_eq!(bde_model_free(handle), 1);
}
