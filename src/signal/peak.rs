//! Robust peak detection for time series using smoothed z-scores.
//!
//! Implements the real-time peak detection algorithm described by J.-P. G. van
//! Brakel (*Robust peak detection algorithm using z-scores*, StackOverflow
//! answer 22640362).

use num_traits::Float;

use crate::InvalidInput;

/// Detects positive and negative peaks in a time series using smoothed z-scores.
///
/// For each sample after the initial `lag` window, the sample is flagged as:
/// - `1` when it exceeds the rolling mean by more than `threshold * std`,
/// - `-1` when it falls below the rolling mean by more than `threshold * std`,
/// - `0` otherwise.
///
/// When a peak is detected, its contribution to the rolling statistics is
/// damped by `influence` (between `0` and `1`), where `0` ignores peaks when
/// updating the baseline and `1` gives peaks full weight.
///
/// # Errors
///
/// Returns [`InvalidInput::Value`] if `lag == 0`, if `threshold` is negative
/// or non-finite, if `influence` is outside `[0, 1]` or non-finite, or if any
/// input sample is non-finite. Returns [`InvalidInput::Shape`] if `y.len() < lag`.
///
/// # Examples
///
/// ```
/// use vinum::signal::peak::z_score_peaks;
///
/// let signal = [1.0, 1.0, 1.1, 0.9, 1.0, 1.0, 5.0, 1.0];
/// let peaks = z_score_peaks(&signal, 5, 3.5, 0.0)?;
/// assert_eq!(peaks[6], 1);
/// # Ok::<(), vinum::InvalidInput>(())
/// ```
pub fn z_score_peaks<T: Float>(
    y: &[T],
    lag: usize,
    threshold: T,
    influence: T,
) -> Result<Vec<i8>, InvalidInput> {
    if lag == 0 {
        return Err(InvalidInput::Value("`lag` must be at least 1".into()));
    }
    if !threshold.is_finite() || threshold < T::zero() {
        return Err(InvalidInput::Value(
            "`threshold` must be finite and non-negative".into(),
        ));
    }
    if !influence.is_finite() || influence < T::zero() || influence > T::one() {
        return Err(InvalidInput::Value(
            "`influence` must be finite and in [0, 1]".into(),
        ));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(InvalidInput::Value("input samples must be finite".into()));
    }
    if y.len() < lag {
        return Err(InvalidInput::Shape(format!(
            "`y` must have at least `lag` ({lag}) elements"
        )));
    }

    let n = y.len();
    let mut signals = vec![0i8; n];
    if n == lag {
        return Ok(signals);
    }

    let mut filtered = y.to_vec();
    for i in lag..n {
        signals[i] = peak_direction(&filtered[i - lag..i], y[i], threshold);
        if signals[i] != 0 {
            filtered[i] = influence * y[i] + (T::one() - influence) * filtered[i - 1];
        }
    }

    Ok(signals)
}

fn peak_direction<T: Float>(window: &[T], sample: T, threshold: T) -> i8 {
    let zero = T::zero();
    let scale = window.iter().fold(zero, |max, x| max.max(x.abs()));
    let (diff, limit) = if scale == zero {
        (sample, zero)
    } else {
        let (mean, std_dev) = scaled_mean_and_std(window, scale);
        if threshold == zero || std_dev == zero {
            (sample - mean * scale, zero)
        } else {
            (sample / scale - mean, threshold * std_dev)
        }
    };

    if diff > limit {
        1
    } else if diff < -limit {
        -1
    } else {
        0
    }
}

fn scaled_mean_and_std<T: Float>(window: &[T], scale: T) -> (T, T) {
    let count = T::from(window.len()).expect("window length fits in Float");
    // Keep both moment calculations in units of the largest window magnitude.
    // This avoids summing large samples and squaring tiny or huge deviations.
    let scaled = || window.iter().map(|&x| x / scale);
    let mean = scaled().fold(T::zero(), |acc, x| acc + x) / count;
    let variance = scaled().fold(T::zero(), |acc, x| {
        let d = x - mean;
        acc + d * d
    }) / count;
    (mean, variance.sqrt())
}

#[cfg(test)]
mod tests {
    use super::z_score_peaks;
    use crate::InvalidInput;

    #[test]
    fn detects_reference_stackoverflow_peaks() {
        // Reference dataset from StackOverflow answer #22640362.
        let y = [
            1.0, 1.0, 1.1, 1.0, 0.9, 1.0, 1.0, 1.1, 1.0, 0.9, 1.0, 1.1, 1.0, 1.0, 0.9, 1.0, 1.0,
            1.1, 1.0, 1.0, 1.0, 1.0, 1.1, 0.9, 1.0, 1.1, 1.0, 1.0, 0.9, 1.0, 1.1, 1.0, 1.0, 1.1,
            1.0, 0.8, 0.9, 1.0, 1.2, 0.9, 1.0, 1.0, 1.1, 1.2, 1.0, 1.5, 1.0, 3.0, 2.0, 5.0, 3.0,
            2.0, 1.0, 1.0, 1.0, 0.9, 1.0, 1.0, 3.0, 2.6, 4.0, 3.0, 3.2, 2.0, 1.0, 1.0, 0.8, 4.0,
            4.0, 2.0, 2.5, 1.0, 1.0, 1.0,
        ];
        let signals = z_score_peaks(&y, 30, 5.0, 0.0).unwrap();

        assert_eq!(signals.len(), y.len());
        // First 30 samples establish the initial baseline.
        assert!(signals[..30].iter().all(|&s| s == 0));
        // The three bursts around indices 47..=51, 58..=63, and 67..=70 are detected.
        assert_eq!(&signals[47..=51], &[1, 1, 1, 1, 1]);
        assert_eq!(&signals[58..=63], &[1, 1, 1, 1, 1, 1]);
        assert_eq!(&signals[67..=70], &[1, 1, 1, 1]);
        // Return to baseline is unflagged.
        assert_eq!(&signals[71..], &[0, 0, 0]);
    }

    #[test]
    fn detects_negative_peaks_and_handles_constant_baseline() {
        let y = [10.0, 10.0, 10.0, 10.0, 10.0, 2.0, 10.0];
        let signals = z_score_peaks(&y, 5, 3.0, 0.0).unwrap();
        assert_eq!(signals, vec![0, 0, 0, 0, 0, -1, 0]);
    }

    #[test]
    fn peak_flags_are_stable_at_extreme_scales() {
        for scale in [1.0_f32, 1e20, 1e-30] {
            for (sample, expected) in [(scale, 0), (4.0 * scale, 1), (-4.0 * scale, -1)] {
                let y = [-scale, scale, sample];
                assert_eq!(z_score_peaks(&y, 2, 3.0, 0.0).unwrap(), [0, 0, expected]);
            }
        }
        for scale in [1.0_f64, 1e200, 1e-200] {
            for (sample, expected) in [(scale, 0), (4.0 * scale, 1), (-4.0 * scale, -1)] {
                let y = [-scale, scale, sample];
                assert_eq!(z_score_peaks(&y, 2, 3.0, 0.0).unwrap(), [0, 0, expected]);
            }
        }

        let y = [f64::MAX, f64::MAX, f64::MAX, 0.0];
        assert_eq!(z_score_peaks(&y, 2, 3.0, 0.0).unwrap(), [0, 0, 0, -1]);
    }

    #[test]
    fn validates_parameters_and_inputs() {
        assert!(matches!(
            z_score_peaks(&[1.0, 2.0], 0, 3.0, 0.5),
            Err(InvalidInput::Value(_))
        ));
        assert!(matches!(
            z_score_peaks(&[1.0, 2.0], 3, 3.0, 0.5),
            Err(InvalidInput::Shape(_))
        ));
        assert!(matches!(
            z_score_peaks(&[1.0, 2.0, 3.0], 2, -1.0, 0.5),
            Err(InvalidInput::Value(_))
        ));
        assert!(matches!(
            z_score_peaks(&[1.0, 2.0, 3.0], 2, 1.0, 1.5),
            Err(InvalidInput::Value(_))
        ));
        assert!(matches!(
            z_score_peaks(&[1.0, f64::NAN, 3.0], 2, 1.0, 0.5),
            Err(InvalidInput::Value(_))
        ));
    }
}
