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
    let (mut avg, mut std_dev) = mean_and_std(&filtered[..lag]);

    for i in lag..n {
        let diff = y[i] - avg;
        if diff.abs() > threshold * std_dev {
            signals[i] = if diff > T::zero() { 1 } else { -1 };
            filtered[i] = influence * y[i] + (T::one() - influence) * filtered[i - 1];
        } else {
            signals[i] = 0;
            filtered[i] = y[i];
        }

        let window = &filtered[i + 1 - lag..=i];
        (avg, std_dev) = mean_and_std(window);
    }

    Ok(signals)
}

fn mean_and_std<T: Float>(window: &[T]) -> (T, T) {
    let count = T::from(window.len()).expect("window length fits in Float");
    let mean = window.iter().copied().fold(T::zero(), |acc, x| acc + x) / count;
    let variance = window
        .iter()
        .copied()
        .fold(T::zero(), |acc, x| {
            let d = x - mean;
            acc + d * d
        })
        / count;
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
