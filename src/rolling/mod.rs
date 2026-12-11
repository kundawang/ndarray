// Copyright 2026 bluss and ndarray developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! Streaming, chunked rolling-window mean and variance.
//!
//! Long inputs are processed one element at a time with the sliding-window
//! [Welford algorithm](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Welford's_online_algorithm),
//! so memory usage is bounded by the window length rather than by the number
//! of windows. Non-contiguous (strided, reversed, sliced) views are read in
//! logical order directly; window contents are never copied into an
//! intermediate array.
//!
//! # Resumable processing
//!
//! [`RollingStats`] is an explicit, inspectable state machine. Each emitted
//! window is offered through a user-supplied sink before any state is
//! committed:
//!
//! * if the sink returns [`Err`], or processing is simply stopped, the
//!   internal position does not advance past that window;
//! * calling [`RollingStats::process`] (or [`RollingStats::write_chunk`])
//!   again continues from the *same deterministic input position*;
//! * a half-published window therefore cannot occur — either the sink has
//!   accepted a window and the state advanced past it, or it has not.
//!
//! The only allocation owned by a `RollingStats` is the window-sized ring
//! buffer; processing a chunk itself performs no allocation.
//!
//! # Example
//!
//! ```
//! use ndarray::{array, rolling::RollingStats};
//!
//! let data = array![1.0_f64, 2.0, 3.0, 4.0, 5.0];
//! let mut stats = RollingStats::new(3, 0.0);
//! let means = stats.rolling_mean(&data.view());
//! assert_eq!(means.to_vec(), vec![2.0, 3.0, 4.0]);
//! ```

use alloc::vec;
use alloc::vec::Vec;

use num_traits::{Float, FromPrimitive};

use crate::{Array1, ArrayView1, ArrayViewMut1};

/// Sliding-window Welford accumulator with resumable, chunked output.
///
/// A `RollingStats` computes, for every length-`window` window of an input
/// sequence (in logical element order), the window's mean and variance.
/// Variance uses the same definition and the same `ddof` ("delta degrees of
/// freedom") convention as [`ArrayBase::var`](crate::ArrayBase::var):
///
/// ```text
///               1       n
/// variance = ――――――――   ∑ (xᵢ - x̅)²
///            n - ddof  i=1
/// ```
///
/// where `n` is the window length.
///
/// The accumulator stores `window` input values in a ring buffer and the
/// running count, mean and sum of squared deviations; it never stores the
/// full input or all output windows. Processing can be paused, cancelled and
/// resumed freely — see the [module documentation](self) for the state
/// lifecycle guarantees.
#[derive(Debug, Clone)]
pub struct RollingStats<A>
{
    window: usize,
    ddof: A,
    /// Index of the next input element to consume, measured from the start of
    /// the logical input sequence.
    position: usize,
    /// Number of values currently held in the accumulator (ramps up to
    /// `window`, then stays at `window`).
    count: usize,
    mean: A,
    /// Welford M2: sum of squared deviations from `mean` over the `count`
    /// values currently held.
    sum_sq: A,
    /// Ring buffer holding the `count` most recent input values. When the
    /// buffer is full, slot `position % window` holds the value that the next
    /// `push` will evict.
    ring: Vec<A>,
}

impl<A> RollingStats<A>
where A: Float + FromPrimitive
{
    /// Create a new accumulator for windows of length `window`.
    ///
    /// `ddof` is the delta degrees of freedom used for the variance; use
    /// `A::zero()` for the population variance and `A::one()` for the sample
    /// variance.
    ///
    /// # Panics
    ///
    /// Panics if `window == 0` or if `ddof` is negative or greater than
    /// `window`, matching the validation performed by
    /// [`ArrayBase::var`](crate::ArrayBase::var).
    #[track_caller]
    pub fn new(window: usize, ddof: A) -> Self
    {
        assert!(window > 0, "`window` must be greater than zero");
        assert!(
            !(ddof < A::zero() || ddof > Self::as_float(window)),
            "`ddof` must not be less than zero or greater than the window length",
        );
        RollingStats {
            window,
            ddof,
            position: 0,
            count: 0,
            mean: A::zero(),
            sum_sq: A::zero(),
            ring: vec![A::zero(); window],
        }
    }

    /// Length of the windows this accumulator was configured with.
    pub fn window(&self) -> usize
    {
        self.window
    }

    /// Delta degrees of freedom used for the variance.
    pub fn ddof(&self) -> A
    {
        self.ddof
    }

    /// Number of input elements consumed so far.
    ///
    /// This is the deterministic resume position: after construction, after a
    /// cancelled chunk or after a failed sink, it points exactly at the next
    /// input element to consume. On completion it equals the input length.
    pub fn position(&self) -> usize
    {
        self.position
    }

    /// Number of complete windows whose statistics have been published so far.
    ///
    /// Equals `position.saturating_sub(window - 1)`. Once the whole input has
    /// been consumed it equals `input_len.saturating_sub(window - 1)`.
    pub fn windows_emitted(&self) -> usize
    {
        self.position.saturating_sub(self.window - 1)
    }

    /// Variance of the values currently held by the accumulator.
    ///
    /// This is the variance that will be published when the next complete
    /// window becomes available. It returns `None` while fewer than `window`
    /// values have been consumed.
    pub fn current_variance(&self) -> Option<A>
    {
        if self.count < self.window {
            None
        } else {
            Some(self.sum_sq / (Self::as_float(self.count) - self.ddof))
        }
    }

    /// Drive the accumulator over `input`, invoking `sink` once for every
    /// complete window.
    ///
    /// The sink receives the zero-based window start index, the window's mean
    /// and its variance. Input is read in logical order through the view, so
    /// non-contiguous views are handled without copying their contents.
    ///
    /// The call may be resumed after an early return: pass the *same full
    /// input view* again and processing continues at
    /// [`RollingStats::position`], without re-reading earlier elements. On an
    /// [`Err`], the failing window is not committed and is delivered again on
    /// the next call.
    ///
    /// # Errors
    ///
    /// Returns the first error produced by `sink`, after rewinding the
    /// accumulator to the state it had before that window was entered. No
    /// later windows are observed or published before the error.
    pub fn process<E, F>(&mut self, input: &ArrayView1<A>, mut sink: F) -> Result<(), E>
    where F: FnMut(usize, A, A) -> Result<(), E>
    {
        assert!(
            input.len() >= self.position,
            "resume input (len {}) is shorter than the recorded position {}",
            input.len(),
            self.position,
        );
        // Re-slice instead of skipping, so resuming after many chunks does
        // not re-traverse the consumed prefix (keeps each chunk linear).
        let remaining = if self.position == 0 {
            input.reborrow()
        } else {
            input.slice_move(crate::s![self.position..])
        };
        for &value in remaining.iter() {
            // Snapshot every piece of state that `push` may touch: the ring
            // slot is overwritten in place, so it must be restored as well,
            // otherwise a retried element would evict the wrong old value.
            let slot = self.position % self.window;
            let snapshot = (self.position, self.count, self.mean, self.sum_sq, self.ring[slot]);
            let window_start = self.push(value);
            if let Some(window_start) = window_start {
                let variance = self.sum_sq / (Self::as_float(self.count) - self.ddof);
                if let Err(err) = sink(window_start, self.mean, variance) {
                    let (position, count, mean, sum_sq, old_slot) = snapshot;
                    self.position = position;
                    self.count = count;
                    self.mean = mean;
                    self.sum_sq = sum_sq;
                    self.ring[position % self.window] = old_slot;
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// Publish up to `max_windows` complete windows into paired output views.
    ///
    /// This is a chunked driver around [`RollingStats::process`]. Each call
    /// consumes at most `max_windows` windows worth of input and writes the
    /// results *compactly* into the first slots of `means` / `variances`
    /// (slot 0 of every call holds the next window), returning the number of
    /// windows written. The output views therefore only need to hold a single
    /// chunk — for example two length-4096 buffers suffice for inputs of any
    /// length — which keeps the peak memory independent of the input size.
    ///
    /// A returned count smaller than the view length signals end of input.
    /// Cancelling simply means not calling again; resuming passes the same
    /// input view and fresh (or reused) chunk buffers, and continues at
    /// [`RollingStats::position`]. No window is ever duplicated or skipped.
    ///
    /// # Panics
    ///
    /// Panics if the output views have different lengths.
    pub fn write_chunk(
        &mut self,
        input: &ArrayView1<A>,
        means: &mut ArrayViewMut1<A>,
        variances: &mut ArrayViewMut1<A>,
        max_windows: usize,
    ) -> usize
    {
        assert_eq!(means.len(), variances.len(), "output views must have equal length");
        let limit = max_windows.min(means.len());
        let mut written = 0;
        // The closure only fails once the chunk budget is exhausted; process
        // then rewinds to the start of this window, so the next call retries
        // it deterministically instead of losing or duplicating a window.
        let result = self.process(input, |_start, mean, variance| {
            if written >= limit {
                return Err(());
            }
            means[written] = mean;
            variances[written] = variance;
            written += 1;
            Ok(())
        });
        debug_assert!(result.is_ok() || written == limit);
        written
    }

    /// Consume the whole `input` and return the rolling means as an owned
    /// array of length `input.len().saturating_sub(window - 1)`.
    ///
    /// Empty and shorter-than-`window` inputs yield an empty array.
    #[cfg(feature = "std")]
    pub fn rolling_mean(&mut self, input: &ArrayView1<A>) -> Array1<A>
    {
        let n = input.len().saturating_sub(self.window - 1);
        let mut means = Array1::zeros(n);
        let mut variances = Array1::zeros(n);
        self.write_chunk(input, &mut means.view_mut(), &mut variances.view_mut(), n.max(1));
        means
    }

    /// Consume the whole `input` and return the rolling variances as an owned
    /// array of length `input.len().saturating_sub(window - 1)`.
    ///
    /// Empty and shorter-than-`window` inputs yield an empty array.
    #[cfg(feature = "std")]
    pub fn rolling_var(&mut self, input: &ArrayView1<A>) -> Array1<A>
    {
        let n = input.len().saturating_sub(self.window - 1);
        let mut means = Array1::zeros(n);
        let mut variances = Array1::zeros(n);
        self.write_chunk(input, &mut means.view_mut(), &mut variances.view_mut(), n.max(1));
        variances
    }

    /// Fold one value into the sliding window.
    ///
    /// Returns `Some(window_start)` when the value completed a window (i.e.
    /// statistics are now ready), or [`None`] during the initial ramp-up.
    fn push(&mut self, value: A) -> Option<usize>
    {
        let slot = self.position % self.window;
        let was_full = self.count == self.window;
        if self.window == 1 {
            // A one-element window is its own mean and has zero deviation;
            // the generic remove step below would divide by `count - 1 = 0`.
            self.ring[0] = value;
            self.count = 1;
            self.mean = value;
            self.sum_sq = A::zero();
        } else if !was_full {
            // Ramp-up: plain Welford insertion.
            self.ring[slot] = value;
            self.count += 1;
            let count = Self::as_float(self.count);
            let delta = value - self.mean;
            self.mean = self.mean + delta / count;
            let delta2 = value - self.mean;
            self.sum_sq = self.sum_sq + delta * delta2;
        } else {
            // Full window: remove the value leaving the window, then insert.
            let old = self.ring[slot];
            let old_mean = self.mean;
            let count = Self::as_float(self.count);
            let delta_old = old - old_mean;
            self.mean = old_mean + (old_mean - old) / (count - A::one());
            self.sum_sq = self.sum_sq - delta_old * (old - self.mean);

            self.ring[slot] = value;
            let delta_new = value - self.mean;
            self.mean = self.mean + delta_new / count;
            let delta_new2 = value - self.mean;
            self.sum_sq = self.sum_sq + delta_new * delta_new2;
        }
        self.position += 1;
        if self.count < self.window {
            // Still in the initial ramp-up: no complete window yet.
            None
        } else {
            // Window covering `[position - window, position)` just completed.
            Some(self.position - self.window)
        }
    }

    fn as_float(n: usize) -> A
    {
        A::from_usize(n).expect("Converting length to `A` must not fail.")
    }
}
