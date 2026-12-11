// Copyright 2026 bluss and ndarray developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! Tests for the streaming, chunked rolling-window statistics.

use ndarray::rolling::RollingStats;
use ndarray::{array, s, Array1};

/// Independent element-wise reference: plain two-pass mean/variance computed
/// directly from each window's logical elements.
fn reference_windows(data: &[f64], window: usize, ddof: f64) -> Vec<(usize, f64, f64)>
{
    (0..data.len().saturating_sub(window - 1))
        .map(|start| {
            let win = &data[start..start + window];
            let mean = win.iter().sum::<f64>() / window as f64;
            let var = win.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (window as f64 - ddof);
            (start, mean, var)
        })
        .collect()
}

fn assert_close(actual: f64, expected: f64, tol: f64)
{
    assert!(
        (actual - expected).abs() <= tol || (actual.is_nan() && expected.is_nan()),
        "actual {actual} != expected {expected} (tol {tol})",
    );
}

#[test]
fn matches_elementwise_reference_f64()
{
    let data: Vec<f64> = (0..1_000).map(|i| ((i * 37) % 101) as f64 * 0.5 - 12.0).collect();
    for &window in &[1usize, 2, 3, 7, 64, 100] {
        for &ddof in &[0.0_f64, 1.0] {
            if ddof as usize >= window {
                continue;
            }
            let input = Array1::from(data.clone());
            let mut stats = RollingStats::new(window, ddof);
            let expected = reference_windows(&data, window, ddof);
            let mut seen = Vec::new();
            stats
                .process(&input.view(), |start, mean, var| {
                    seen.push((start, mean, var));
                    Ok::<_, ()>(())
                })
                .unwrap();
            assert_eq!(seen.len(), expected.len(), "window={window} ddof={ddof}");
            for ((s0, m0, v0), (s1, m1, v1)) in seen.iter().zip(expected.iter()) {
                assert_eq!(s0, s1);
                let scale = m1.abs().max(1.0);
                assert_close(*m0, *m1, 1e-10 * scale);
                assert_close(*v0, *v1, 1e-8 * v1.abs().max(1.0));
            }
            assert_eq!(stats.position(), data.len());
            assert_eq!(stats.windows_emitted(), expected.len());
        }
    }
}

#[test]
fn matches_reference_f32()
{
    let data: Vec<f32> = (0..500).map(|i| ((i * 17) % 71) as f32 * 0.25).collect();
    let window = 64;
    let input = Array1::from(data.clone());
    let mut stats = RollingStats::new(window, 0.0_f32);
    let reference: Vec<f32> = (0..data.len() - window + 1)
        .map(|start| {
            let win = &data[start..start + window];
            let mean = win.iter().sum::<f32>() / window as f32;
            win.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / window as f32
        })
        .collect();
    let means = stats.rolling_mean(&input.view());
    let vars = RollingStats::new(window, 0.0_f32).rolling_var(&input.view());
    assert_eq!(means.len(), reference.len());
    for i in 0..reference.len() {
        assert!((vars[i] - reference[i]).abs() <= 1e-3 * reference[i].abs().max(1.0));
        let rmean = data[i..i + window].iter().sum::<f32>() / window as f32;
        assert!((means[i] - rmean).abs() <= 1e-4 * rmean.abs().max(1.0));
    }
}

#[test]
fn empty_and_short_inputs()
{
    // Empty input: no windows, no panics.
    let empty: Array1<f64> = Array1::zeros(0);
    let mut stats = RollingStats::new(64, 0.0);
    let means = stats.rolling_mean(&empty.view());
    let vars = stats.rolling_var(&empty.view());
    assert_eq!(means.len(), 0);
    assert_eq!(vars.len(), 0);
    assert_eq!(stats.position(), 0);
    assert_eq!(stats.windows_emitted(), 0);

    // Shorter than the window: empty result, position still advances over all
    // consumed elements.
    let short = array![1.0_f64, 2.0, 3.0];
    let mut stats = RollingStats::new(4, 0.0);
    let mut sink_calls = 0;
    stats
        .process(&short.view(), |_, _, _| {
            sink_calls += 1;
            Ok::<_, ()>(())
        })
        .unwrap();
    assert_eq!(sink_calls, 0);
    assert_eq!(stats.position(), 3);
    assert_eq!(stats.rolling_var(&short.view()).len(), 0);

    // Exact window length: exactly one window.
    let mut stats = RollingStats::new(3, 0.0);
    let means = stats.rolling_mean(&short.view());
    assert_eq!(means.to_vec(), vec![2.0]);
}

#[test]
fn window_one_is_identity()
{
    let data = array![3.5_f64, -1.0, 0.0, 42.0];
    let mut stats = RollingStats::new(1, 0.0);
    let means = stats.rolling_mean(&data.view());
    assert_eq!(means.to_vec(), data.to_vec());
    let vars = RollingStats::new(1, 0.0).rolling_var(&data.view());
    for v in vars.iter() {
        assert_eq!(*v, 0.0);
    }
}

#[test]
fn ddof_semantics_match_array_var()
{
    // window=1, ddof=1 => NaN variance, same as ArrayBase::var(1.0).
    let data = array![7.0_f64];
    let vars = RollingStats::new(1, 1.0).rolling_var(&data.view());
    assert_eq!(vars.len(), 1);
    assert!(vars[0].is_nan());
    assert!(data.var(1.0).is_nan());
}

#[test]
#[should_panic(expected = "window")]
fn zero_window_panics()
{
    let _ = RollingStats::<f64>::new(0, 0.0);
}

#[test]
#[should_panic(expected = "ddof")]
fn bad_ddof_panics()
{
    let _ = RollingStats::<f64>::new(4, 5.0);
}

#[test]
fn non_contiguous_views_are_logically_ordered()
{
    let data: Vec<f64> = (0..200).map(|i| i as f64).collect();
    let owned = Array1::from(data.clone());

    // Strided view (every second element).
    let strided = owned.slice(s![..;2]);
    let logical: Vec<f64> = strided.iter().copied().collect();
    let mut stats = RollingStats::new(8, 1.0);
    let means = stats.rolling_mean(&strided);
    let reference = reference_windows(&logical, 8, 1.0);
    assert_eq!(means.len(), reference.len());
    for (m, (_, rm, _)) in means.iter().zip(reference.iter()) {
        assert_close(*m, *rm, 1e-10 * rm.abs().max(1.0));
    }

    // Reversed (negative-stride) view.
    let reversed = owned.slice(s![..;-1]);
    let logical: Vec<f64> = reversed.iter().copied().collect();
    let mut stats = RollingStats::new(5, 0.0);
    let means = stats.rolling_mean(&reversed);
    let reference = reference_windows(&logical, 5, 0.0);
    assert_eq!(means.len(), reference.len());
    for (m, (_, rm, _)) in means.iter().zip(reference.iter()) {
        assert_close(*m, *rm, 1e-10);
    }

    // Offset, strided sub-view.
    let sub = owned.slice(s![10..150;3]);
    let logical: Vec<f64> = sub.iter().copied().collect();
    let mut stats = RollingStats::new(11, 0.0);
    let vars = stats.rolling_var(&sub);
    let reference = reference_windows(&logical, 11, 0.0);
    assert_eq!(vars.len(), reference.len());
    for (v, (_, _, rv)) in vars.iter().zip(reference.iter()) {
        assert_close(*v, *rv, 1e-8 * rv.abs().max(1.0));
    }
}

#[test]
fn chunked_writes_are_complete_and_contiguous()
{
    let data: Vec<f64> = (0..237).map(|i| ((i * 13) % 59) as f64 - 30.0).collect();
    let input = Array1::from(data.clone());
    let window = 16;
    let total = data.len() - window + 1;
    // Bounded chunk buffers: their size is independent of the input length.
    let chunk = 13;
    let mut means = Array1::zeros(chunk);
    let mut vars = Array1::zeros(chunk);

    let mut stats = RollingStats::new(window, 1.0);
    let mut got_means = Vec::new();
    let mut got_vars = Vec::new();
    let mut total_written = 0;
    loop {
        let written = stats.write_chunk(
            &input.view(),
            &mut means.view_mut(),
            &mut vars.view_mut(),
            chunk,
        );
        if written == 0 {
            break;
        }
        got_means.extend_from_slice(&means.as_slice().unwrap()[..written]);
        got_vars.extend_from_slice(&vars.as_slice().unwrap()[..written]);
        total_written += written;
        assert_eq!(stats.windows_emitted(), total_written);
        assert!(written <= chunk);
    }
    assert_eq!(total_written, total);
    assert_eq!(stats.position(), data.len());

    let reference = reference_windows(&data, window, 1.0);
    for (i, (_, rm, rv)) in reference.iter().enumerate() {
        assert_close(got_means[i], *rm, 1e-9 * rm.abs().max(1.0));
        assert_close(got_vars[i], *rv, 1e-7 * rv.abs().max(1.0));
    }
}

#[test]
fn cancellation_resumes_from_deterministic_position()
{
    let data: Vec<f64> = (0..500).map(|i| (i % 23) as f64 * 1.5).collect();
    let input = Array1::from(data.clone());
    let window = 32;
    let total = data.len() - window + 1;

    // Drive to ~40 % then cancel via a sink error; the state must survive.
    let mut stats = RollingStats::new(window, 0.0);
    let cancel_after = total * 2 / 5;
    let mut first_run: Vec<(usize, f64, f64)> = Vec::new();
    stats
        .process(&input.view(), |start, mean, var| {
            if first_run.len() >= cancel_after {
                return Err("cancelled");
            }
            first_run.push((start, mean, var));
            Ok(())
        })
        .unwrap_err();

    let resume_position = stats.position();
    assert_eq!(resume_position, cancel_after + window - 1);
    assert_eq!(stats.windows_emitted(), cancel_after);

    // Resume: the failed window must be redelivered, exactly once, and the
    // full result must equal an uninterrupted run.
    let mut resumed: Vec<(usize, f64, f64)> = first_run.clone();
    stats
        .process(&input.view(), |start, mean, var| {
            resumed.push((start, mean, var));
            Ok::<_, ()>(())
        })
        .unwrap();
    assert_eq!(stats.position(), data.len());

    let uninterrupted: Vec<(usize, f64, f64)> = {
        let mut s = RollingStats::new(window, 0.0);
        let mut out = Vec::new();
        s.process(&input.view(), |start, mean, var| {
            out.push((start, mean, var));
            Ok::<_, ()>(())
        })
        .unwrap();
        out
    };
    assert_eq!(resumed.len(), uninterrupted.len());
    for ((s0, m0, v0), (s1, m1, v1)) in resumed.iter().zip(uninterrupted.iter()) {
        assert_eq!((s0, m0, v0), (s1, m1, v1));
    }

    // No half-published output: write_chunk only contains accepted windows,
    // and resumed chunks continue exactly where the previous one stopped.
    let chunk = 50;
    let mut means = Array1::zeros(chunk);
    let mut vars = Array1::zeros(chunk);
    let mut stats = RollingStats::new(window, 0.0);
    let n1 =
        stats.write_chunk(&input.view(), &mut means.view_mut(), &mut vars.view_mut(), chunk);
    let pos = stats.position();
    let first_chunk_means = means.to_vec();
    let n2 =
        stats.write_chunk(&input.view(), &mut means.view_mut(), &mut vars.view_mut(), chunk);
    assert_eq!(n1 + n2, stats.windows_emitted());
    assert!(stats.position() > pos);
    // A fresh run produces the identical first chunk: cancellation and retry
    // never duplicate or shift windows.
    let mut probe = RollingStats::<f64>::new(window, 0.0);
    let mut probe_means = Array1::zeros(chunk);
    let mut probe_vars = Array1::zeros(chunk);
    let p1 = probe.write_chunk(
        &input.view(),
        &mut probe_means.view_mut(),
        &mut probe_vars.view_mut(),
        chunk,
    );
    assert_eq!(p1, n1);
    assert_eq!(&probe_means.as_slice().unwrap()[..n1], &first_chunk_means[..]);
}

#[test]
fn repeated_resume_never_duplicates_or_skips()
{
    let data: Vec<f64> = (0..300).map(|i| (i as f64).sin()).collect();
    let input = Array1::from(data.clone());
    let window = 9;
    let total = data.len() - window + 1;

    let mut stats = RollingStats::new(window, 0.0);
    let chunk = 7;
    let mut means = Array1::zeros(chunk);
    let mut vars = Array1::zeros(chunk);
    let mut got_means = Vec::new();
    let mut got_vars = Vec::new();
    let mut emitted = 0;
    while emitted < total {
        let n = stats.write_chunk(
            &input.view(),
            &mut means.view_mut(),
            &mut vars.view_mut(),
            chunk,
        );
        assert!(n > 0 || stats.position() == data.len());
        got_means.extend_from_slice(&means.as_slice().unwrap()[..n]);
        got_vars.extend_from_slice(&vars.as_slice().unwrap()[..n]);
        emitted += n;
    }
    assert_eq!(emitted, total);

    let reference = reference_windows(&data, window, 0.0);
    let mut starts = Vec::new();
    let mut s2 = RollingStats::new(window, 0.0);
    s2.process(&input.view(), |start, _, _| {
        starts.push(start);
        Ok::<_, ()>(())
    })
    .unwrap();
    assert_eq!(starts, (0..total).collect::<Vec<_>>());
    for (i, (_, rm, rv)) in reference.iter().enumerate() {
        assert_close(got_means[i], *rm, 1e-10);
        assert_close(got_vars[i], *rv, 1e-9);
    }
}

#[test]
fn sink_error_preserves_state_for_retry()
{
    let data = array![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut stats = RollingStats::new(2, 0.0);

    // Fail on the third window (start == 2), twice, then succeed.
    let mut attempts = 0;
    let mut accepted = Vec::new();
    loop {
        let result = stats.process(&data.view(), |start, mean, var| {
            if start == 2 && attempts < 2 {
                attempts += 1;
                return Err("transient");
            }
            accepted.push((start, mean, var));
            Ok(())
        });
        if result.is_ok() {
            break;
        }
        // State stays at the failing window.
        assert_eq!(stats.position(), 2 + 2 - 1);
        assert_eq!(stats.windows_emitted(), 2);
    }
    assert_eq!(attempts, 2);
    assert_eq!(
        accepted.iter().map(|x| x.0).collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4]
    );
    let reference = reference_windows(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 0.0);
    for (got, want) in accepted.iter().zip(reference.iter()) {
        assert_eq!(got.0, want.0);
        assert_close(got.1, want.1, 1e-12);
        assert_close(got.2, want.2, 1e-12);
    }
}

#[test]
fn resume_with_shorter_input_is_rejected()
{
    let data = Array1::from((0..100).map(|x| x as f64).collect::<Vec<_>>());
    let mut stats = RollingStats::new(4, 0.0);
    stats.write_chunk(
        &data.view(),
        &mut Array1::zeros(97).view_mut(),
        &mut Array1::zeros(97).view_mut(),
        10,
    );
    let full = data.view();
    let short = full.slice(s![..5]);
    assert!(stats.position() > short.len());
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        stats.process(&short, |_, _, _| Ok::<_, ()>(()));
    }));
    assert!(result.is_err());
}
