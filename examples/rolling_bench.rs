// Copyright 2026 bluss and ndarray developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! Acceptance benchmark for the chunked rolling-window statistics.
//!
//! Runs the fixed gate workload (2,000,000 f64 values, window 64) three
//! times and prints the per-run wall time plus the median. A separate mode
//! reports the process peak resident set size so the driver can subtract the
//! input footprint and derive the *additional* peak memory.
//!
//! Every produced window is cross-checked against an independent
//! element-wise reference on boundary windows and deterministic samples.

use std::time::Instant;

use ndarray::rolling::RollingStats;
use ndarray::{s, Array1};

const N: usize = 2_000_000;
const WINDOW: usize = 64;
const RUNS: usize = 3;

fn input() -> Array1<f64>
{
    // Deterministic pseudo-data with a mix of magnitudes and signs.
    let mut data = Vec::with_capacity(N);
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for _ in 0..N {
        // xorshift64*
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let unit = (bits >> 11) as f64 / (1u64 << 53) as f64;
        data.push(unit * 200.0 - 100.0);
    }
    Array1::from(data)
}

fn reference_window(data: &[f64], start: usize, window: usize, ddof: f64) -> (f64, f64)
{
    let win = &data[start..start + window];
    let mean = win.iter().sum::<f64>() / window as f64;
    let var = win.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (window as f64 - ddof);
    (mean, var)
}

fn check(data: &[f64], means: &Array1<f64>, vars: &Array1<f64>)
{
    let total = N - WINDOW + 1;
    assert_eq!(means.len(), total);
    assert_eq!(vars.len(), total);
    // First and last windows plus deterministic scattered samples.
    let mut spots: Vec<usize> = vec![0, 1, 2, total - 1, total / 2, total / 3, total * 2 / 3];
    for k in 0..32 {
        spots.push((k * 265_443 + 17) % total);
    }
    for start in spots {
        let (rm, rv) = reference_window(data, start, WINDOW, 1.0);
        let tol_m = 1e-10 * rm.abs().max(1.0);
        let tol_v = 1e-7 * rv.abs().max(1.0);
        assert!((means[start] - rm).abs() <= tol_m, "mean mismatch at {start}");
        assert!((vars[start] - rv).abs() <= tol_v, "var mismatch at {start}");
    }
}

/// One full run: full-length outputs filled via bounded streaming chunks.
fn run_chunked(data: &Array1<f64>, chunk: usize) -> (Array1<f64>, Array1<f64>, u128)
{
    let total = N - WINDOW + 1;
    let mut means = Array1::zeros(total);
    let mut vars = Array1::zeros(total);
    let mut chunk_means = Array1::zeros(chunk);
    let mut chunk_vars = Array1::zeros(chunk);
    let mut stats = RollingStats::new(WINDOW, 1.0);
    let start = Instant::now();
    let mut filled = 0;
    while filled < total {
        let n = stats.write_chunk(
            &data.view(),
            &mut chunk_means.view_mut(),
            &mut chunk_vars.view_mut(),
            chunk,
        );
        means
            .slice_mut(s![filled..filled + n])
            .assign(&chunk_means.slice(s![..n]));
        vars.slice_mut(s![filled..filled + n])
            .assign(&chunk_vars.slice(s![..n]));
        filled += n;
    }
    let elapsed = start.elapsed().as_nanos();
    (means, vars, elapsed)
}

fn peak_rss_kib() -> u64
{
    let status = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.split_whitespace().next().unwrap().parse().unwrap();
        }
    }
    panic!("VmHWM not found");
}

fn main()
{
    let mode = std::env::args().nth(1);
    let data = input();

    if mode.as_deref() == Some("rss-baseline") {
        // Holds only the input allocation; no rolling state or outputs.
        println!("baseline_vmhwm_kib={}", peak_rss_kib());
        std::hint::black_box(&data);
        return;
    }

    if mode.as_deref() == Some("rss-streaming") {
        // The streaming use case: bounded chunk buffers plus the accumulator,
        // never the full output set. Measures the additional peak footprint of
        // the chunked/resumable machinery over holding the input alone.
        let baseline = peak_rss_kib();
        let total = N - WINDOW + 1;
        let chunk = 4096;
        let mut means = Array1::zeros(chunk);
        let mut vars = Array1::zeros(chunk);
        let mut stats = RollingStats::new(WINDOW, 1.0);
        let mut emitted = 0;
        while emitted < total {
            let n = stats.write_chunk(
                &data.view(),
                &mut means.view_mut(),
                &mut vars.view_mut(),
                chunk,
            );
            emitted += n;
            std::hint::black_box((&means, &vars, n));
        }
        let peak = peak_rss_kib();
        assert_eq!(emitted, total);
        println!("baseline_vmhwm_kib={baseline}");
        println!("streaming_vmhwm_kib={peak}");
        println!(
            "streaming_extra_kib={} (~{:.3} MiB)",
            peak - baseline,
            (peak - baseline) as f64 / 1024.0
        );
        return;
    }

    // Correctness on the contiguous fast path.
    let (means, vars, _) = run_chunked(&data, 4096);
    let data_slice = data.as_slice().unwrap();
    check(data_slice, &means, &vars);

    // Correctness on a non-contiguous (strided) view: windowing over every
    // second element must match the reference on that logical sequence.
    {
        let strided = data.slice(s![..;2]);
        let logical: Vec<f64> = strided.iter().copied().collect();
        let mut stats = RollingStats::new(WINDOW, 1.0);
        let s_means = stats.rolling_mean(&strided);
        let s_vars = RollingStats::new(WINDOW, 1.0).rolling_var(&strided);
        let total = logical.len() - WINDOW + 1;
        assert_eq!(s_means.len(), total);
        for start in [0, total - 1, total / 2] {
            let (rm, rv) = reference_window(&logical, start, WINDOW, 1.0);
            assert!((s_means[start] - rm).abs() <= 1e-9 * rm.abs().max(1.0));
            assert!((s_vars[start] - rv).abs() <= 1e-6 * rv.abs().max(1.0));
        }
    }

    let mut timings = Vec::new();
    for _ in 0..RUNS {
        let (_, _, nanos) = run_chunked(&data, 4096);
        timings.push(nanos);
    }
    timings.sort_unstable();
    for (i, nanos) in timings.iter().enumerate() {
        println!("run{i}_ms={:.3}", *nanos as f64 / 1e6);
    }
    println!("median_ms={:.3}", timings[RUNS / 2] as f64 / 1e6);
    println!("rolling_vmhwm_kib={}", peak_rss_kib());
}
