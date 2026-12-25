// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Spacing of the noise triggers (`Machine::set_noise_spacing`).

use sr1978drums::machine::{Gates, Machine, STEM_NOISE, Trigger};

const FS: f64 = 48000.0;
const LEN: usize = 2250;

/// Bus samples with `(line, first sample on)`, each gate `LEN` samples long,
/// repeated every 9000 samples.
fn play(spacing: f64, hits: &[(Trigger, usize)]) -> Vec<f64> {
    let mut m = Machine::new(FS);
    m.set_noise_spacing(spacing);
    (0..27000)
        .map(|n| {
            let mut g: Gates = [false; 9];
            for &(t, at) in hits {
                g[t as usize] = (at..at + LEN).contains(&(n % 9000));
            }
            m.tick(&g)
        })
        .collect()
}

#[test]
fn together_is_the_circuit_with_gates_two_ms_apart() {
    use Trigger::{Bd, Lc, Mr, Sc, Sd};
    let a = play(2e-3, &[(Bd, 0), (Sd, 0), (Lc, 0), (Sc, 0), (Mr, 0)]);
    let b = play(0.0, &[(Bd, 0), (Sd, 0), (Lc, 0), (Sc, 96), (Mr, 192)]);
    assert!(a == b);
}

#[test]
fn a_line_alone_is_unchanged() {
    for t in Trigger::ALL {
        assert!(play(2e-3, &[(t, 0)]) == play(0.0, &[(t, 0)]), "{t:?}");
    }
}

/// Long and short cymbal together, without noise: without the spacing the
/// attack is a click.
#[test]
fn the_click_of_the_cymbals_together_is_reduced() {
    let peak = |spacing: f64| {
        let mut m = Machine::new(FS);
        m.set_noise_spacing(spacing);
        let mut g: Gates = [false; 9];
        (g[Trigger::Lc as usize], g[Trigger::Sc as usize]) = (true, true);
        (0..LEN).fold(0.0_f64, |p, _| {
            m.tick_with_noise(&g, 0.0);
            p.max(m.stems()[STEM_NOISE].abs())
        })
    };
    let (original, spaced) = (peak(0.0), peak(2e-3));
    println!("LC + SC: {original:.4} V, spaced {spaced:.4} V");
    assert!(original > 0.018 && spaced < 0.007);
}
