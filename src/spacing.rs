// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Spacing of the noise triggers at the input of the machine. Not in the
//! magazine circuit nor in py78drums.
//!
//! The cymbals and the maracas share TR4: when two of them start together
//! their base currents add up, TR4 turns on at once and L2 makes a click.
//! [`NoiseSpacing`] looks at the rising edges of their gates and keeps the
//! starts at least [`DEFAULT_S`] apart, in the order long cymbal, short
//! cymbal, maracas. A delayed gate also ends later, so it keeps its length;
//! a line that starts alone passes unchanged. The circuit is not touched.

use crate::machine::{Gates, Trigger};

/// Default time between two starts (s). From 1.5 ms the click of long and
/// short cymbal together is about the one of the long cymbal alone.
pub const DEFAULT_S: f64 = 2e-3;

/// Spaced lines, first to last.
pub const LINES: [Trigger; 3] = [Trigger::Lc, Trigger::Sc, Trigger::Mr];

#[derive(Debug, Clone, Copy, Default)]
struct Line {
    input: bool,
    output: bool,
    /// Delay (samples) of the current gate.
    delay: u32,
    /// Samples left before the output follows the input.
    left: u32,
}

/// Delays the gates of [`LINES`] that start together.
#[derive(Debug, Clone)]
pub struct NoiseSpacing {
    spacing: u32,
    /// Samples before another line may start.
    busy: u32,
    lines: [Line; 3],
}

impl NoiseSpacing {
    /// `seconds` between two starts at sample rate `fs` (Hz); 0: gates
    /// unchanged.
    pub fn new(fs: f64, seconds: f64) -> Self {
        Self {
            spacing: (seconds * fs).ceil() as u32,
            busy: 0,
            lines: [Line::default(); 3],
        }
    }

    /// Gates of one sample. No allocation.
    #[inline]
    pub fn tick(&mut self, gates: &Gates) -> Gates {
        let mut out = *gates;
        for (line, t) in self.lines.iter_mut().zip(LINES) {
            let gate = gates[t as usize];
            if gate != line.input {
                line.input = gate;
                if gate {
                    line.delay = self.busy;
                    self.busy += self.spacing;
                }
                line.left = line.delay;
            }
            if line.left == 0 {
                line.output = line.input;
            } else {
                line.left -= 1;
            }
            out[t as usize] = line.output;
        }
        self.busy = self.busy.saturating_sub(1);
        out
    }
}
