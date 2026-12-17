// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! One tonal voice of Fig. 7: edge detector and damped twin-T oscillator
//! around a CD4011A gate. Port of py78drums `pe78/twint.py` (`TwinTDrum`).
//!
//! Two variants share the same code ([`TwinTCore`]): [`TwinTDrum`]
//! (`d6=False`, all voices) and [`TwinTDrumD6`] (`d6=True`, the hi bongo,
//! whose trigger line is also driven by the snare output through D6).
//!
//! Nodes, leaves and ports in the order of py78drums (node 7, leaf 13 and
//! port 3 only in [`TwinTDrumD6`]):
//!
//! | Node | | Leaf | Nodes | | Port | Nodes |
//! |---|---|---|---|---|---|---|
//! | 0 n0 (R11–R12, C5) | | 0 R11 | n2–n0 | | 0 D2 | a–n1 |
//! | 1 n1 (C6–C7, R16, D2 cathode) | | 1 R12 | n0–n3 | | 1 gate input | n2–GND |
//! | 2 n2 (gate input) | | 2 C5 | n0–GND | | 2 gate output | n3–GND |
//! | 3 n3 (gate output) | | 3 C6 | n2–n1 | | 3 D6 | s–t1 |
//! | 4 t1 (M253 output, R14) | | 4 C7 | n1–n3 | | | |
//! | 5 t2 (C8–R15–R13) | | 5 R16 | n1–GND | | | |
//! | 6 a (D2 anode) | | 6 R10 + VR4 | n2–n3 | | | |
//! | 7 s (snare line) | | 7 R41 | n3–GND | | | |
//! | | | 8 M253 | t1–GND | | | |
//! | | | 9 R14 | t1–GND | | | |
//! | | | 10 C8 | t1–t2 | | | |
//! | | | 11 R15 | t2–GND | | | |
//! | | | 12 R13 | t2–a | | | |
//! | | | 13 snare line (v1_oc, r_th1) | s–GND | | | |
//!
//! All leaves are joined at one [`RTypeNlRoot`]; D2, the gate (multiport:
//! input with no current, output current as a function of the input and
//! output voltages) and D6 are solved together by Newton per sample
//! (tolerance 1e-12 V, as py78drums). The voice starts at the DC operating
//! point of the gate, with C5, C6, C7 charged (no power-on transient).
//!
//! In [`TwinTDrumD6`] leaf 13 is the Thevenin of the snare front end node
//! M253 pin 5 / C22 seen by D6 (`NoiseVoices::hb_line` of the same sample);
//! with no snare it is 0 V behind [`R_LINE_IDLE`](TwinTDrumD6::R_LINE_IDLE).

use srwdf::adaptors::PortTuple;
use srwdf::elements::{Capacitor, ResistiveVoltageSource, Resistor};
use srwdf::node::WdfRoot;

use crate::devices::cd4011::{Cd4011Gate, VmOutOfRange};
use crate::devices::diode::Shockley;
use crate::devices::m253;
use crate::nlroot::{GND, NewtonSettings, NlLaw, OnePortLaw, RTypeNlRoot};

use super::TonalParams;

/// Leaves of [`TwinTDrum`], in the order of the module table.
pub type TwinTLeaves = (
    Resistor,
    Resistor,
    Capacitor,
    Capacitor,
    Capacitor,
    Resistor,
    Resistor,
    Resistor,
    ResistiveVoltageSource,
    Resistor,
    Capacitor,
    Resistor,
    Resistor,
);

/// Leaves of [`TwinTDrumD6`]: those of [`TwinTLeaves`] and the snare line.
pub type TwinTLeavesD6 = (
    Resistor,
    Resistor,
    Capacitor,
    Capacitor,
    Capacitor,
    Resistor,
    Resistor,
    Resistor,
    ResistiveVoltageSource,
    Resistor,
    Capacitor,
    Resistor,
    Resistor,
    ResistiveVoltageSource,
);

/// Access by role to the leaves of a twin-T tree, the same in both variants.
pub trait TwinTLeafAccess: PortTuple {
    /// M253 output (leaf 8).
    fn m253(&mut self) -> &mut ResistiveVoltageSource;
    /// R10 + VR4 (leaf 6).
    fn r_bias(&mut self) -> &mut Resistor;
    /// R41 (leaf 7).
    fn r41(&self) -> &Resistor;
    /// Charge C5, C6, C7 at the DC point `v` and C8 at 0 V (leaves 2, 3, 4,
    /// 10; port orientations n0–GND, n2–n1, n1–n3, t1–t2).
    fn charge(&mut self, v: f64);
}

macro_rules! impl_twin_t_leaf_access {
    ($leaves:ty) => {
        impl TwinTLeafAccess for $leaves {
            fn m253(&mut self) -> &mut ResistiveVoltageSource {
                &mut self.8
            }
            fn r_bias(&mut self) -> &mut Resistor {
                &mut self.6
            }
            fn r41(&self) -> &Resistor {
                &self.7
            }
            fn charge(&mut self, v: f64) {
                self.2.set_state(v); // C5: n0 − GND
                self.3.set_state(v); // C6: n2 − n1
                self.4.set_state(-v); // C7: n1 − n3
                self.10.set_state(0.0); // C8: t1 − t2
            }
        }
    };
}

impl_twin_t_leaf_access!(TwinTLeaves);
impl_twin_t_leaf_access!(TwinTLeavesD6);

/// A law of the twin-T ports that contains the gate.
pub trait TwinTGateLaw {
    /// The CD4011A gate.
    fn gate(&self) -> &Cd4011Gate;
}

/// Law of the three nonlinear ports of [`TwinTDrum`]: D2 on port 0, the gate
/// on ports 1 (input, no current) and 2 (output current).
#[derive(Debug, Clone, Copy)]
pub struct TwinTLaw {
    /// D2, 1N4148.
    pub d2: Shockley,
    /// CD4011A gate.
    pub gate: Cd4011Gate,
}

impl NlLaw<3> for TwinTLaw {
    #[inline]
    fn eval(&mut self, v: &[f64; 3], i: &mut [f64; 3], g: &mut [[f64; 3]; 3]) {
        let (i_d, g_d) = self.d2.eval(v[0]);
        let (i_g, g_in, g_out) = self.gate.current(v[1], v[2]);
        *i = [i_d, 0.0, i_g];
        *g = [[g_d, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, g_in, g_out]];
    }

    /// D2 (and D6) on their own Thevenin: at a gate edge they jump by several
    /// volts; the gate ports keep the previous solution.
    #[inline]
    fn predict(&self, hb: &[f64; 3], z: &[[f64; 3]; 3], i: &[f64; 3], v: &mut [f64; 3]) {
        let vth = hb[0] - (1..3).map(|c| z[0][c] * i[c]).sum::<f64>();
        v[0] = self.d2.thevenin_voltage(vth, z[0][0]);
    }
}

impl TwinTGateLaw for TwinTLaw {
    fn gate(&self) -> &Cd4011Gate {
        &self.gate
    }
}

/// Law of the four nonlinear ports of [`TwinTDrumD6`]: those of
/// [`TwinTLaw`] and D6 on port 3.
#[derive(Debug, Clone, Copy)]
pub struct TwinTLawD6 {
    /// D2, 1N4148.
    pub d2: Shockley,
    /// CD4011A gate.
    pub gate: Cd4011Gate,
    /// D6, 1N4148.
    pub d6: Shockley,
}

impl NlLaw<4> for TwinTLawD6 {
    #[inline]
    fn eval(&mut self, v: &[f64; 4], i: &mut [f64; 4], g: &mut [[f64; 4]; 4]) {
        let (i_d, g_d) = self.d2.eval(v[0]);
        let (i_g, g_in, g_out) = self.gate.current(v[1], v[2]);
        let (i_6, g_6) = self.d6.eval(v[3]);
        *i = [i_d, 0.0, i_g, i_6];
        *g = [
            [g_d, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, g_in, g_out, 0.0],
            [0.0, 0.0, 0.0, g_6],
        ];
    }

    /// D2 (and D6) on their own Thevenin: at a gate edge they jump by several
    /// volts; the gate ports keep the previous solution.
    #[inline]
    fn predict(&self, hb: &[f64; 4], z: &[[f64; 4]; 4], i: &[f64; 4], v: &mut [f64; 4]) {
        let vth = hb[0] - (1..4).map(|c| z[0][c] * i[c]).sum::<f64>();
        v[0] = self.d2.thevenin_voltage(vth, z[0][0]);
        let vth = hb[3] - (0..3).map(|c| z[3][c] * i[c]).sum::<f64>();
        v[3] = self.d6.thevenin_voltage(vth, z[3][3]);
    }
}

impl TwinTGateLaw for TwinTLawD6 {
    fn gate(&self) -> &Cd4011Gate {
        &self.gate
    }
}

/// WDF tree of [`TwinTDrum`]: 13 leaves, 7 nodes, 3 nonlinear ports.
pub type TwinTRoot = RTypeNlRoot<TwinTLeaves, TwinTLaw, 13, 7, 3, TWIN_T_CACHE>;

/// WDF tree of [`TwinTDrumD6`]: 14 leaves, 8 nodes, 4 nonlinear ports.
pub type TwinTRootD6 = RTypeNlRoot<TwinTLeavesD6, TwinTLawD6, 14, 8, 4, TWIN_T_CACHE>;

/// Junction matrix sets cached by the twin-T roots. The M253 leaf takes two
/// resistances (gate on and off); in the hi bongo the snare line also takes
/// two (the Thevenin resistance of the snare front end with its gate on and
/// off), four sets in all. A VR4 change brings new sets, which replace the
/// oldest ones.
pub const TWIN_T_CACHE: usize = 4;

/// One tonal voice without D6 (py78drums `TwinTDrum`, `d6=False`).
pub type TwinTDrum = TwinTCore<TwinTLeaves, TwinTLaw, 13, 7, 3>;

/// The hi bongo voice with D6 (py78drums `TwinTDrum`, `d6=True`).
pub type TwinTDrumD6 = TwinTCore<TwinTLeavesD6, TwinTLawD6, 14, 8, 4>;

const N0: usize = 0;
const N1: usize = 1;
const N2: usize = 2;
const N3: usize = 3;
const T1: usize = 4;
const T2: usize = 5;
const A: usize = 6;
const S: usize = 7;

/// Incidence of the 13 leaves shared by both variants.
const LEAF_NODES: [(usize, usize); 13] = [
    (N2, N0),
    (N0, N3),
    (N0, GND),
    (N2, N1),
    (N1, N3),
    (N1, GND),
    (N2, N3),
    (N3, GND),
    (T1, GND),
    (T1, GND),
    (T1, T2),
    (T2, GND),
    (T2, A),
];

/// The 13 leaves shared by both variants, at rest.
fn shared_leaves(fs: f64, p: &TonalParams) -> TwinTLeaves {
    (
        Resistor::new(p.r11),
        Resistor::new(p.r12),
        Capacitor::new(p.c5, fs),
        Capacitor::new(p.c6, fs),
        Capacitor::new(p.c7, fs),
        Resistor::new(p.r16),
        Resistor::new(TWIN_T_R10 + p.vr4),
        Resistor::new(p.r41),
        ResistiveVoltageSource::new(m253::R_OFF),
        Resistor::new(p.r14),
        Capacitor::new(p.c8, fs),
        Resistor::new(p.r15),
        Resistor::new(p.r13),
    )
}

const TWIN_T_R10: f64 = 150e3;

/// Code shared by [`TwinTDrum`] and [`TwinTDrumD6`].
pub struct TwinTCore<P, L, const NL: usize, const NN: usize, const NP: usize>
where
    P: TwinTLeafAccess,
    L: NlLaw<NP>,
{
    /// WDF tree (leaves in the order of the module table).
    pub root: RTypeNlRoot<P, L, NL, NN, NP, TWIN_T_CACHE>,
    on: bool,
    vr4: f64,
    v_dc: f64,
    v_in: f64,
    v_out: f64,
    v_n1: f64,
    i_d2: f64,
    i_d6: f64,
}

/// The tree is left out: tuples of more than 12 elements do not implement
/// `Debug` in the standard library.
impl<P, L, const NL: usize, const NN: usize, const NP: usize> std::fmt::Debug
    for TwinTCore<P, L, NL, NN, NP>
where
    P: TwinTLeafAccess,
    L: NlLaw<NP> + TwinTGateLaw + Send,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TwinTCore")
            .field("ports", &NP)
            .field("vm", &self.vm())
            .field("vr4", &self.vr4)
            .field("on", &self.on)
            .field("v_dc", &self.v_dc)
            .field("v_in", &self.v_in)
            .field("v_out", &self.v_out)
            .field("v_n1", &self.v_n1)
            .field("i_d2", &self.i_d2)
            .field("i_d6", &self.i_d6)
            .field("iter_max", &self.root.iter_max())
            .field("nonconverged", &self.root.nonconverged())
            .finish_non_exhaustive()
    }
}

impl<P, L, const NL: usize, const NN: usize, const NP: usize> TwinTCore<P, L, NL, NN, NP>
where
    P: TwinTLeafAccess,
    L: NlLaw<NP> + TwinTGateLaw + Send,
{
    /// Fixed feedback resistor R10, in series with VR4 (Ω).
    pub const R10: f64 = TWIN_T_R10;
    /// D2, D6 1N4148, LTspice `standard.dio`: saturation current (A).
    pub const D_IS: f64 = 2.52e-9;
    /// 1N4148 emission coefficient.
    pub const D_N: f64 = 1.752;
    /// kT/q at 27 °C, as LTspice (V).
    pub const VT_27C: f64 = 25.852e-3;
    /// Newton tolerance of the root (V), as py78drums.
    pub const NEWTON_TOL: f64 = 1e-12;

    fn diode() -> Shockley {
        Shockley::new(Self::D_IS, Self::D_N * Self::VT_27C)
    }

    fn build(
        leaves: P,
        leaf_nodes: [(usize, usize); NL],
        port_nodes: [(usize, usize); NP],
        law: L,
        vr4: f64,
    ) -> Self {
        let mut root = RTypeNlRoot::new(
            leaves,
            leaf_nodes,
            port_nodes,
            law,
            NewtonSettings {
                tol: Self::NEWTON_TOL,
                ..NewtonSettings::default()
            },
        );
        // Fill the matrix cache with the gate-on matrices; the gate-off ones
        // are cached by the construction.
        let m253 = root.leaves.m253();
        let r_off = m253.resistance();
        let _ = m253.set_resistance(m253::R_ON);
        root.refresh_now();
        let _ = root.leaves.m253().set_resistance(r_off);
        root.refresh_now();
        Self {
            root,
            on: false,
            vr4,
            v_dc: 0.0,
            v_in: 0.0,
            v_out: 0.0,
            v_n1: 0.0,
            i_d2: 0.0,
            i_d6: 0.0,
        }
    }

    /// Set VR4 (Ω, 0 … about 470 kΩ) at control rate: the feedback resistor
    /// becomes R10 + VR4. Larger VR4: longer decay, up to self-oscillation
    /// (bass drum: above about 189.5 kΩ).
    pub fn set_vr4(&mut self, vr4: f64) {
        self.vr4 = vr4;
        if self.root.leaves.r_bias().set_resistance(Self::R10 + vr4) {
            self.root.request_refresh();
        }
    }

    /// VR4 (Ω).
    pub fn vr4(&self) -> f64 {
        self.vr4
    }

    /// Common part of `reset`: M253 off, waves cleared, C5, C6, C7 charged
    /// at the DC point; returns the DC point. The caller sets the Newton
    /// starting point.
    fn reset_common(&mut self) -> f64 {
        if self.on {
            self.on = false;
            if self.root.leaves.m253().set_resistance(m253::R_OFF) {
                self.root.request_refresh();
            }
        }
        WdfRoot::reset(&mut self.root);
        self.root.leaves.m253().set_voltage(0.0);
        let r41 = self.root.leaves.r41().resistance();
        let v = self.root.law.gate().dc_point(r41);
        self.v_dc = v;
        self.root.leaves.charge(v);
        self.v_in = v;
        self.v_out = v;
        self.v_n1 = 0.0;
        self.i_d2 = 0.0;
        self.i_d6 = 0.0;
        v
    }

    /// M253 gate of this sample (above 0.5 V: output on).
    #[inline]
    fn set_trigger(&mut self, v_trigger: f64) {
        let on = v_trigger > m253::GATE_THRESHOLD;
        if on != self.on {
            self.on = on;
            let r = if on { m253::R_ON } else { m253::R_OFF };
            if self.root.leaves.m253().set_resistance(r) {
                self.root.request_refresh();
            }
            // Newton from the diode prediction.
            self.root.request_predict();
        }
        self.root
            .leaves
            .m253()
            .set_voltage(if on { m253::V_ON } else { 0.0 });
    }

    /// Run the root and read the outputs of this sample.
    #[inline]
    fn run(&mut self) -> f64 {
        self.root.cycle();
        let v = self.root.v_ports();
        self.v_in = v[1];
        self.v_out = v[2];
        self.v_n1 = self.root.v_nodes()[N1];
        self.i_d2 = self.root.i_ports()[0];
        self.v_out
    }

    /// DC operating point of the gate (V).
    pub fn v_dc(&self) -> f64 {
        self.v_dc
    }

    /// Gate input voltage V_n2 after the last sample (V).
    pub fn v_in(&self) -> f64 {
        self.v_in
    }

    /// Gate output voltage V_n3 after the last sample (V).
    pub fn v_out(&self) -> f64 {
        self.v_out
    }

    /// Voltage of n1 (C6–C7, D2 cathode) after the last sample (V).
    pub fn v_n1(&self) -> f64 {
        self.v_n1
    }

    /// Current of D2 after the last sample (A).
    pub fn i_d2(&self) -> f64 {
        self.i_d2
    }

    /// Gate switching voltage (V).
    pub fn vm(&self) -> f64 {
        self.root.law.gate().vm()
    }
}

impl TwinTDrum {
    /// Voice at sample rate `fs` (Hz) with the component values of `params`
    /// and gate switching voltage `vm` (V, 1.5 … 3.5), at its DC operating
    /// point.
    pub fn new(fs: f64, params: &TonalParams, vm: f64) -> Result<Self, VmOutOfRange> {
        let law = TwinTLaw {
            d2: Self::diode(),
            gate: Cd4011Gate::new(vm)?,
        };
        let mut voice = Self::build(
            shared_leaves(fs, params),
            LEAF_NODES,
            [(A, N1), (N2, GND), (N3, GND)],
            law,
            params.vr4,
        );
        voice.reset();
        Ok(voice)
    }

    /// Put the voice at its DC operating point: C5, C6, C7 charged, M253
    /// output off, D2 at 0 V (py78drums `reset`).
    pub fn reset(&mut self) {
        let v = self.reset_common();
        self.root.set_v_ports([0.0, v, v]);
    }

    /// One sample. `v_trigger`: M253 gate (above 0.5 V: output on). Returns
    /// the gate output voltage V_n3 (absolute: at rest it is
    /// [`v_dc`](Self::v_dc)).
    #[inline]
    pub fn process_sample(&mut self, v_trigger: f64) -> f64 {
        self.set_trigger(v_trigger);
        self.run()
    }
}

impl TwinTDrumD6 {
    /// Idle Thevenin resistance of the snare line (Ω): about R48 + C22 with
    /// the M253 output off (py78drums `R_LINE_IDLE`).
    pub const R_LINE_IDLE: f64 = 22e3;

    /// Hi bongo voice with D6, as [`TwinTDrum::new`].
    pub fn new(fs: f64, params: &TonalParams, vm: f64) -> Result<Self, VmOutOfRange> {
        let law = TwinTLawD6 {
            d2: Self::diode(),
            gate: Cd4011Gate::new(vm)?,
            d6: Self::diode(),
        };
        let s = shared_leaves(fs, params);
        let leaves: TwinTLeavesD6 = (
            s.0,
            s.1,
            s.2,
            s.3,
            s.4,
            s.5,
            s.6,
            s.7,
            s.8,
            s.9,
            s.10,
            s.11,
            s.12,
            ResistiveVoltageSource::new(Self::R_LINE_IDLE),
        );
        let mut leaf_nodes = [(0, 0); 14];
        leaf_nodes[..13].copy_from_slice(&LEAF_NODES);
        leaf_nodes[13] = (S, GND);
        let mut voice = Self::build(
            leaves,
            leaf_nodes,
            [(A, N1), (N2, GND), (N3, GND), (S, T1)],
            law,
            params.vr4,
        );
        voice.reset();
        Ok(voice)
    }

    /// Put the voice at its DC operating point, snare line idle.
    pub fn reset(&mut self) {
        let v = self.reset_common();
        if self.root.leaves.13.set_resistance(Self::R_LINE_IDLE) {
            self.root.request_refresh();
        }
        self.root.leaves.13.set_voltage(0.0);
        self.root.set_v_ports([0.0, v, v, 0.0]);
    }

    /// One sample. `v_trigger`: M253 gate of the hi bongo; `line`:
    /// `(v1_oc, r_th1)` of the snare front end
    /// (`NoiseVoices::hb_line` after its tick of the same sample), `None`
    /// with the snare idle (0 V behind [`R_LINE_IDLE`](Self::R_LINE_IDLE)).
    /// Returns V_n3.
    #[inline]
    pub fn process_sample(&mut self, v_trigger: f64, line: Option<(f64, f64)>) -> f64 {
        self.set_trigger(v_trigger);
        let (v_oc, r_th) = line.unwrap_or((0.0, Self::R_LINE_IDLE));
        if self.root.leaves.13.set_resistance(r_th) {
            self.root.request_refresh();
        }
        self.root.leaves.13.set_voltage(v_oc);
        let out = self.run();
        self.i_d6 = self.root.i_ports()[3];
        out
    }

    /// Current of D6 after the last sample (A), from the snare line into
    /// the hi bongo trigger line: the input of the next
    /// `NoiseVoices::tick` (`hb_i_d6`).
    pub fn i_d6(&self) -> f64 {
        self.i_d6
    }
}
