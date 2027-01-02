//! `RCP*`/`RSQRT*` give the guest the bits of a hardware table, whatever its floating-point modes.
//! Entries are checked against exact integer arithmetic.

use microlift::arch::x86_64::X86_64;
use microlift::backend::ArtifactBackend;
use microlift::context::{MXCSR_RESET, mxcsr};
use microlift::core::{LifterConfig, lift_to_function};
use microlift::cranelift_codegen::isa::CallConv;
use microlift::testkit::prelude::*;

const INFINITY: u32 = 0x7F80_0000;
const INDEFINITE: u32 = 0xFFC0_0000;
const SIGN: u32 = 0x8000_0000;
const BIAS: u32 = 127;

/// Estimate `ecx` groups of singles from `[rdi]` into `[rsi]`.
const RCPPS: &[u8] = &[
    0x0F, 0x10, 0x07, // movups xmm0, [rdi]
    0x0F, 0x53, 0xC8, // rcpps xmm1, xmm0
    0x0F, 0x11, 0x0E, // movups [rsi], xmm1
    0x48, 0x83, 0xC7, 0x10, // add rdi, 16
    0x48, 0x83, 0xC6, 0x10, // add rsi, 16
    0xFF, 0xC9, // dec ecx
    0x75, 0xEB, // jnz
    0xC3,
];
const RCPSS: &[u8] = &[
    0xF3, 0x0F, 0x10, 0x07, // movss xmm0, [rdi]
    0xF3, 0x0F, 0x53, 0xC8, // rcpss xmm1, xmm0
    0xF3, 0x0F, 0x11, 0x0E, // movss [rsi], xmm1
    0x48, 0x83, 0xC7, 0x04, // add rdi, 4
    0x48, 0x83, 0xC6, 0x04, // add rsi, 4
    0xFF, 0xC9, // dec ecx
    0x75, 0xE8, // jnz
    0xC3,
];
const PACKED_OPCODE: usize = 4;
const SCALAR_OPCODE: usize = 6;
const RSQRT_OPCODE: u8 = 0x52;

#[derive(Clone, Copy, Debug)]
enum Estimate {
    Reciprocal,
    ReciprocalSquareRoot,
}
use Estimate::*;

/// The packed and the scalar loop, each with the singles it takes at a time.
fn programs(estimate: Estimate) -> [(Vec<u8>, usize); 2] {
    [(RCPPS, PACKED_OPCODE, 4), (RCPSS, SCALAR_OPCODE, 1)].map(|(bytes, opcode, lanes)| {
        let mut bytes = bytes.to_vec();
        if let ReciprocalSquareRoot = estimate {
            bytes[opcode] = RSQRT_OPCODE;
        }
        (bytes, lanes)
    })
}

#[track_caller]
fn check(estimate: Estimate, environment: FpEnvironment, control: u32, cases: &[(u32, u32)]) {
    let mut inputs: Vec<u32> = cases.iter().map(|case| case.0).collect();
    inputs.resize(cases.len().next_multiple_of(4), 0);
    for (bytes, lanes) in programs(estimate) {
        for vector in [false, true] {
            let mut results = vec![0u32; inputs.len()];
            LiftTest::new(&bytes)
                .vector_xmm(vector)
                .fp_environment(environment)
                .reg(|c| {
                    c.rdi = inputs.as_ptr() as u64;
                    c.rsi = results.as_mut_ptr() as u64;
                    c.rcx = (inputs.len() / lanes) as u64;
                    c.mxcsr = control;
                })
                .run();
            for (&(input, want), got) in cases.iter().zip(&results) {
                assert_eq!(
                    *got, want,
                    "{estimate:?} of {input:#010x}: {got:#010x}, not {want:#010x} \
                     (lanes={lanes}, vector={vector}, {environment:?}, mxcsr={control:#x})"
                );
            }
        }
    }
}

/// Each entry's interval at both of its ends, in the lowest, a middle and the highest exponent with a normal result.
fn reciprocal_entries() -> Vec<(u32, u32)> {
    let mut cases = Vec::new();
    for index in 0..2048u32 {
        // `2^13 / middle`, where `middle / 2^12` is the interval's, as a 13-bit significand.
        let middle = 2 * index + 4097;
        let significand = ((1 << 26) / middle).div_ceil(2);
        for exponent in [1, BIAS, 2 * BIAS - 2] {
            let bits = exponent << 23 | index << 12;
            let want = ((2 * BIAS - 1 - exponent) << 23) + ((significand - 4096) << 11);
            cases.extend([(bits, want), (bits | SIGN | 0xFFF, want | SIGN)]);
        }
    }
    cases
}

fn reciprocal_square_root_entries() -> Vec<(u32, u32)> {
    let mut cases = Vec::new();
    for index in 0..1024u32 {
        let middle = u64::from(2 * index + 2049);
        for exponent in [1, 2, BIAS, BIAS + 1, 2 * BIAS - 1, 2 * BIAS] {
            // Twice `2^13 / sqrt(middle / 2^11)`, over the square root of two when the exponent is odd.
            let odd = (exponent + BIAS) % 2;
            let doubled = ((1u64 << (39 - odd)) / middle).isqrt() as u32;
            let significand = doubled.div_ceil(2);
            let bits = exponent << 23 | index << 13;
            let want = (((3 * BIAS - 2 + odd - exponent) / 2) << 23) + ((significand - 4096) << 11);
            cases.extend([(bits, want), (bits | 0x1FFF, want)]);
        }
    }
    cases
}

fn environments() -> Vec<FpEnvironment> {
    let mut environments = vec![FpEnvironment::Emulated];
    let host = FpEnvironment::host();
    if host.is_native() {
        environments.push(host);
    }
    environments
}

#[test]
fn every_entry_is_exact_under_every_floating_point_mode() {
    let flush = 1 << mxcsr::DAZ | 1 << mxcsr::FTZ;
    let reciprocals = reciprocal_entries();
    let square_roots = reciprocal_square_root_entries();
    for environment in environments() {
        for rounding in [
            0,
            1 << mxcsr::RC_DOWN,
            1 << mxcsr::RC_UP,
            1 << mxcsr::RC_DOWN | 1 << mxcsr::RC_UP,
        ] {
            for control in [MXCSR_RESET | rounding, MXCSR_RESET | rounding | flush] {
                check(Reciprocal, environment, control, &reciprocals);
                check(ReciprocalSquareRoot, environment, control, &square_roots);
            }
        }
    }
}

/// Entries read off Rosetta 2, the second the one closest below a halfway point.
#[test]
fn known_entries_match_rosetta() {
    let environment = FpEnvironment::Emulated;
    let reciprocals = [(1f32, 0x3F7F_F000), (1.96875, 0x3F02_0000)];
    let reciprocals = reciprocals.map(|(x, want)| (x.to_bits(), want));
    check(Reciprocal, environment, MXCSR_RESET, &reciprocals);
    let one = [(1f32.to_bits(), 0x3F7F_F000)];
    check(ReciprocalSquareRoot, environment, MXCSR_RESET, &one);
}

#[test]
fn operands_without_an_entry_have_fixed_results() {
    let shared = [
        (0, INFINITY),
        (SIGN, SIGN | INFINITY),
        (0x007F_FFFF, INFINITY), // subnormals count as zero, DAZ or not
        (0x8000_0001, SIGN | INFINITY),
        (INFINITY, 0),
        (0x7FC0_1234, 0x7FC0_1234),
        (0xFF80_0001, 0xFFC0_0001), // a signaling NaN is quieted
    ];
    let reciprocal = [
        (SIGN | INFINITY, SIGN),
        (0x7E80_0000, 0), // 2^126, whose reciprocal is subnormal
        (0xFF7F_FFFF, SIGN),
    ];
    let square_root = [
        (SIGN | INFINITY, INDEFINITE),
        (0xBF80_0000, INDEFINITE),
        (0x8080_0000, INDEFINITE),
    ];
    for environment in environments() {
        check(
            Reciprocal,
            environment,
            MXCSR_RESET,
            &[&shared[..], &reciprocal].concat(),
        );
        check(
            ReciprocalSquareRoot,
            environment,
            MXCSR_RESET,
            &[&shared[..], &square_root].concat(),
        );
    }
}

/// The vector form is lowered by `sse_vec_equiv_tests`, for the targets that have one.
#[test]
fn estimates_lower_on_every_target() {
    for triple in [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "riscv64gc-unknown-linux-gnu",
    ] {
        for (bytes, _) in [programs(Reciprocal), programs(ReciprocalSquareRoot)].concat() {
            let mut func =
                lift_to_function::<X86_64>(&bytes, 0x1000, LifterConfig::default()).expect("lift");
            func.signature.call_conv = CallConv::SystemV;
            ArtifactBackend::compile_to_raw(func, Some(triple), None)
                .unwrap_or_else(|e| panic!("{bytes:02x?} failed to lower for {triple}: {e:?}"));
        }
    }
}
