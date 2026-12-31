//! Raw ext80 results, precision control and masked exceptions. Unicorn
//! cannot seed x87 registers, so use APFloat and integer references.
use microlift::testkit::{DEFAULT_LIFT_BASE, prelude::*};
use rustc_apfloat::{Float, Round, ieee::X87DoubleExtended};

type Ext = [u64; 2];
const INT: u64 = 1 << 63;
const ONE: Ext = [INT, 0x3fff];
const INDEFINITE: Ext = [0xc000_0000_0000_0000, 0xffff];
const EXTENDED: u16 = 0x037f;
const IE: u16 = 1;
const DE: u16 = 2;
const ZE: u16 = 4;
const OE: u16 = 8;
const UE: u16 = 16;
const PE: u16 = 32;
const SF: u16 = 64;
const C1: u16 = 1 << 9;
const RC_DOWN: u16 = 1 << 10;
const RC_UP: u16 = 2 << 10;
const RC_ZERO: u16 = 3 << 10;

fn execute(jit: &mut Harness, cw: u16, a: Ext, b: Ext) -> (Ext, u16) {
    jit.ctx.rip = DEFAULT_LIFT_BASE;
    jit.ctx.rsp = jit.initial_rsp;
    jit.ctx.fpu_tag = 3;
    jit.ctx.fpu_top = 0;
    jit.ctx.fpu_sw = 0;
    jit.ctx.fpu_cw = cw;
    jit.ctx.fpr[0] = a;
    jit.ctx.fpr[1] = b;
    jit.enter();
    (jit.ctx.fpr[0], jit.ctx.fpu_sw)
}

fn compile(bytes: &[u8]) -> Harness {
    LiftTest::new(bytes).opt(Opt::Speed).compile().unwrap()
}

fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn finite(seed: &mut u64) -> Ext {
    let exponent = match next(seed) % 8 {
        0 => 0,
        1 => 1,
        2 => 0x7ffe,
        _ => next(seed) % 0x7fff,
    };
    let m = next(seed);
    [
        if exponent == 0 { m >> 1 } else { m | INT },
        exponent | next(seed) & 0x8000,
    ]
}

fn ap([m, se]: Ext) -> X87DoubleExtended {
    X87DoubleExtended::from_bits((se as u128) << 64 | m as u128)
}

#[test]
fn extended_arithmetic_matches_apfloat_across_exponent_range() {
    let mut seed = 0x31cd_e015_114b_ff23;
    for opcode in [0xc1, 0xe1, 0xc9, 0xf1] {
        let mut jit = compile(&[0xd8, opcode, 0xc3]);
        for (rc, mode) in [
            (0, Round::NearestTiesToEven),
            (RC_DOWN, Round::TowardNegative),
            (RC_UP, Round::TowardPositive),
            (RC_ZERO, Round::TowardZero),
        ] {
            for _ in 0..2048 {
                let a = finite(&mut seed);
                let b = finite(&mut seed);
                let expected = match opcode {
                    0xc1 => ap(a).add_r(ap(b), mode),
                    0xe1 => ap(a).sub_r(ap(b), mode),
                    0xc9 => ap(a).mul_r(ap(b), mode),
                    _ => ap(a).div_r(ap(b), mode),
                }
                .value
                .to_bits();
                let (actual, _) = execute(&mut jit, EXTENDED | rc, a, b);
                assert_eq!(
                    actual,
                    [expected as u64, (expected >> 64) as u64],
                    "{opcode:x} {mode:?} {a:x?} {b:x?}"
                );
            }
        }
    }
}

#[test]
fn sqrt_rounds_the_exact_integer_remainder_at_each_precision() {
    let mut jit = compile(&[0xd9, 0xfa, 0xc3]);
    let mut seed = 0x3f11_998a_142f_1189;
    for (pc, drop) in [(0, 40), (2, 11), (3, 0)] {
        for rc in [0, RC_DOWN, RC_UP, RC_ZERO] {
            for i in 0..2048 {
                let m = match i {
                    0 | 1 => INT,
                    2 | 3 => u64::MAX,
                    _ => next(&mut seed) | INT,
                };
                let e = i % 2;
                let rad = (m as u128) << (63 + e);
                let floor = rad.isqrt();
                let base = (floor >> drop) << drop;
                let inc = match rc {
                    RC_UP => rad != base * base,
                    0 if drop == 0 => rad - floor * floor > floor,
                    0 => {
                        let mid = base + (1_u128 << (drop - 1));
                        rad > mid * mid || (rad == mid * mid && (base >> drop) & 1 != 0)
                    }
                    _ => false,
                };
                let expected = base + ((inc as u128) << drop);
                let want = if expected > u64::MAX as u128 {
                    [INT, 0x4000]
                } else {
                    [expected as u64, 0x3fff]
                };
                let (got, flags) = execute(&mut jit, 0x7f | pc << 8 | rc, [m, 0x3fff + e], ONE);
                assert_eq!(got, want, "{pc} {rc} {m:x} {e}");
                assert_eq!(flags & C1 != 0, inc);
                assert_eq!(flags & PE != 0, rad != base * base);
            }
        }
    }
}

#[test]
fn tiny_subtraction_below_a_power_of_two_retains_the_guard_bit() {
    let mut sub = compile(&[0xd8, 0xe1, 0xc3]);
    let tiny = [INT + 1, 0x3fff - 65];
    assert_eq!(
        execute(&mut sub, EXTENDED, ONE, tiny),
        ([u64::MAX, 0x3ffe], PE)
    );
    assert_eq!(
        execute(&mut sub, EXTENDED | RC_DOWN, ONE, ONE),
        ([0, 0x8000], 0)
    );
}

#[test]
fn reduced_precision_rounds_once_and_preserves_extended_exponents() {
    let mut add = compile(&[0xd8, 0xc1, 0xc3]);
    for (pc, drop) in [(0, 40), (2, 11)] {
        let cw = 0x7f | pc << 8;
        let a = [INT + (1 << (drop - 1)), 0x7000];
        let tiny = [INT, 0x7000 - 100];
        let next = [INT + (1 << drop), 0x7000];
        assert_eq!(execute(&mut add, cw, a, tiny), (next, PE | C1));
        assert_eq!(execute(&mut add, cw, a, [0, 0]), ([INT, 0x7000], PE));
        assert_eq!(execute(&mut add, cw | RC_UP, a, [0, 0]), (next, PE | C1));
    }
}

#[test]
fn gradual_underflow_distinguishes_exact_and_inexact_results() {
    let mut mul = compile(&[0xd8, 0xc9, 0xc3]);
    let half = [INT, 0x3ffe];
    assert_eq!(
        execute(&mut mul, EXTENDED, [INT, 1], half),
        ([INT >> 1, 0], 0)
    );
    assert_eq!(
        execute(&mut mul, EXTENDED, [1, 0], half),
        ([0, 0], DE | UE | PE)
    );
    assert_eq!(
        execute(&mut mul, EXTENDED | RC_UP, [1, 0], half),
        ([1, 0], DE | UE | PE | C1)
    );
    assert_eq!(execute(&mut mul, EXTENDED, [INT, 0], ONE), ([INT, 1], DE));
}

/// Checked against Rosetta. A result is tiny only if it is below the smallest normal once rounded
/// to its precision with no limit on the exponent.
#[test]
fn a_result_that_rounds_up_to_the_smallest_normal_does_not_underflow() {
    let mut mul = compile(&[0xd8, 0xc9, 0xc3]);
    const SINGLE: u16 = 0x007f;
    let half = [INT, 0x3ffe];
    let below = [u64::MAX, 1];
    let largest_subnormal = [0x7fff_ff00_0000_0000, 0];
    for (cw, want) in [
        (SINGLE, ([INT, 1], PE | C1)),
        (SINGLE | RC_UP, ([INT, 1], PE | C1)),
        (SINGLE | RC_DOWN, (largest_subnormal, UE | PE)),
        // All 64 bits fit in the precision, so only the exponent's limit rounds it up.
        (EXTENDED, ([INT, 1], UE | PE | C1)),
    ] {
        assert_eq!(execute(&mut mul, cw, below, half), want, "{cw:#x}");
    }

    let mut store = compile(&[0xd9, 0x17, 0xc3]); // fst dword [rdi]
    let mut out = 0u32;
    store.ctx.rdi = &mut out as *mut _ as u64;
    let just_below = 0x3fff - 127;
    let least_normal = f32::MIN_POSITIVE.to_bits();
    for (cw, mant, want) in [
        (EXTENDED, 0xffff_ffff_ff00_0000, (least_normal, PE | C1)),
        (EXTENDED | RC_DOWN, 0xffff_ffff_ff00_0000, (least_normal - 1, UE | PE)),
        // Rounds down to 24 bits, but up to the 23 of a subnormal.
        (EXTENDED, 0xffff_ff40_0000_0000, (least_normal, UE | PE | C1)),
    ] {
        let (_, flags) = execute(&mut store, cw, [mant, just_below], ONE);
        assert_eq!((out, flags), want, "{cw:#x} {mant:#x}");
    }
}

#[test]
fn division_preserves_nan_payload_and_distinguishes_invalid_from_zero_divide() {
    let mut div = compile(&[0xd8, 0xf1, 0xc3]);
    assert_eq!(
        execute(&mut div, EXTENDED, ONE, [0, 0]),
        ([INT, 0x7fff], ZE)
    );
    assert_eq!(
        execute(&mut div, EXTENDED, [0, 0], [0, 0]),
        (INDEFINITE, IE)
    );
    assert_eq!(
        execute(&mut div, EXTENDED, [1, 0x4000], ONE),
        (INDEFINITE, IE)
    );
    let snan = [INT + 42, 0xffff];
    let quiet = [INT + (1 << 62) + 42, 0xffff];
    assert_eq!(execute(&mut div, EXTENDED, ONE, snan), (quiet, IE));
    assert_eq!(execute(&mut div, EXTENDED, quiet, ONE), (quiet, 0));
}

#[test]
fn narrowed_stores_obey_rounding_and_overflow_direction() {
    let mut store = compile(&[0xdd, 0x17, 0xc3]); // fst qword [rdi]
    let mut out = 0u64;
    store.ctx.rdi = &mut out as *mut _ as u64;
    let (_, flags) = execute(&mut store, EXTENDED | RC_DOWN, [INT, 0x7000], ONE);
    assert_eq!((out, flags), (f64::MAX.to_bits(), OE | PE));
    let (_, flags) = execute(&mut store, EXTENDED | RC_UP, [1, 0], ONE);
    assert_eq!((out, flags), (1, UE | PE | C1));
    let (_, flags) = execute(&mut store, EXTENDED | RC_UP, [INT + 1, 0x3fff], ONE);
    assert_eq!((out, flags), (1f64.to_bits() + 1, PE | C1));
}

#[test]
fn integer_stores_check_the_rounded_result_at_destination_width() {
    for (op, width) in [(0xdf, 16), (0xdb, 32)] {
        let mut store = compile(&[op, 0x1f, 0xc3]);
        let mut out = 0u64;
        store.ctx.rdi = &mut out as *mut _ as u64;
        let (_, flags) = execute(&mut store, EXTENDED, [INT, 0x3fff + width - 1], ONE);
        assert_eq!((out, flags), (1 << (width - 1), IE));
        let (_, flags) = execute(&mut store, EXTENDED, [INT + (INT >> 1), 0x3ffe], ONE);
        assert_eq!((out, flags), (1, PE | C1));
        let (_, flags) = execute(
            &mut store,
            EXTENDED | RC_ZERO,
            [INT + (INT >> 1), 0x3ffe],
            ONE,
        );
        assert_eq!((out, flags), (0, PE));
    }
}

#[test]
fn load_constants_follow_rc_without_precision_exceptions() {
    for (op, nearest, exp) in [
        (0xe9, 0xd49a_784b_cd1b_8afe, 0x4000),
        (0xea, 0xb8aa_3b29_5c17_f0bc, 0x3fff),
        (0xeb, 0xc90f_daa2_2168_c235, 0x4000),
        (0xec, 0x9a20_9a84_fbcf_f799, 0x3ffd),
        (0xed, 0xb172_17f7_d1cf_79ac, 0x3ffe),
    ] {
        let mut jit = compile(&[0xd9, op, 0xc3]);
        let floor = nearest - u64::from(op != 0xe9);
        for (rc, expected) in [
            (0, nearest),
            (RC_DOWN, floor),
            (RC_UP, floor + 1),
            (RC_ZERO, floor),
        ] {
            let (_, flags) = execute(&mut jit, rc | 0x7f, ONE, ONE);
            assert_eq!(flags, 0);
            assert_eq!(jit.ctx.fpr[7], [expected, exp]);
        }
    }
}

#[test]
fn ordered_and_quiet_compares_pop_both_operands_and_report_invalid_differently() {
    let nan = [0xc000_0000_0000_0001, 0x7fff];
    for (bytes, invalid) in [([0xde, 0xd9, 0xc3], IE), ([0xda, 0xe9, 0xc3], 0)] {
        let mut jit = compile(&bytes);
        let (_, flags) = execute(&mut jit, EXTENDED, nan, ONE);
        assert_eq!(flags, 0x4500 | invalid);
        assert_eq!((jit.ctx.fpu_top, jit.ctx.fpu_tag), (2, 0));
    }
}

#[test]
fn empty_slots_and_full_stack_produce_masked_stack_faults() {
    let out = LiftTest::new(&[0xd9, 0xfa, 0xc3]).run().ctx;
    assert_eq!(out.fpr[0], INDEFINITE);
    assert_eq!(out.fpu_sw, IE | SF);
    let out = LiftTest::new(&[0xd9, 0xe8, 0xc3])
        .reg(|c| c.fpu_tag = 0xff)
        .run()
        .ctx;
    assert_eq!(out.fpr[7], INDEFINITE);
    assert_eq!(out.fpu_sw, IE | SF | C1);
}

#[test]
fn stack_cache_tracks_free_rotation_and_reset() {
    // fld1; fldz; fxch; ffree st(0); fxam
    let out = LiftTest::new(&[
        0xd9, 0xe8, 0xd9, 0xee, 0xd9, 0xc9, 0xdd, 0xc0, 0xd9, 0xe5, 0xc3,
    ])
    .run()
    .ctx;
    assert_eq!(out.fpu_sw, 0x4100);
    assert_eq!(out.fpr[6], ONE);
    // fld1; fldz; fincstp; fchs; fdecstp; fxch
    let out = LiftTest::new(&[
        0xd9, 0xe8, 0xd9, 0xee, 0xd9, 0xf7, 0xd9, 0xe0, 0xd9, 0xf6, 0xd9, 0xc9, 0xc3,
    ])
    .run()
    .ctx;
    assert_eq!(out.fpr[6], [INT, 0xbfff]);
    assert_eq!(out.fpr[7], [0, 0]);
    let out = LiftTest::new(&[0xd9, 0xe8, 0xdb, 0xe3, 0xd9, 0xfa, 0xc3])
        .run()
        .ctx;
    assert_eq!(out.fpr[0], INDEFINITE);
}

#[test]
fn inspection_helpers_match_ieee_store_for_special_and_subnormal_values() {
    use microlift::context::{f64_bits_to_f80, f80_to_f64_bits};
    let mut store = compile(&[0xdd, 0x17, 0xc3]);
    let mut out = 0u64;
    store.ctx.rdi = &mut out as *mut _ as u64;
    for bits in [
        1,
        INT | 1,
        (1 << 52) - 1,
        f64::MAX.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        0xfff8_0000_0000_1234,
    ] {
        let (m, se) = f64_bits_to_f80(bits);
        assert_eq!(f80_to_f64_bits(m, se), bits);
        execute(&mut store, EXTENDED, [m, se as u64], ONE);
        assert_eq!(out, bits);
    }
    let mut seed = 0x62aa_c1de_9412_33db;
    for _ in 0..4096 {
        let a = finite(&mut seed);
        execute(&mut store, EXTENDED, a, ONE);
        assert_eq!(out, f80_to_f64_bits(a[0], a[1] as u16));
    }
}

#[test]
fn rounding_to_integral_preserves_negative_zero_and_uses_the_live_control_word() {
    // fldcw [rdi]; frndint
    let mut jit = compile(&[0xd9, 0x2f, 0xd9, 0xfc, 0xc3]);
    let negative_half = [INT, 0xbffe];
    for (rc, want) in [
        (RC_DOWN, [INT, 0xbfff]),
        (RC_UP, [0, 0x8000]),
        (0, [0, 0x8000]),
    ] {
        let cw = EXTENDED | rc;
        jit.ctx.rdi = &cw as *const _ as u64;
        let (out, flags) = execute(&mut jit, EXTENDED, negative_half, ONE);
        assert_eq!(out, want);
        assert_ne!(flags & PE, 0);
    }
}

#[test]
fn integer_memory_arithmetic_sign_extends_before_reverse_subtraction() {
    let mut jit = compile(&[0xde, 0x2f, 0xc3]); // fisubr word [rdi]
    let n = -2_i16;
    jit.ctx.rdi = &n as *const _ as u64;
    assert_eq!(
        execute(&mut jit, EXTENDED, ONE, ONE),
        ([0xc000_0000_0000_0000, 0xc000], 0)
    );
}

#[test]
fn precision_and_invalid_stick_until_cleared() {
    // Divide one by three, then take sqrt(-1) and inspect the status.
    let mut jit = compile(&[
        0xd8, 0xf1, 0xd9, 0xe8, 0xd9, 0xe0, 0xd9, 0xfa, 0xdf, 0xe0, 0xdb, 0xe2, 0xc3,
    ]);
    let (_, flags) = execute(&mut jit, EXTENDED, ONE, [0xc000_0000_0000_0000, 0x4000]);
    assert_eq!(jit.ctx.rax as u16 & 0x3f, PE | IE);
    assert_eq!(flags & 0x3f, 0);
}

#[test]
fn transcendental_results_retain_tiny_values_and_nan_payloads() {
    let mut exp = compile(&[0xd9, 0xf0, 0xc3]);
    assert_eq!(execute(&mut exp, EXTENDED, [1, 0], ONE).0, [1, 0]);
    let mut sin = compile(&[0xd9, 0xfe, 0xc3]);
    let qnan = [0xc000_0000_0000_0042, 0x7fff];
    assert_eq!(execute(&mut sin, EXTENDED, qnan, ONE).0, qnan);
}

#[test]
fn memory_nan_does_not_displace_a_quiet_register_nan_when_signaling() {
    let mut jit = compile(&[0xd8, 0x07, 0xc3]); // fadd dword [rdi]
    let signaling = 0x7f80_ffffu32;
    jit.ctx.rdi = &signaling as *const _ as u64;
    let quiet = [0xc000_0000_0000_0001, 0xffff];
    assert_eq!(execute(&mut jit, EXTENDED, quiet, ONE), (quiet, IE));
}

#[test]
fn stack_values_follow_runtime_control_flow_at_a_join() {
    // fld1; test eax,eax; jz done; fchs; done: fld st(0)
    let code = [
        0xd9, 0xe8, 0x85, 0xc0, 0x74, 2, 0xd9, 0xe0, 0xd9, 0xc0, 0xc3,
    ];
    for (input, se) in [(0, 0x3fff), (1, 0xbfff)] {
        let out = LiftTest::new(&code).reg(|c| c.rax = input).run().ctx;
        assert_eq!(out.fpr[6], [INT, se]);
        assert_eq!(out.fpr[7], [INT, se]);
    }
}

#[test]
fn tangent_propagates_a_quiet_nan_to_both_stack_slots() {
    let mut tan = compile(&[0xd9, 0xf2, 0xc3]);
    let nan = [0xc000_0000_0000_0123, 0x7fff];
    assert_eq!(execute(&mut tan, EXTENDED, nan, ONE), (nan, 0));
    assert_eq!(tan.ctx.fpu_top, 7);
    assert_eq!(tan.ctx.fpr[7], nan);
}

#[test]
fn log_zero_and_negative_arguments_raise_different_exceptions() {
    let mut log = compile(&[0xd9, 0xf1, 0xc3]);
    assert_eq!(execute(&mut log, EXTENDED, [0, 0], ONE).1, ZE);
    assert_eq!(log.ctx.fpr[1], [INT, 0xffff]);
    assert_eq!(execute(&mut log, EXTENDED, [INT, 0xbfff], ONE).1, IE);
    assert_eq!(log.ctx.fpr[1], INDEFINITE);
    assert_eq!(execute(&mut log, EXTENDED, ONE, ONE).1, 0);
}

#[test]
fn exponentiation_rounds_tiny_results_and_keeps_the_endpoints_exact() {
    let mut exp = compile(&[0xd9, 0xf0, 0xc3]);
    assert_eq!(
        execute(&mut exp, EXTENDED | RC_DOWN, [1, 0], ONE),
        ([0, 0], PE | DE | UE)
    );
    assert_eq!(
        execute(&mut exp, EXTENDED | RC_UP, [1, 0], ONE),
        ([1, 0], PE | DE | UE | C1)
    );
    for rc in [0, RC_DOWN, RC_UP, RC_ZERO] {
        assert_eq!(execute(&mut exp, EXTENDED | rc, ONE, ONE), (ONE, 0));
        assert_eq!(
            execute(&mut exp, EXTENDED | rc, [INT, 0xbfff], ONE),
            ([INT, 0xbffe], 0)
        );
    }
}

#[test]
fn trig_keeps_the_direction_of_tiny_corrections() {
    let tiny = [INT, 0x3fff - 100];
    let mut sin = compile(&[0xd9, 0xfe, 0xc3]);
    let mut cos = compile(&[0xd9, 0xff, 0xc3]);
    for (jit, expected) in [(&mut sin, tiny), (&mut cos, ONE)] {
        assert_eq!(execute(jit, EXTENDED, tiny, ONE), (expected, PE | C1));
        let below = [u64::MAX, expected[1] - 1];
        assert_eq!(execute(jit, EXTENDED | RC_DOWN, tiny, ONE), (below, PE));
    }
    let minus_zero = [0, 0x8000];
    assert_eq!(
        execute(&mut sin, EXTENDED, minus_zero, ONE),
        (minus_zero, 0)
    );
    assert_eq!(execute(&mut cos, EXTENDED, minus_zero, ONE), (ONE, 0));
}

#[test]
fn tangent_rounds_tiny_magnitudes_away_only_when_directed() {
    let mut tan = compile(&[0xd9, 0xf2, 0xc3]);
    for (sign, rc) in [(0, RC_UP), (0x8000, RC_DOWN)] {
        let e = (0x3fff - 100) | sign;
        let tiny = [INT, e];
        assert_eq!(execute(&mut tan, EXTENDED, tiny, ONE), (tiny, PE));
        assert_eq!(
            execute(&mut tan, EXTENDED | rc, tiny, ONE),
            ([INT + 1, e], PE | C1)
        );
        assert_eq!(
            execute(&mut tan, EXTENDED | rc, [u64::MAX, e], ONE),
            ([INT, e + 1], PE | C1)
        );
    }
    assert_eq!(
        execute(&mut tan, EXTENDED | RC_UP, [INT - 1, 0], ONE),
        ([INT, 1], DE | UE | PE | C1)
    );
}

const FPREM: [u8; 3] = [0xd9, 0xf8, 0xc3];
const C0: u16 = 1 << 8;
const C2: u16 = 1 << 10;
const C3: u16 = 1 << 14;

fn quotient_codes(q: u64) -> u16 {
    let bit = |n: u64, code: u16| if q >> n & 1 != 0 { code } else { 0 };
    bit(2, C0) | bit(1, C3) | bit(0, C1)
}

fn small_integer(n: u64) -> Ext {
    let shift = n.leading_zeros();
    [n << shift, 0x3fff + 63 - shift as u64]
}

#[test]
fn partial_remainder_reports_the_low_quotient_bits() {
    let mut prem = compile(&FPREM);
    for q in 0..=9 {
        let (got, status) = execute(
            &mut prem,
            EXTENDED,
            small_integer(3 * q + 2),
            small_integer(3),
        );
        assert_eq!((got, status), (small_integer(2), quotient_codes(q)), "{q}");
    }
    // An exact multiple leaves a zero with the sign of the dividend.
    let [m, se] = small_integer(15);
    assert_eq!(
        execute(&mut prem, EXTENDED, [m, se | 0x8000], small_integer(3)),
        ([0, 0x8000], quotient_codes(5))
    );
}

#[test]
fn remainder_is_exact_under_every_precision_and_rounding_mode() {
    let mut prem = compile(&FPREM);
    let mut seed = 0x7a21_90be_44d3_ee17;
    for cw in [
        EXTENDED,
        0x7f,
        0x27f | RC_UP,
        EXTENDED | RC_DOWN,
        0x7f | RC_ZERO,
    ] {
        for _ in 0..2048 {
            let b = finite(&mut seed);
            let [m, _] = finite(&mut seed);
            let exponent = (b[1] & 0x7fff) + next(&mut seed) % 64;
            let a = [
                m | INT,
                exponent.clamp(1, 0x7ffe) | next(&mut seed) & 0x8000,
            ];
            // A subnormal divisor can still be more than 2^63 smaller.
            if b[0] & INT == 0 {
                continue;
            }
            let want = ap(a).c_fmod(ap(b)).value.to_bits();
            let (got, status) = execute(&mut prem, cw, a, b);
            assert_eq!(got, [want as u64, (want >> 64) as u64], "{a:x?} {b:x?}");
            assert_eq!(status & !(C0 | C1 | C3), 0, "{a:x?} {b:x?}");
        }
    }
}

#[test]
fn reduction_loop_converges_on_the_exact_remainder() {
    // again: fprem; fnstsw ax; sahf; jp again
    let mut reduce = compile(&[0xd9, 0xf8, 0xdf, 0xe0, 0x9e, 0x7a, 0xf9, 0xc3]);
    let mut seed = 0x19c4_52fa_0b7d_8e63;
    for _ in 0..512 {
        let a = finite(&mut seed);
        let b = finite(&mut seed);
        let want = ap(a).c_fmod(ap(b)).value.to_bits();
        let (got, status) = execute(&mut reduce, EXTENDED, a, b);
        assert_eq!(got, [want as u64, (want >> 64) as u64], "{a:x?} {b:x?}");
        assert_eq!(status & C2, 0);
    }
}

#[test]
fn distant_exponents_reduce_partially_and_set_only_c2() {
    let mut prem = compile(&FPREM);
    let three_halves = [INT | INT >> 1, 0x3fff];
    // 2^64 = 1 mod 3/2, and 2^65 retires 33 quotient bits first.
    let (got, status) = execute(&mut prem, EXTENDED, [INT, 0x3fff + 63], three_halves);
    assert_eq!((got, status & C2), ([INT, 0x3ffe], 0));
    let (got, status) = execute(&mut prem, EXTENDED, [INT, 0x3fff + 65], three_halves);
    assert_eq!((got, status), ([INT, 0x3fff + 31], C2));
}

#[test]
fn remainder_special_operands_follow_the_masked_responses() {
    let mut prem = compile(&FPREM);
    let infinity = [INT, 0x7fff];
    let minus_zero = [0, 0x8000];
    for (a, b, want) in [
        (infinity, ONE, (INDEFINITE, IE)),
        (ONE, [0, 0], (INDEFINITE, IE)),
        ([0, 0], [0, 0], (INDEFINITE, IE)),
        (ONE, infinity, (ONE, 0)),
        (minus_zero, ONE, (minus_zero, 0)),
        ([1, 0], ONE, ([1, 0], DE)),
        ([INT, 0], ONE, ([INT, 1], DE)),
        ([INT + 5, 0x7fff], ONE, ([INT + (1 << 62) + 5, 0x7fff], IE)),
    ] {
        assert_eq!(execute(&mut prem, EXTENDED, a, b), want, "{a:x?} {b:x?}");
    }
}

#[test]
fn arctangent_of_a_tiny_ratio_rounds_below_the_ratio() {
    let mut atan = compile(&[0xd9, 0xf3, 0xc3]);
    let tiny = [INT, 0x3fff - 100];
    let below = [u64::MAX, tiny[1] - 1];
    for (cw, want) in [
        (EXTENDED, (tiny, PE | C1)),
        (EXTENDED | RC_UP, (tiny, PE | C1)),
        (EXTENDED | RC_DOWN, (below, PE)),
        // Precision control does not reach transcendentals.
        (0x7f | RC_ZERO, (below, PE)),
    ] {
        let (_, status) = execute(&mut atan, cw, ONE, tiny);
        assert_eq!((atan.ctx.fpr[1], status), want, "{cw:x}");
        assert_eq!((atan.ctx.fpu_top, atan.ctx.fpu_tag), (1, 2));
    }
    // Only an exact zero avoids the precision exception.
    assert_eq!(execute(&mut atan, EXTENDED, ONE, [0, 0]).1, 0);
    let (_, status) = execute(&mut atan, EXTENDED, [INT, 0x7ffe], [INT, 1]);
    assert_eq!((atan.ctx.fpr[1], status), ([0, 0], UE | PE));
}

#[test]
fn binary_transcendentals_fault_on_an_empty_operand() {
    for op in [0xf3, 0xf9] {
        let mut jit = compile(&[0xd9, op, 0xc3]);
        jit.ctx.fpu_tag = 1;
        jit.ctx.fpr[0] = ONE;
        jit.enter();
        assert_eq!(jit.ctx.fpr[1], INDEFINITE);
        assert_eq!((jit.ctx.fpu_sw, jit.ctx.fpu_top), (IE | SF, 1));
    }
}

const FPREM1: [u8; 3] = [0xd9, 0xf5, 0xc3];
const FSCALE: [u8; 3] = [0xd9, 0xfd, 0xc3];
const FXTRACT: [u8; 3] = [0xd9, 0xf4, 0xc3];
const INFINITY: Ext = [INT, 0x7fff];
const SIGN: u64 = 0x8000;

fn negated([m, se]: Ext) -> Ext {
    [m, se ^ SIGN]
}

#[test]
fn nearest_remainder_breaks_ties_to_an_even_quotient() {
    let mut prem = compile(&FPREM1);
    for (a, want, q) in [
        (1, small_integer(1), 0),
        (2, small_integer(2), 0), // 2/4 ties down to 0
        (3, negated(small_integer(1)), 1),
        (5, small_integer(1), 1),
        (6, negated(small_integer(2)), 2), // 6/4 ties up to 2
        (10, small_integer(2), 2),         // 10/4 ties down to 2
        (31, negated(small_integer(1)), 8),
    ] {
        let got = execute(&mut prem, EXTENDED, small_integer(a), small_integer(4));
        assert_eq!(got, (want, quotient_codes(q)), "{a}");
        let got = execute(
            &mut prem,
            EXTENDED,
            negated(small_integer(a)),
            small_integer(4),
        );
        assert_eq!(got, (negated(want), quotient_codes(q)), "-{a}");
    }
}

#[test]
fn nearest_remainder_is_exact_and_at_most_half_the_divisor() {
    let mut prem = compile(&FPREM1);
    let mut seed = 0x2f6b_1d09_c5a8_7e43;
    for cw in [EXTENDED, 0x7f | RC_UP, EXTENDED | RC_DOWN] {
        for _ in 0..4096 {
            let b = finite(&mut seed);
            if b[0] & INT == 0 {
                continue;
            }
            // Start below the divisor, where the quotient can still round to one.
            let exponent = ((b[1] & 0x7fff) + next(&mut seed) % 66).saturating_sub(2);
            let a = [
                next(&mut seed) | INT,
                exponent.clamp(1, 0x7ffe) | next(&mut seed) & SIGN,
            ];
            let want = ap(a).ieee_rem(ap(b)).value.to_bits();
            let (got, status) = execute(&mut prem, cw, a, b);
            assert_eq!(got, [want as u64, (want >> 64) as u64], "{a:x?} {b:x?}");
            assert_eq!(status & !(C0 | C1 | C3), 0, "{a:x?} {b:x?}");
        }
    }
}

#[test]
fn nearest_remainder_leaves_operands_far_below_the_divisor_alone() {
    let mut prem = compile(&FPREM1);
    let largest = [u64::MAX, 0x7ffe];
    assert_eq!(
        execute(&mut prem, EXTENDED, largest, INFINITY),
        (largest, 0)
    );
    let quarter = [u64::MAX, 0x3ffd];
    assert_eq!(execute(&mut prem, EXTENDED, quarter, ONE), (quarter, 0));
    // A partial step truncates its quotient.
    let three_halves = [INT | INT >> 1, 0x3fff];
    let got = execute(&mut prem, EXTENDED, [INT, 0x3fff + 65], three_halves);
    assert_eq!(got, ([INT, 0x3fff + 31], C2));
}

#[test]
fn scaling_truncates_the_count_and_ignores_precision_control() {
    let mut scale = compile(&FSCALE);
    let x = [u64::MAX, 0x3fff];
    let two_and_three_quarters = [0xb000_0000_0000_0000, 0x4000];
    for (count, change) in [
        (two_and_three_quarters, 2),
        (negated(two_and_three_quarters), -2),
        ([u64::MAX, 0x3ffe], 0),
        ([0, 0], 0),
    ] {
        let got = execute(&mut scale, 0x7f, x, count);
        assert_eq!(got, ([x[0], x[1].wrapping_add_signed(change)], 0));
    }
}

#[test]
fn scaling_rounds_once_when_it_leaves_the_exponent_range() {
    let mut scale = compile(&FSCALE);
    let up = small_integer(0x7fff);
    let down = negated(up);
    let largest = [u64::MAX, 0x7ffe];
    for (rc, want) in [
        (0, (INFINITY, OE | PE | C1)),
        (RC_DOWN, (largest, OE | PE)),
        (RC_ZERO, (largest, OE | PE)),
    ] {
        let got = execute(&mut scale, EXTENDED | rc, ONE, up);
        assert_eq!(got, want);
    }
    for (rc, want) in [(0, ([0, 0], UE | PE)), (RC_UP, ([1, 0], UE | PE | C1))] {
        assert_eq!(execute(&mut scale, EXTENDED | rc, ONE, down), want);
    }
    // An exact subnormal does not underflow, and scales back up exactly.
    let to_least = negated(small_integer(16445));
    assert_eq!(execute(&mut scale, EXTENDED, ONE, to_least), ([1, 0], 0));
    let back = small_integer(16445);
    assert_eq!(execute(&mut scale, EXTENDED, [1, 0], back), (ONE, DE));
    // The count is not limited to the width of an integer register.
    let huge = [INT, 0x7ffe];
    let got = execute(&mut scale, EXTENDED, [1, 0], huge);
    assert_eq!(got, (INFINITY, DE | OE | PE | C1));
}

#[test]
fn scaling_by_infinity_is_invalid_only_against_its_opposite() {
    let mut scale = compile(&FSCALE);
    let minus_zero = [0, SIGN];
    for (x, count, want) in [
        ([0, 0], INFINITY, (INDEFINITE, IE)),
        (INFINITY, negated(INFINITY), (INDEFINITE, IE)),
        (INFINITY, INFINITY, (INFINITY, 0)),
        (minus_zero, negated(INFINITY), (minus_zero, 0)),
        (negated(ONE), INFINITY, (negated(INFINITY), 0)),
        (negated(ONE), negated(INFINITY), (minus_zero, 0)),
    ] {
        let got = execute(&mut scale, EXTENDED, x, count);
        assert_eq!(got, want, "{x:x?} {count:x?}");
    }
}

#[test]
fn extraction_splits_a_value_into_exponent_and_significand() {
    let mut extract = compile(&FXTRACT);
    let nan = [INT | 1 << 62 | 5, 0x7fff];
    let minus_zero = [0, SIGN];
    for (x, exponent, significand, status) in [
        ([u64::MAX, 0xc005], small_integer(6), [u64::MAX, 0xbfff], 0),
        (ONE, [0, 0], ONE, 0),
        ([1, 0], negated(small_integer(16445)), ONE, DE),
        (minus_zero, negated(INFINITY), minus_zero, ZE),
        (negated(INFINITY), INFINITY, negated(INFINITY), 0),
        (nan, nan, nan, 0),
        ([INT | 5, 0x7fff], nan, nan, IE),
        ([1 << 62, 0x3fff], INDEFINITE, INDEFINITE, IE),
    ] {
        let got = execute(&mut extract, EXTENDED, x, ONE);
        assert_eq!(got, (exponent, status), "{x:x?}");
        assert_eq!(extract.ctx.fpr[7], significand, "{x:x?}");
        assert_eq!((extract.ctx.fpu_top, extract.ctx.fpu_tag), (7, 0x83));
    }
}

#[test]
fn extraction_fills_both_registers_with_the_indefinite_on_a_stack_fault() {
    let mut extract = compile(&FXTRACT);
    for (tag, fault) in [(0, IE | SF), (0x81, IE | SF | C1)] {
        extract.ctx.fpu_tag = tag;
        extract.ctx.fpu_top = 0;
        extract.ctx.fpu_sw = 0;
        extract.ctx.fpr[0] = ONE;
        extract.ctx.rsp = extract.initial_rsp;
        extract.ctx.rip = DEFAULT_LIFT_BASE;
        extract.enter();
        assert_eq!(extract.ctx.fpu_sw, fault);
        assert_eq!(extract.ctx.fpr[0], INDEFINITE);
        assert_eq!(extract.ctx.fpr[7], INDEFINITE);
    }
}

/// Eighteen decimal digits as packed BCD.
fn packed(digits: u64, negative: bool) -> [u8; 10] {
    let mut out = [0; 10];
    let mut rest = digits;
    for byte in &mut out[..9] {
        *byte = (rest % 10 | (rest / 10 % 10) << 4) as u8;
        rest /= 100;
    }
    out[9] = u8::from(negative) << 7;
    out
}

#[test]
fn packed_decimal_loads_exactly_and_keeps_the_sign_of_zero() {
    let mut load = compile(&[0xdf, 0x27, 0xc3]); // fbld [rdi]
    let mut seed = 0x5be0_cd19_137e_2179;
    let random = std::iter::repeat_with(|| next(&mut seed) % 10_u64.pow(18)).take(512);
    for n in [0, 1, 99, 10_u64.pow(18) - 1].into_iter().chain(random) {
        for negative in [false, true] {
            let image = packed(n, negative);
            load.ctx.rdi = image.as_ptr() as u64;
            let (_, status) = execute(&mut load, EXTENDED, ONE, ONE);
            let magnitude = if n == 0 { [0, 0] } else { small_integer(n) };
            let sign = u64::from(negative) << 15;
            assert_eq!(load.ctx.fpr[7], [magnitude[0], magnitude[1] | sign], "{n}");
            assert_eq!((status, load.ctx.fpu_top), (0, 7));
        }
    }
}

#[test]
fn packed_decimal_stores_round_to_an_integer_and_pop() {
    let mut store = compile(&[0xdf, 0x37, 0xc3]); // fbstp [rdi]
    let limit = 10_u64.pow(18);
    let mut buffer = [0_u8; 12];
    let mut seed = 0x1f83_d9ab_fb41_bd6b;
    let mut check = |cw: u16, x: Ext, want: [u8; 10], flags: u16| {
        buffer.fill(0xaa);
        store.ctx.rdi = buffer.as_mut_ptr() as u64;
        let (_, status) = execute(&mut store, cw, x, ONE);
        assert_eq!(buffer[..10], want, "{x:x?}");
        assert_eq!(buffer[10..], [0xaa; 2], "only ten bytes are written");
        assert_eq!(status, flags, "{x:x?}");
        assert_eq!((store.ctx.fpu_top, store.ctx.fpu_tag), (1, 2));
    };
    for _ in 0..512 {
        let n = next(&mut seed) % (limit - 1) + 1;
        check(EXTENDED, small_integer(n), packed(n, false), 0);
        check(EXTENDED, negated(small_integer(n)), packed(n, true), 0);
    }
    let two_and_half = [0xa000_0000_0000_0000, 0x4000];
    check(EXTENDED, two_and_half, packed(2, false), PE);
    check(EXTENDED | RC_UP, two_and_half, packed(3, false), PE | C1);
    check(
        EXTENDED | RC_DOWN,
        negated(two_and_half),
        packed(3, true),
        PE | C1,
    );
    check(EXTENDED, [0, SIGN], packed(0, true), 0);

    let indefinite = [0, 0, 0, 0, 0, 0, 0, 0xc0, 0xff, 0xff];
    // The largest value rounds out of range only when it rounds up.
    let nearly = small_integer(limit);
    let nearly = [nearly[0] - 1, nearly[1]];
    check(EXTENDED | RC_DOWN, nearly, packed(limit - 1, false), PE);
    check(EXTENDED | RC_UP, nearly, indefinite, IE);
    for x in [
        small_integer(limit),
        INFINITY,
        INDEFINITE,
        [1 << 62, 0x3fff],
    ] {
        check(EXTENDED, x, indefinite, IE);
    }
}
