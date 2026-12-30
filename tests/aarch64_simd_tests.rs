//! Compare split and packed register files, with an independent A64 oracle when enabled.
use microlift::arch::aarch64::{Aarch64, context::Aarch64RegisterContext as Context};
use microlift::backend::CraneliftBackend;
use microlift::core::fpenv::FpEnvironment;
use microlift::core::{LifterConfig, lift_to_code, specialize::Specialization};
use microlift::cranelift_codegen::settings;
use microlift::runtime::{Translation, enter};
use microlift::testkit::EXIT_TRAMPOLINE;

const QC: u32 = 1 << 27;
const BASE: u64 = 0x1000;
const RET: u32 = 0xd65f_03c0;

fn run(words: &[u32], ctx: Context, packed: bool) -> Context {
    run_in(words, ctx, packed, FpEnvironment::Emulated)
}

fn run_in(words: &[u32], mut ctx: Context, packed: bool, fp_environment: FpEnvironment) -> Context {
    let mut flags = settings::builder();
    fp_environment.configure(&mut flags);
    let flags = settings::Flags::new(flags);
    let isa = CraneliftBackend::native_isa(flags.clone(), &[]).unwrap();
    let config = LifterConfig {
        fp_environment,
        use_vector_xmm: packed,
        eliminate_dead_flags: true,
        // The split lift is the reference, so nothing in it is left to the host.
        specialization: if packed {
            Specialization::for_isa(&*isa)
        } else {
            Specialization::generic()
        },
        ..Default::default()
    };
    let bytes: Vec<_> = words
        .iter()
        .copied()
        .chain([RET])
        .flat_map(u32::to_le_bytes)
        .collect();
    let code = lift_to_code::<Aarch64>(&bytes, BASE, config).unwrap();
    let backend = CraneliftBackend::with_flags(flags, &[]).unwrap();
    let translation = Translation::compile_with(code, BASE, backend).unwrap();
    ctx.pc = BASE;
    ctx.x[30] = EXIT_TRAMPOLINE;
    unsafe { enter(&translation, &mut ctx) };
    assert_eq!(ctx.pc, EXIT_TRAMPOLINE);
    ctx
}

fn check(word: u32) {
    let mut input = Context::new();
    input.v[0] = [0x1234_5678_9abc_def0, 0x8765_4321_fedc_ba98];
    input.v[1] = [0x8000_ff00_0000_0000, 0xffff_7ffe_0135_cd02];
    input.v[2] = [0x7fff_0033_4412_3456, 0x80ff_1234_fe96_77f8];
    check_from(word, input);
}

/// Compare everything `word` can write besides memory, from `input`.
fn check_from(word: u32, input: Context) {
    let split = run(&[word], input, false);
    let packed = run(&[word], input, true);
    assert_eq!(split.v, packed.v, "{word:08x}");
    assert_eq!(split.x, packed.x, "{word:08x}");
    assert_eq!(split.fpsr, packed.fpsr);
    assert_eq!(split.v[1..], input.v[1..]);
    if cfg!(target_arch = "aarch64") {
        let native = run_in(&[word], input, true, FpEnvironment::Native { afp: false });
        assert_eq!(split.v, native.v, "{word:08x} on the host's FPCR");
        assert_eq!(split.x, native.x, "{word:08x} on the host's FPCR");
        assert_eq!(
            (split.n, split.z, split.c, split.vf),
            (native.n, native.z, native.c, native.vf)
        );
    }
    #[cfg(feature = "unicorn-oracle")]
    {
        use unicorn_engine::{Arch, Mode, Prot, RegisterARM64 as Reg, Unicorn};
        let mut uc = Unicorn::new(Arch::ARM64, Mode::ARM).unwrap();
        uc.ctl_set_cpu_model(unicorn_engine::Arm64CpuModel::MAX as i32)
            .unwrap();
        uc.mem_map(BASE, 4096, Prot::ALL).unwrap();
        uc.mem_write(BASE, &word.to_le_bytes()).unwrap();
        for (reg, v) in [Reg::Q0, Reg::Q1, Reg::Q2].into_iter().zip(input.v) {
            uc.reg_write_long(reg, &v.map(u64::to_le_bytes).concat())
                .unwrap();
        }
        for (reg, x) in [Reg::X0, Reg::X1, Reg::X2].into_iter().zip(input.x) {
            uc.reg_write(reg, x).unwrap();
        }
        uc.reg_write(Reg::FPCR, u64::from(input.fpcr)).unwrap();
        uc.reg_write(Reg::NZCV, 0).unwrap();
        uc.emu_start(BASE, BASE + 4, 0, 1).unwrap();
        assert_eq!(split.x[0], uc.reg_read(Reg::X0).unwrap(), "{word:08x} x0");
        let flags = [split.n, split.z, split.c, split.vf];
        let nzcv = uc.reg_read(Reg::NZCV).unwrap() >> 28;
        let want = [3, 2, 1, 0].map(|bit| (nzcv >> bit & 1) as u8);
        assert_eq!(flags, want, "{word:08x} {:x?} nzcv", &input.v[..3]);
        let fpsr = uc.reg_read(Reg::FPSR).unwrap() as u32;
        assert_eq!(split.fpsr & QC, fpsr & QC, "{word:08x} QC");
        let want = uc.reg_read_long(Reg::Q0).unwrap();
        assert_eq!(
            split.v[0].map(u64::to_le_bytes).concat(),
            want.to_vec(),
            "{word:08x} {:x?}",
            &input.v[..3]
        );
    }
}

macro_rules! simd_cases {
    ($($name:ident: $word:expr,)*) => {
        const SIMD_WORDS: &[u32] = &[$($word,)*];
        $(
        #[test]
        fn $name() {check($word);}
    )* };
}

/// Values around which rounding, comparison and NaN selection change, quiet and
/// signaling NaNs included.
const DOUBLES: [u64; 22] = [
    0,
    0x8000_0000_0000_0000,
    0x3ff0_0000_0000_0000, // 1
    0x3fe0_0000_0000_0000, // 0.5
    0xbfe0_0000_0000_0000,
    0x3fdf_ffff_ffff_ffff, // The last value below 0.5.
    0x3ff8_0000_0000_0000, // 1.5
    0x4004_0000_0000_0000, // 2.5
    0xc004_0000_0000_0000,
    0xc00c_cccc_cccc_cccd, // -3.6
    0x41df_ffff_ffe0_0000, // 2^31 - 0.5
    0x4330_0000_0000_0001, // 2^52 + 1
    0x43e0_0000_0000_0000, // 2^63
    0xc3f0_0000_0000_0000, // -2^64
    0x7fef_ffff_ffff_ffff, // The largest finite value.
    0x0000_0000_0000_0123, // Denormal.
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_0000_0000_0123,
    0xfff8_0000_0000_0456,
    0x7ff0_0000_0000_0789, // Signaling.
    0xfff0_0000_0000_0abc,
];

const SINGLES: [u32; 20] = [
    0,
    0x8000_0000,
    0x3f80_0000, // 1
    0x3f00_0000, // 0.5
    0xbf00_0000,
    0x3eff_ffff, // The last value below 0.5.
    0x3fc0_0000, // 1.5
    0xc020_0000, // -2.5
    0xc066_6666, // -3.6
    0x4b00_0001, // 2^23 + 1
    0x4f00_0000, // 2^31
    0xdf80_0000, // -2^64
    0x7f7f_ffff, // The largest finite value.
    0x0000_0123, // Denormal.
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0123,
    0xffc0_0456,
    0x7f80_0789, // Signaling.
    0xff80_0abc,
];

/// Run `word` over every pair of special values, in lanes of its width.
fn check_floats(word: u32, double: bool) {
    let count = if double { DOUBLES.len() } else { SINGLES.len() };
    let register = |from: usize| {
        if double {
            [DOUBLES[from % count], DOUBLES[(from + 1) % count]]
        } else {
            let pair = |i: usize| {
                u64::from(SINGLES[(from + i) % count])
                    | u64::from(SINGLES[(from + i + 1) % count]) << 32
            };
            [pair(0), pair(2)]
        }
    };
    for i in 0..count {
        for j in 0..count {
            let mut input = Context::new();
            input.v[0] = register(i + j);
            input.v[1] = register(i);
            input.v[2] = register(j);
            input.x[1] = i as u64 * 0x0123_4567_89ab_cdef;
            check_from(word, input);
        }
    }
}

macro_rules! float_cases {
    ($($name:ident: $double:literal, $($word:expr),+;)*) => {
        const FLOAT_WORDS: &[u32] = &[$($($word,)+)*];
        $(
        #[test]
        fn $name() { $(check_floats($word, $double);)+ }
    )* };
}

float_cases! {
    // fmadd, fmsub, fnmadd, fnmsub d0,d1,d2,d0
    fused_doubles: true, 0x1f42_0020, 0x1f42_8020, 0x1f62_0020, 0x1f62_8020;
    fused_singles: false, 0x1f02_0020, 0x1f02_8020, 0x1f22_0020, 0x1f22_8020;
    // fmla, fmls v0.2d,v1.2d,v2.2d; fmla v0.2d,v1.2d,v2.d[1]
    fused_double_lanes: true, 0x4e62_cc20, 0x4ee2_cc20, 0x4fc2_1820;
    // fmla, fmls v0.4s,v1.4s,v2.4s; fmls v0.2s,v1.2s,v2.s[3]
    fused_single_lanes: false, 0x4e22_cc20, 0x4ea2_cc20, 0x0fa2_5820;
    // fmaxnm, fminnm, fmax, fmin d0,d1,d2; fabd d0,d1,d2
    double_minima_and_differences:
        true, 0x1e62_6820, 0x1e62_7820, 0x1e62_4820, 0x1e62_5820, 0x7ee2_d420;
    // fmaxnm, fminnm, fmax, fmin, fabd v0.4s,v1.4s,v2.4s
    single_minima_and_differences:
        false, 0x4e22_c420, 0x4ea2_c420, 0x4e22_f420, 0x4ea2_f420, 0x6ea2_d420;
    // faddp, fmaxnmp, fminnmp, fmaxp, fminp v0.4s,v1.4s,v2.4s
    pairwise_single_lanes:
        false, 0x6e22_d420, 0x6e22_c420, 0x6ea2_c420, 0x6e22_f420, 0x6ea2_f420;
    // faddp, fmaxnmp, fminnmp, fmaxp, fminp d0,v1.2d
    pairwise_doubles:
        true, 0x7e70_d820, 0x7e70_c820, 0x7ef0_c820, 0x7e70_f820, 0x7ef0_f820;
    // fmaxnmv, fminnmv, fmaxv, fminv s0,v1.4s
    across_single_lanes: false, 0x6e30_c820, 0x6eb0_c820, 0x6e30_f820, 0x6eb0_f820;
    // fcmeq, fcmge, fcmgt, facge, facgt v0.2d,v1.2d,v2.2d; fcmle, fcmlt v0.2d,v1.2d,#0
    double_lane_comparisons: true,
        0x4e62_e420, 0x6e62_e420, 0x6ee2_e420, 0x6e62_ec20, 0x6ee2_ec20, 0x6ee0_d820, 0x4ee0_e820;
    // fcmeq, fcmge, fcmgt v0.4s,v1.4s,#0; fcmgt s0,s1,s2
    single_lane_comparisons: false, 0x4ea0_d820, 0x6ea0_c820, 0x4ea0_c820, 0x7ea2_e420;
    // fccmp d1,d2,#5,eq; fccmp d1,d2,#10,ne; fccmpe d1,d2,#0,ge
    conditional_double_comparisons: true, 0x1e62_0425, 0x1e62_142a, 0x1e62_a430;
    // fccmp s1,s2,#15,vc
    conditional_single_comparisons: false, 0x1e22_742f;
    // frintn, frintp, frintm, frintz, frinta, frintx, frinti d0,d1
    double_rounding: true,
        0x1e64_4020, 0x1e64_c020, 0x1e65_4020, 0x1e65_c020, 0x1e66_4020, 0x1e67_4020, 0x1e67_c020;
    // frintn, frintm, frinta, frintx, frinti v0.4s,v1.4s
    single_rounding:
        false, 0x4e21_8820, 0x4e21_9820, 0x6e21_8820, 0x6e21_9820, 0x6ea1_9820;
    // fcvtns, fcvtps, fcvtms, fcvtzs, fcvtas x0,d1; fcvtas w0,d1
    double_to_signed:
        true, 0x9e60_0020, 0x9e68_0020, 0x9e70_0020, 0x9e78_0020, 0x9e64_0020, 0x1e64_0020;
    // fcvtnu, fcvtpu, fcvtmu, fcvtzu, fcvtau w0,d1; fcvtau x0,d1
    double_to_unsigned:
        true, 0x1e61_0020, 0x1e69_0020, 0x1e71_0020, 0x1e79_0020, 0x1e65_0020, 0x9e65_0020;
    // fcvtps w0,s1; fcvtmu x0,s1; fcvtas x0,s1; fcvtms v0.4s,v1.4s
    single_to_integer: false, 0x1e28_0020, 0x9e31_0020, 0x9e24_0020, 0x4e21_b820;
    // fcvtzs w0,d1,#8; fcvtzu x0,d1,#64; fcvtzs v0.2d,v1.2d,#33
    double_to_fixed_point: true, 0x1e58_e020, 0x9e59_0020, 0x4f5f_fc20;
    // fcvtzs x0,s1,#12; fcvtzu v0.4s,v1.4s,#32
    single_to_fixed_point: false, 0x9e18_d020, 0x6f20_fc20;
    // scvtf d0,w1,#16; ucvtf d0,x1,#64; scvtf s0,x1,#3; ucvtf v0.2d,v1.2d,#5
    fixed_point_to_float: true, 0x1e42_c020, 0x9e43_0020, 0x9e02_f420, 0x6f7b_e420;
    // fcvtl, fcvtl2 v0.2d,v1; faddp s0,v1.2s
    widening_conversion: false, 0x0e61_7820, 0x4e61_7820, 0x7e30_d820;
    // fcvtn, fcvtn2 v0,v1.2d
    narrowing_conversion: true, 0x0e61_6820, 0x4e61_6820;
}

fn singles(lanes: [u32; 4]) -> [u64; 2] {
    let [a, b, c, d] = lanes.map(u64::from);
    [a | b << 32, c | d << 32]
}

// Apple Clang -O3 -ffast-math -mrecip=all. Expected bits from AArch64 hardware.
#[test]
fn vector_division_refines_the_estimate_twice() {
    let mut ctx = Context::new();
    ctx.v[0] = singles([3.0, 7.0, 5.0, -11.0].map(f32::to_bits));
    ctx.v[1] = singles([7.0, -11.0, 3.0, 13.0].map(f32::to_bits));
    let words = [
        0x4ea1_d822,
        0x4e22_fc23,
        0x6e23_dc42,
        0x4e22_fc21,
        0x6e20_dc40,
        0x6e21_dc00,
    ];
    let expected = singles([0x3edb_6db7, 0xbf22_e8ba, 0x3fd5_5555, 0xbf58_9d89]);
    for packed in [false, true] {
        assert_eq!(run(&words, ctx, packed).v[0], expected);
    }
}

#[test]
fn scalar_double_reciprocal_refines_the_estimate_three_times() {
    let mut ctx = Context::new();
    ctx.v[0] = [7.0f64.to_bits(), u64::MAX];
    let words = [
        0x5ee1_d801,
        0x5e61_fc02,
        0x1e62_0821,
        0x5e61_fc02,
        0x1e62_0821,
        0x5e61_fc00,
        0x1e60_0820,
    ];
    for packed in [false, true] {
        assert_eq!(run(&words, ctx, packed).v[0], [0x3fc2_4924_9249_2492, 0]);
    }
}

#[test]
fn vector_square_root_refines_and_preserves_signed_zero() {
    let mut ctx = Context::new();
    ctx.v[0] = singles([3.0, 7.0, 0.0, -0.0].map(f32::to_bits));
    let words = [
        0x6ea1_d801,
        0x6e21_dc22,
        0x4ea2_fc02,
        0x6e22_dc21,
        0x6e21_dc22,
        0x4ea2_fc02,
        0x6e21_dc01,
        0x6e22_dc21,
        0x4ea0_d802,
        0x6ee2_1c20,
    ];
    let expected = singles([0x3fdd_b3d7, 0x4029_53fd, 0, 0x8000_0000]);
    for packed in [false, true] {
        assert_eq!(run(&words, ctx, packed).v[0], expected);
    }
}

#[test]
fn estimates_normalize_subnormal_inputs_and_shift_subnormal_outputs() {
    let mut ctx = Context::new();
    ctx.v[1] = singles([0x001f_ffff, 0x0020_0000, 0x7e80_0000, 0x7f00_0000]);
    check_from(0x4ea1_d820, ctx); // frecpe v0.4s,v1.4s
    let out = run(&[0x4ea1_d820], ctx, true);
    assert_eq!(
        out.v[0],
        singles([0x7f80_0000, 0x7f7f_8000, 0x007f_c000, 0x003f_e000])
    );
    ctx.v[1] = [1, 2];
    check_from(0x6ee1_d820, ctx); // frsqrte v0.2d,v1.2d
    ctx.v[1] = [0x8000_0000_0000_0001, 0];
    check_from(0x5ee1_f820, ctx); // frecpx d0,d1
    assert_eq!(
        run(&[0x5ee1_f820], ctx, true).v[0],
        [0xffe0_0000_0000_0000, 0]
    );
}

#[test]
fn unsigned_estimates_saturate_below_their_respective_domains() {
    let mut ctx = Context::new();
    ctx.v[1] = singles([0x3fff_ffff, 0x4000_0000, 0x7fff_ffff, 0x8000_0000]);
    for (word, expected) in [
        (0x4ea1_c820, [u32::MAX, u32::MAX, u32::MAX, 0xff80_0000]),
        (
            0x6ea1_c820,
            [u32::MAX, 0xff80_0000, 0xb500_0000, 0xb480_0000],
        ),
    ] {
        check_from(word, ctx);
        assert_eq!(run(&[word], ctx, true).v[0], singles(expected));
    }
}

#[test]
fn reciprocal_step_fuses_cancellation_and_negates_the_first_nan() {
    let mut ctx = Context::new();
    // (1 + 2^-23) * (2 - 2^-22) rounds to 2 before subtraction if unfused.
    ctx.v[1] = singles([0x3f80_0001, 0x7fc0_0123, 0x7fc0_0123, 0xff80_0456]);
    ctx.v[2] = singles([0x3fff_fffe, 0, 0x7f80_0456, 0xff80_0123]);
    check_from(0x4e22_fc20, ctx);
    let out = run(&[0x4e22_fc20], ctx, true);
    assert_eq!(
        out.v[0],
        singles([0x2900_0000, 0xffc0_0123, 0x7fc0_0456, 0x7fc0_0456])
    );
}

#[test]
fn refinement_steps_and_extended_multiply_define_zero_times_infinity() {
    let mut ctx = Context::new();
    ctx.v[1] = singles([0, 0x8000_0000, 0xff80_0000, 0x7f80_0000]);
    ctx.v[2] = singles([0x7f80_0000, 0x7f80_0000, 0x8000_0000, 0x8000_0000]);
    for (word, result) in [
        (0x4e22_fc20, [2.0; 4]),               // frecps
        (0x4ea2_fc20, [1.5; 4]),               // frsqrts
        (0x4e22_dc20, [2.0, -2.0, 2.0, -2.0]), // fmulx
    ] {
        check_from(word, ctx);
        assert_eq!(
            run(&[word], ctx, false).v[0],
            singles(result.map(f32::to_bits))
        );
    }
}

#[test]
fn reciprocal_square_root_step_avoids_intermediate_overflow_and_underflow() {
    let mut ctx = Context::new();
    ctx.v[1] = [2.0f64.to_bits(), 1];
    ctx.v[2] = [f64::MAX.to_bits(); 2];
    check_from(0x4ee2_fc20, ctx);
    let out = run(&[0x4ee2_fc20], ctx, true); // frsqrts v0.2d,v1.2d,v2.2d
    assert_eq!(out.v[0], [(-f64::MAX).to_bits(), 1.5f64.to_bits() - 2]);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn native_estimates_obey_rounding_flush_and_default_nan_and_merge_sticky_flags() {
    use microlift::core::fpenv::{fpcr, fpsr};
    let mut ctx = Context::new();
    ctx.fpsr = QC;
    ctx.v[1] = singles([1, 0x8000_0001, 0x7f7f_ffff, 0xff80_0123]);
    let env = FpEnvironment::Native { afp: false };
    let words = [0x4ea1_d820, 0xd53b_4420]; // frecpe v0.4s,v1.4s; mrs x0,fpsr
    ctx.fpcr = 1 << fpcr::RM;
    let out = run_in(&words, ctx, true, env);
    assert_eq!(
        out.v[0],
        singles([0x7f7f_ffff, 0xff80_0000, 0x0020_0000, 0xffc0_0123])
    );
    assert_eq!(
        out.fpsr,
        QC | 1 << fpsr::OFC | 1 << fpsr::IXC | 1 << fpsr::IOC
    );
    assert_eq!(out.x[0], u64::from(out.fpsr));

    const DN: u32 = 1 << 25;
    ctx.fpcr = DN | 1 << fpcr::FZ;
    let out = run_in(&words, ctx, false, env);
    assert_eq!(
        out.v[0],
        singles([0x7f80_0000, 0xff80_0000, 0, 0x7fc0_0000])
    );
    assert_eq!(
        out.fpsr,
        QC | 1 << fpsr::IDC | 1 << fpsr::DZC | 1 << fpsr::UFC | 1 << fpsr::IOC
    );
    assert_eq!(out.x[0], u64::from(out.fpsr));
}

#[test]
fn rounding_by_fpcr_follows_every_mode() {
    for mode in 0..4u32 {
        for bits in DOUBLES {
            let mut input = Context::new();
            input.fpcr = mode << 22;
            input.v[1] = [bits, 0];
            check_from(0x1e67_c020, input); // frinti d0,d1
        }
    }
}

#[test]
fn checksums_match_their_check_values() {
    let mut ctx = Context::new();
    let digits = *b"12345678";
    ctx.x[1] = u64::from_le_bytes(digits);
    ctx.x[2] = u64::from(b'9');
    // crc32x w0,w0,x1; crc32b w0,w0,w2, and the Castagnoli forms.
    for (words, want) in [
        ([0x9ac1_4c00, 0x1ac2_4000], 0xcbf4_3926u32),
        ([0x9ac1_5c00, 0x1ac2_5000], 0xe306_9283),
    ] {
        ctx.x[0] = u64::from(u32::MAX);
        let out = run(&words, ctx, false);
        assert_eq!(out.x[0], u64::from(!want));
    }
    for word in [0x1ac2_4420, 0x1ac2_4820, 0x1ac2_5420, 0x1ac2_5820] {
        // crc32h, crc32w, crc32ch, crc32cw w0,w1,w2
        ctx.x[2] = 0xfeed_face_dead_beef;
        check_from(word, ctx);
    }
}

#[test]
fn acquire_and_release_with_an_offset_reach_the_right_bytes() {
    let mut data = [0x1111_1111_1111_1111u64, 0x8877_6655_4433_2211, 0];
    let mut ctx = Context::new();
    ctx.x[0] = data.as_mut_ptr() as u64 + 16;
    ctx.x[4] = 0xabcd;
    // ldapur x1,[x0,#-8]; ldapurb w2,[x0,#-1]; ldapursb x3,[x0,#-1]; stlurh w4,[x0,#2]
    let words = [0xd95f_8001, 0x195f_f002, 0x199f_f003, 0x5900_2004];
    let out = run(&words, ctx, false);
    assert_eq!(out.x[1], 0x8877_6655_4433_2211);
    assert_eq!((out.x[2], out.x[3]), (0x88, 0xffff_ffff_ffff_ff88));
    assert_eq!(data[2], 0xabcd_0000);
}

simd_cases! {
    frecpe_s: 0x5ea1_d820, // frecpe s0,s1
    frecpe_d: 0x5ee1_d820, // frecpe d0,d1
    frecpe_v2s: 0x0ea1_d820, // frecpe v0.2s,v1.2s
    frecpe_v4s: 0x4ea1_d820, // frecpe v0.4s,v1.4s
    frecpe_v2d: 0x4ee1_d820, // frecpe v0.2d,v1.2d
    frsqrte_s: 0x7ea1_d820, // frsqrte s0,s1
    frsqrte_d: 0x7ee1_d820, // frsqrte d0,d1
    frsqrte_v2s: 0x2ea1_d820, // frsqrte v0.2s,v1.2s
    frsqrte_v4s: 0x6ea1_d820, // frsqrte v0.4s,v1.4s
    frsqrte_v2d: 0x6ee1_d820, // frsqrte v0.2d,v1.2d
    frecpx_s: 0x5ea1_f820, // frecpx s0,s1
    frecpx_d: 0x5ee1_f820, // frecpx d0,d1
    urecpe_v2s: 0x0ea1_c820, // urecpe v0.2s,v1.2s
    urecpe_v4s: 0x4ea1_c820, // urecpe v0.4s,v1.4s
    ursqrte_v2s: 0x2ea1_c820, // ursqrte v0.2s,v1.2s
    ursqrte_v4s: 0x6ea1_c820, // ursqrte v0.4s,v1.4s
    frecps_s: 0x5e22_fc20, // frecps s0,s1,s2
    frecps_d: 0x5e62_fc20, // frecps d0,d1,d2
    frecps_v2s: 0x0e22_fc20, // frecps v0.2s,v1.2s,v2.2s
    frecps_v4s: 0x4e22_fc20, // frecps v0.4s,v1.4s,v2.4s
    frecps_v2d: 0x4e62_fc20, // frecps v0.2d,v1.2d,v2.2d
    frsqrts_s: 0x5ea2_fc20, // frsqrts s0,s1,s2
    frsqrts_d: 0x5ee2_fc20, // frsqrts d0,d1,d2
    frsqrts_v2s: 0x0ea2_fc20, // frsqrts v0.2s,v1.2s,v2.2s
    frsqrts_v4s: 0x4ea2_fc20, // frsqrts v0.4s,v1.4s,v2.4s
    frsqrts_v2d: 0x4ee2_fc20, // frsqrts v0.2d,v1.2d,v2.2d
    fmulx_s: 0x5e22_dc20, // fmulx s0,s1,s2
    fmulx_d: 0x5e62_dc20, // fmulx d0,d1,d2
    fmulx_v2s: 0x0e22_dc20, // fmulx v0.2s,v1.2s,v2.2s
    fmulx_v4s: 0x4e22_dc20, // fmulx v0.4s,v1.4s,v2.4s
    fmulx_v2d: 0x4e62_dc20, // fmulx v0.2d,v1.2d,v2.2d
    fmulx_s_indexed: 0x7fa2_9820, // fmulx s0,s1,v2.s[3]
    fmulx_d_indexed: 0x7fc2_9820, // fmulx d0,d1,v2.d[1]
    fmulx_v2s_indexed: 0x2f82_9820, // fmulx v0.2s,v1.2s,v2.s[2]
    fmulx_v4s_indexed: 0x6fa2_9820, // fmulx v0.4s,v1.4s,v2.s[3]
    fmulx_v2d_indexed: 0x6fc2_9820, // fmulx v0.2d,v1.2d,v2.d[1]
    crypto_aese: 0x4e28_4820, // aese v0.16b,v1.16b
    crypto_aesd: 0x4e28_5820, // aesd v0.16b,v1.16b
    crypto_aesmc: 0x4e28_6820, // aesmc v0.16b,v1.16b
    crypto_aesimc: 0x4e28_7820, // aesimc v0.16b,v1.16b
    crypto_pmull: 0x0ee2_e020, // pmull v0.1q,v1.1d,v2.1d
    crypto_pmull2: 0x4ee2_e020, // pmull2 v0.1q,v1.2d,v2.2d
    crypto_sha1c: 0x5e02_0020, // sha1c q0,s1,v2.4s
    crypto_sha1p: 0x5e02_1020, // sha1p q0,s1,v2.4s
    crypto_sha1m: 0x5e02_2020, // sha1m q0,s1,v2.4s
    crypto_sha1h: 0x5e28_0820, // sha1h s0,s1
    crypto_sha1su0: 0x5e02_3020, // sha1su0 v0.4s,v1.4s,v2.4s
    crypto_sha1su1: 0x5e28_1820, // sha1su1 v0.4s,v1.4s
    crypto_sha256h: 0x5e02_4020, // sha256h q0,q1,v2.4s
    crypto_sha256h2: 0x5e02_5020, // sha256h2 q0,q1,v2.4s
    crypto_sha256su0: 0x5e28_2820, // sha256su0 v0.4s,v1.4s
    crypto_sha256su1: 0x5e02_6020, // sha256su1 v0.4s,v1.4s,v2.4s
    crypto_sha512h: 0xce62_8020, // sha512h q0,q1,v2.2d
    crypto_sha512h2: 0xce62_8420, // sha512h2 q0,q1,v2.2d
    crypto_sha512su0: 0xcec0_8020, // sha512su0 v0.2d,v1.2d
    crypto_sha512su1: 0xce62_8820, // sha512su1 v0.2d,v1.2d,v2.2d
    crypto_eor3: 0xce02_0020, // eor3 v0.16b,v1.16b,v2.16b,v0.16b
    crypto_bcax: 0xce22_0020, // bcax v0.16b,v1.16b,v2.16b,v0.16b
    crypto_rax1: 0xce62_8c20, // rax1 v0.2d,v1.2d,v2.2d
    crypto_xar: 0xce82_9420, // xar v0.2d,v1.2d,v2.2d,#37
    neon_sqadd_v16b: 0x4e22_0c20, // sqadd v0.16b,v1.16b,v2.16b
    neon_uqadd_v8h: 0x6e62_0c20, // uqadd v0.8h,v1.8h,v2.8h
    neon_sqsub_v4s: 0x4ea2_2c20, // sqsub v0.4s,v1.4s,v2.4s
    neon_uqsub_v2d: 0x6ee2_2c20, // uqsub v0.2d,v1.2d,v2.2d
    neon_sqadd_d: 0x5ee2_0c20, // sqadd d0,d1,d2
    neon_uqadd_b: 0x7e22_0c20, // uqadd b0,b1,b2
    neon_sqsub_h: 0x5e62_2c20, // sqsub h0,h1,h2
    neon_uqsub_s: 0x7ea2_2c20, // uqsub s0,s1,s2
    neon_suqadd_v8b: 0x0e20_3820, // suqadd v0.8b,v1.8b
    neon_usqadd_v2d: 0x6ee0_3820, // usqadd v0.2d,v1.2d
    neon_sqabs_v8h: 0x4e60_7820, // sqabs v0.8h,v1.8h
    neon_sqneg_v4s: 0x6ea0_7820, // sqneg v0.4s,v1.4s
    neon_suqadd_d: 0x5ee0_3820, // suqadd d0,d1
    neon_usqadd_h: 0x7e60_3820, // usqadd h0,h1
    neon_sqabs_b: 0x5e20_7820, // sqabs b0,b1
    neon_sqneg_d: 0x7ee0_7820, // sqneg d0,d1
    neon_sqxtn_v8b: 0x0e21_4820, // sqxtn v0.8b,v1.8h
    neon_sqxtn2_v4s: 0x4ea1_4820, // sqxtn2 v0.4s,v1.2d
    neon_uqxtn_v4h: 0x2e61_4820, // uqxtn v0.4h,v1.4s
    neon_uqxtn2_v16b: 0x6e21_4820, // uqxtn2 v0.16b,v1.8h
    neon_sqxtun_v2s: 0x2ea1_2820, // sqxtun v0.2s,v1.2d
    neon_sqxtun2_v8h: 0x6e61_2820, // sqxtun2 v0.8h,v1.4s
    neon_sqxtn_b: 0x5e21_4820, // sqxtn b0,h1
    neon_uqxtn_s: 0x7ea1_4820, // uqxtn s0,d1
    neon_sqxtun_h: 0x7e61_2820, // sqxtun h0,s1
    neon_sqshrn_v8b: 0x0f0f_9420, // sqshrn v0.8b,v1.8h,#1
    neon_sqshrn2_v4s: 0x4f20_9420, // sqshrn2 v0.4s,v1.2d,#32
    neon_uqshrn_v4h: 0x2f17_9420, // uqshrn v0.4h,v1.4s,#9
    neon_uqshrn2_v16b: 0x6f08_9420, // uqshrn2 v0.16b,v1.8h,#8
    neon_sqshrun_v2s: 0x2f39_8420, // sqshrun v0.2s,v1.2d,#7
    neon_sqshrun2_v8h: 0x6f10_8420, // sqshrun2 v0.8h,v1.4s,#16
    neon_sqrshrn_v8b: 0x0f0f_9c20, // sqrshrn v0.8b,v1.8h,#1
    neon_sqrshrn2_v4s: 0x4f20_9c20, // sqrshrn2 v0.4s,v1.2d,#32
    neon_uqrshrn_v4h: 0x2f17_9c20, // uqrshrn v0.4h,v1.4s,#9
    neon_uqrshrn2_v16b: 0x6f08_9c20, // uqrshrn2 v0.16b,v1.8h,#8
    neon_sqrshrun_v2s: 0x2f39_8c20, // sqrshrun v0.2s,v1.2d,#7
    neon_sqrshrun2_v8h: 0x6f10_8c20, // sqrshrun2 v0.8h,v1.4s,#16
    neon_sqshrn_b: 0x5f0b_9420, // sqshrn b0,h1,#5
    neon_uqshrn_s: 0x7f3f_9420, // uqshrn s0,d1,#1
    neon_sqshrun_h: 0x7f10_8420, // sqshrun h0,s1,#16
    neon_sqrshrn_b: 0x5f0b_9c20, // sqrshrn b0,h1,#5
    neon_uqrshrn_s: 0x7f3f_9c20, // uqrshrn s0,d1,#1
    neon_sqrshrun_h: 0x7f10_8c20, // sqrshrun h0,s1,#16
    neon_sshl_v16b: 0x4e22_4420, // sshl v0.16b,v1.16b,v2.16b
    neon_ushl_v8h: 0x6e62_4420, // ushl v0.8h,v1.8h,v2.8h
    neon_srshl_v4s: 0x4ea2_5420, // srshl v0.4s,v1.4s,v2.4s
    neon_urshl_v2d: 0x6ee2_5420, // urshl v0.2d,v1.2d,v2.2d
    neon_sqshl_v8b: 0x0e22_4c20, // sqshl v0.8b,v1.8b,v2.8b
    neon_uqshl_v2d: 0x6ee2_4c20, // uqshl v0.2d,v1.2d,v2.2d
    neon_sqrshl_v8h: 0x4e62_5c20, // sqrshl v0.8h,v1.8h,v2.8h
    neon_uqrshl_v2s: 0x2ea2_5c20, // uqrshl v0.2s,v1.2s,v2.2s
    neon_sshl_d: 0x5ee2_4420, // sshl d0,d1,d2
    neon_ushl_d: 0x7ee2_4420, // ushl d0,d1,d2
    neon_srshl_d: 0x5ee2_5420, // srshl d0,d1,d2
    neon_urshl_d: 0x7ee2_5420, // urshl d0,d1,d2
    neon_sqshl_d: 0x5ee2_4c20, // sqshl d0,d1,d2
    neon_uqshl_d: 0x7ee2_4c20, // uqshl d0,d1,d2
    neon_sqrshl_d: 0x5ee2_5c20, // sqrshl d0,d1,d2
    neon_uqrshl_d: 0x7ee2_5c20, // uqrshl d0,d1,d2
    neon_sqshl_v2d_imm: 0x4f7f_7420, // sqshl v0.2d,v1.2d,#63
    neon_uqshl_v8h_imm: 0x6f14_7420, // uqshl v0.8h,v1.8h,#4
    neon_sqshlu_v16b: 0x6f08_6420, // sqshlu v0.16b,v1.16b,#0
    neon_sqshl_b_imm: 0x5f0f_7420, // sqshl b0,b1,#7
    neon_uqshl_d_imm: 0x7f40_7420, // uqshl d0,d1,#0
    neon_sqshlu_s: 0x7f29_6420, // sqshlu s0,s1,#9
    neon_sqdmull_v4s: 0x0e62_d020, // sqdmull v0.4s,v1.4h,v2.4h
    neon_sqdmull2_v2d: 0x4fa2_b820, // sqdmull2 v0.2d,v1.4s,v2.s[3]
    neon_sqdmlal_v2d: 0x0ea2_9020, // sqdmlal v0.2d,v1.2s,v2.2s
    neon_sqdmlal2_v4s: 0x4e62_9020, // sqdmlal2 v0.4s,v1.8h,v2.8h
    neon_sqdmlsl_v4s: 0x0f72_7820, // sqdmlsl v0.4s,v1.4h,v2.h[7]
    neon_sqdmlsl2_v2d: 0x4ea2_b020, // sqdmlsl2 v0.2d,v1.4s,v2.4s
    neon_sqdmull_s: 0x5e62_d020, // sqdmull s0,h1,h2
    neon_sqdmlal_d: 0x5fa2_3820, // sqdmlal d0,s1,v2.s[3]
    neon_sqdmlsl_s: 0x5f42_7820, // sqdmlsl s0,h1,v2.h[4]
    neon_sqdmulh_v8h: 0x4e62_b420, // sqdmulh v0.8h,v1.8h,v2.8h
    neon_sqrdmulh_v4s: 0x4fa2_d820, // sqrdmulh v0.4s,v1.4s,v2.s[3]
    neon_sqrdmlah_v4h: 0x2f62_d820, // sqrdmlah v0.4h,v1.4h,v2.h[6]
    neon_sqrdmlsh_v4s: 0x6e82_8c20, // sqrdmlsh v0.4s,v1.4s,v2.4s
    neon_sqdmulh_s: 0x5ea2_b420, // sqdmulh s0,s1,s2
    neon_sqrdmulh_h: 0x5f72_d820, // sqrdmulh h0,h1,v2.h[7]
    neon_sqrdmlah_s: 0x7f82_d820, // sqrdmlah s0,s1,v2.s[2]
    neon_sqrdmlsh_h: 0x7e42_8c20, // sqrdmlsh h0,h1,h2
    neon_tbl_v16b: 0x4e02_0020, // tbl v0.16b,{v1.16b},v2.16b
    neon_tbx_v8b: 0x0e02_73e0, // tbx v0.8b,{v31.16b,v0.16b,v1.16b,v2.16b},v2.8b
    neon_tbl_v8b: 0x0e02_2000, // tbl v0.8b,{v0.16b,v1.16b},v2.8b
    neon_tbx_v16b: 0x4e02_53e0, // tbx v0.16b,{v31.16b,v0.16b,v1.16b},v2.16b
    neon_udot: 0x6e82_9420, // udot v0.4s,v1.16b,v2.16b
    neon_sdot: 0x4e82_9420, // sdot v0.4s,v1.16b,v2.16b
    neon_fadd: 0x4e22_d420, // fadd v0.4s,v1.4s,v2.4s
    neon_fdiv: 0x6e62_fc20, // fdiv v0.2d,v1.2d,v2.2d
    neon_fmul: 0x1e62_0820, // fmul d0,d1,d2
    neon_fsqrt: 0x1e21_c020, // fsqrt s0,s1
    neon_fcvtzs: 0x4ea1_b820, // fcvtzs v0.4s,v1.4s
    neon_scvtf: 0x4e61_d820, // scvtf v0.2d,v1.2d
    neon_fcvt: 0x1e22_c020, // fcvt d0,s1
    neon_fcsel: 0x1e22_bc20, // fcsel s0,s1,s2,lt
    neon_add: 0x4e22_8420, // add v0.16b,v1.16b,v2.16b
    neon_sub: 0x6ee2_8420, // sub v0.2d,v1.2d,v2.2d
    neon_mul: 0x4e22_9c20, // mul v0.16b,v1.16b,v2.16b
    neon_mla: 0x4ea2_9420, // mla v0.4s,v1.4s,v2.4s
    neon_mls: 0x2f72_4820, // mls v0.4h,v1.4h,v2.h[7]
    neon_bsl: 0x6e62_1c20, // bsl v0.16b,v1.16b,v2.16b
    neon_bit: 0x2ea2_1c20, // bit v0.8b,v1.8b,v2.8b
    neon_bif: 0x6ee2_1c20, // bif v0.16b,v1.16b,v2.16b
    neon_bic: 0x6f00_b460, // bic v0.8h,#3,lsl #8
    neon_orn: 0x4ee2_1c20, // orn v0.16b,v1.16b,v2.16b
    neon_cmeq: 0x4ea0_9820, // cmeq v0.4s,v1.4s,#0
    neon_cmhi: 0x6e62_3420, // cmhi v0.8h,v1.8h,v2.8h
    neon_cmle: 0x6ee0_9820, // cmle v0.2d,v1.2d,#0
    neon_cmtst: 0x0e22_8c20, // cmtst v0.8b,v1.8b,v2.8b
    neon_smax: 0x0e22_6420, // smax v0.8b,v1.8b,v2.8b
    neon_umin: 0x6ea2_6c20, // umin v0.4s,v1.4s,v2.4s
    neon_cls: 0x4e60_4820, // cls v0.8h,v1.8h
    neon_clz: 0x2e20_4820, // clz v0.8b,v1.8b
    neon_cnt: 0x4e20_5820, // cnt v0.16b,v1.16b
    neon_rbit: 0x2e60_5820, // rbit v0.8b,v1.8b
    neon_rev64: 0x4ea0_0820, // rev64 v0.4s,v1.4s
    neon_rev32: 0x2e60_0820, // rev32 v0.4h,v1.4h
    neon_rev16: 0x4e20_1820, // rev16 v0.16b,v1.16b
    neon_abs: 0x4ea0_b820, // abs v0.4s,v1.4s
    neon_neg: 0x7ee0_b820, // neg d0,d1
    neon_sabd: 0x4e62_7420, // sabd v0.8h,v1.8h,v2.8h
    neon_uaba: 0x6ea2_7c20, // uaba v0.4s,v1.4s,v2.4s
    neon_shsub: 0x0e22_2420, // shsub v0.8b,v1.8b,v2.8b
    neon_urhadd: 0x6e62_1420, // urhadd v0.8h,v1.8h,v2.8h
    neon_zip2: 0x4e82_7820, // zip2 v0.4s,v1.4s,v2.4s
    neon_trn1: 0x4e42_2820, // trn1 v0.8h,v1.8h,v2.8h
    neon_uzp2: 0x0e02_5820, // uzp2 v0.8b,v1.8b,v2.8b
    neon_ext: 0x6e02_5820, // ext v0.16b,v1.16b,v2.16b,#11
    neon_dup: 0x0e1e_0420, // dup v0.4h,v1.h[7]
    neon_ins: 0x6e0e_5420, // ins v0.h[3],v1.h[5]
    neon_movi: 0x6f05_e540, // movi v0.2d,#0xff00ff00ff00ff00
    neon_mvni: 0x6f00_d480, // mvni v0.4s,#4,msl #16
    neon_sli: 0x6f19_5420, // sli v0.8h,v1.8h,#9
    neon_sri: 0x6f40_4420, // sri v0.2d,v1.2d,#64
    neon_sshr: 0x4f40_0420, // sshr v0.2d,v1.2d,#64
    neon_urshr: 0x6f40_2420, // urshr v0.2d,v1.2d,#64
    neon_srsra: 0x0f0c_3420, // srsra v0.8b,v1.8b,#4
    neon_shrn2: 0x4f18_8420, // shrn2 v0.8h,v1.4s,#8
    neon_rshrn: 0x0f09_8c20, // rshrn v0.8b,v1.8h,#7
    neon_xtn2: 0x4e61_2820, // xtn2 v0.8h,v1.4s
    neon_saddl2: 0x4e62_0020, // saddl2 v0.4s,v1.8h,v2.8h
    neon_usubw2: 0x6e62_3020, // usubw2 v0.4s,v1.4s,v2.8h
    neon_smlal2: 0x4f62_2820, // smlal2 v0.4s,v1.8h,v2.h[6]
    neon_umlsl: 0x2ea2_a020, // umlsl v0.2d,v1.2s,v2.2s
    neon_shll: 0x2e21_3820, // shll v0.8h,v1.8b,#8
    neon_ushll2: 0x6f23_a420, // ushll2 v0.2d,v1.4s,#3
    neon_raddhn2: 0x6e22_4020, // raddhn2 v0.16b,v1.8h,v2.8h
    neon_sabal: 0x0ea2_5020, // sabal v0.2d,v1.2s,v2.2s
    neon_sadalp: 0x4e60_6820, // sadalp v0.4s,v1.8h
    neon_uaddlv: 0x6e30_3820, // uaddlv h0,v1.16b
    neon_addv: 0x4eb1_b820, // addv s0,v1.4s
    neon_sminv: 0x4e71_a820, // sminv h0,v1.8h
    neon_addp: 0x5ef1_b820, // addp d0,v1.2d
    neon_umaxp: 0x6e22_a420, // umaxp v0.16b,v1.16b,v2.16b
    neon_fmov: 0x1e6f_1000, // fmov d0,#1.5
    neon_fneg: 0x6ee0_f820, // fneg v0.2d,v1.2d
    neon_fabs: 0x1e20_c020, // fabs s0,s1
}

#[test]
fn structure_load_deinterleaves_across_v31_and_register_post_index_stores_it_back() {
    for packed in [false, true] {
        let input: [u8; 16] = std::array::from_fn(|i| i as u8);
        let mut output = [0u8; 16];
        let mut ctx = Context::new();
        ctx.x[0] = input.as_ptr() as u64;
        ctx.x[1] = output.as_mut_ptr() as u64;
        ctx.x[2] = 23;
        ctx.v[31] = [u64::MAX; 2];
        // ld2 {v31.8b,v0.8b},[x0],#16; st2 {v31.8b,v0.8b},[x1],x2
        let out = run(&[0x0cdf_801f, 0x0c82_803f], ctx, packed);
        assert_eq!(out.v[31], [0x0e0c_0a08_0604_0200, 0]);
        assert_eq!(out.v[0], [0x0f0d_0b09_0705_0301, 0]);
        assert_eq!(output, input);
        assert_eq!((out.x[0], out.x[1]), (ctx.x[0] + 16, ctx.x[1] + 23));
    }
}

#[test]
fn simd_pair_writeback_and_scalar_load_clear_the_right_bits() {
    for packed in [false, true] {
        let mut data = [0u64; 4];
        let mut ctx = Context::new();
        ctx.x[0] = data.as_mut_ptr() as u64 + 32;
        ctx.v[0] = [1, 2];
        ctx.v[1] = [3, 0xfeed_face_dead_beef];
        // stp q0,q1,[x0,#-32]!; ldp q2,q3,[x0],#32; ldur s2,[x0,#-4]
        let out = run(&[0xadbf_0400, 0xacc1_0c02, 0xbc5f_c002], ctx, packed);
        assert_eq!(out.x[0], ctx.x[0]);
        assert_eq!(out.v[2], [0xfeed_face, 0]);
        assert_eq!(out.v[3], ctx.v[1]);
        assert_eq!(data, [1, 2, 3, ctx.v[1][1]]);
    }
}

#[test]
fn inserting_a_word_preserves_the_high_lane_for_fmov_and_signed_extraction() {
    let mut ctx = Context::new();
    ctx.v[2] = [0xdead_beef, 0x80ab_cdef_1234_5678];
    ctx.x[6] = 42;
    // mov v2.s[1],w6; fmov x4,v2.d[1]; smov x5,v2.b[15]
    for packed in [false, true] {
        let out = run(&[0x4e0c_1cc2, 0x9eae_0044, 0x4e1f_2c45], ctx, packed);
        assert_eq!(out.v[2], [42 << 32 | 0xdead_beef, ctx.v[2][1]]);
        assert_eq!((out.x[4], out.x[5]), (ctx.v[2][1], (-128i64) as u64));
    }
}

#[test]
fn simd_cases_lower_on_supported_targets() {
    use microlift::backend::ArtifactBackend;
    for triple in [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "riscv64-unknown-linux-gnu",
    ] {
        for packed in [false, true] {
            if packed && triple.starts_with("riscv") {
                continue;
            }
            let target: target_lexicon::Triple = triple.parse().unwrap();
            let config = LifterConfig {
                use_vector_xmm: packed,
                specialization: Specialization::for_triple(&target),
                ..Default::default()
            };
            // Include post-index and offset transfers alongside the arithmetic cases.
            let words = SIMD_WORDS.iter().chain(FLOAT_WORDS).copied();
            for word in words.chain([0x3cc1_0402, 0xfd00_0422]) {
                let bytes: Vec<_> = [word, RET].into_iter().flat_map(u32::to_le_bytes).collect();
                let mut code = lift_to_code::<Aarch64>(&bytes, BASE, config.clone()).unwrap();
                code.func.signature.call_conv =
                    microlift::cranelift_codegen::isa::CallConv::triple_default(&target);
                ArtifactBackend::compile_lifted_to_object(code, Some(triple), None, &[])
                    .unwrap_or_else(|err| panic!("{triple} packed={packed} {word:08x}: {err}"));
            }
        }
    }
}

#[test]
fn fp_compare_unordered_sets_c_and_v_and_add_quiets_the_signaling_input_first() {
    let mut ctx = Context::new();
    ctx.v[1][0] = 0x7fc0_0123;
    ctx.v[2][0] = 0xff80_0456;
    // fcmp s1,s2; fadd s0,s1,s2
    let out = run(&[0x1e22_2020, 0x1e22_2820], ctx, true);
    assert_eq!((out.n, out.z, out.c, out.vf), (0, 0, 1, 1));
    assert_eq!(out.v[0], [0xffc0_0456, 0]);
}

#[test]
fn ordered_halfword_and_byte_rmw_leave_adjacent_memory_intact() {
    let mut data = u64::MAX;
    let mut ctx = Context::new();
    ctx.x[0] = &mut data as *mut _ as u64;
    ctx.x[1] = 0x1234;
    // stlrh w1,[x0]; ldarh w2,[x0]
    let out = run(&[0x489f_fc01, 0x48df_fc02], ctx, false);
    assert_eq!(out.x[2], 0x1234);
    assert_eq!(data, 0xffff_ffff_ffff_1234);
    // ldclrb w1,w2,[x0]
    let out = run(&[0x3821_1002], ctx, false);
    assert_eq!(out.x[2], 0x34);
    assert_eq!(data, 0xffff_ffff_ffff_1200);
}

#[test]
fn compare_exchange_returns_the_old_value_on_success_and_failure() {
    let mut data = 10u64;
    let mut ctx = Context::new();
    ctx.x[0] = &mut data as *mut _ as u64;
    ctx.x[1] = 10;
    ctx.x[2] = 55;
    // casal x1,x2,[x0]
    let out = run(&[0xc8e1_fc02], ctx, false);
    assert_eq!((data, out.x[1]), (55, 10));
    ctx.x[2] = 77;
    let out = run(&[0xc8e1_fc02], ctx, false);
    assert_eq!((data, out.x[1]), (55, 55));
}

#[test]
fn fault_snapshots_include_the_high_half_of_v31() {
    use microlift::core::fault::HostState;
    struct Host;
    impl HostState for Host {
        fn int(&self, _: u8) -> u64 {
            0
        }
        fn vector(&self, _: u8) -> u128 {
            0
        }
        fn frame(&self, _: i32) -> Option<u128> {
            None
        }
    }
    let config = LifterConfig {
        fault_states: true,
        use_vector_xmm: false,
        ..Default::default()
    };
    // mov v31.d[1],x0; ldr q2,[x0],#16; ret
    let bytes: Vec<_> = [0x4e18_1c1f, 0x3cc1_0402, RET]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let code = lift_to_code::<Aarch64>(&bytes, BASE, config).unwrap();
    let mut backend = CraneliftBackend::new().unwrap();
    let (_, map) = backend.compile_lifted_with_map(code).unwrap();
    let last = std::mem::offset_of!(Context, v) + size_of::<[[u64; 2]; 32]>() - 8;
    let mut seen = false;
    for range in map.ranges_for(BASE + 4) {
        for offset in range.start..range.end {
            map.faults().recover(offset, &Host, |field, _| {
                seen |= field.offset as usize == last && field.bytes == 8;
            });
        }
    }
    assert!(seen);
}

#[test]
fn saturation_is_sticky_until_an_explicit_fpsr_write() {
    for packed in [false, true] {
        let mut ctx = Context::new();
        ctx.fpsr = 1;
        ctx.v[1][0] = 0x7f;
        ctx.v[2][0] = 1;
        // sqadd v0.16b,v1.16b,v2.16b; uqsub v0.16b,v1.16b,v2.16b
        // mrs x0,fpsr; msr fpsr,xzr; mrs x1,fpsr
        let out = run(
            &[
                0x4e22_0c20,
                0x6e22_2c20,
                0xd53b_4420,
                0xd51b_443f,
                0xd53b_4421,
            ],
            ctx,
            packed,
        );
        assert_eq!(out.x[0], u64::from(QC | 1));
        assert_eq!((out.x[1], out.fpsr), (0, 0));
    }
}

#[test]
fn long_doubling_multiply_saturates_before_add_but_rounded_high_saturates_after() {
    for packed in [false, true] {
        let mut ctx = Context::new();
        ctx.v[0][0] = u64::MAX;
        ctx.v[1][0] = 0x8000;
        ctx.v[2][0] = 0x8000;
        // sqdmlal s0,h1,h2
        let long = run(&[0x5e62_9020], ctx, packed);
        assert_eq!(long.v[0], [0x7fff_fffe, 0]);
        assert_eq!(long.fpsr, QC);
        // sqrdmlah h0,h1,h2
        let high = run(&[0x7e42_8420], ctx, packed);
        assert_eq!(high.v[0], [0x7fff, 0]);
        assert_eq!(high.fpsr, 0);
    }
}

#[test]
fn rounded_variable_shifts_use_the_signed_low_byte_even_past_the_lane_width() {
    for packed in [false, true] {
        let mut ctx = Context::new();
        ctx.v[1] = [u64::MAX; 2];
        ctx.v[2] = [0x1234_56c0, 0x1234_56bf];
        // uqrshl v0.2d,v1.2d,v2.2d
        let out = run(&[0x6ee2_5c20], ctx, packed);
        assert_eq!(out.v[0], [1, 0]);
        assert_eq!(out.fpsr, 0);
        ctx.v[2] = [0x80, 0x7f];
        // sqshl v0.2d,v1.2d,v2.2d
        let out = run(&[0x4ee2_4c20], ctx, packed);
        assert_eq!(out.v[0], [u64::MAX, 1 << 63]);
        assert_eq!(out.fpsr, QC);
    }
}

#[test]
fn tbx_wraps_the_table_at_v31_and_reads_aliased_sources_before_writing() {
    for packed in [false, true] {
        let mut ctx = Context::new();
        ctx.v[31] = [11, 12];
        ctx.v[0] = [0xaaaa_aaaa_aaaa_aa15, 22];
        ctx.v[1] = [31, 32];
        ctx.v[2] = [u64::from_le_bytes([0, 8, 16, 24, 32, 40, 48, 64]), 0];
        // tbx v0.8b,{v31.16b,v0.16b,v1.16b,v2.16b},v2.8b
        let out = run(&[0x0e02_73e0], ctx, packed);
        assert_eq!(
            out.v[0],
            [u64::from_le_bytes([11, 12, 21, 22, 31, 32, 0, 0xaa]), 0]
        );
    }
}

#[test]
fn rounding_unsigned_maximum_before_narrowing_sets_qc_without_wrapping() {
    for packed in [false, true] {
        let mut ctx = Context::new();
        ctx.v[0] = [0x1234_5678_9abc_def0, u64::MAX];
        // uqrshrn2 v0.16b,v0.8h,#8
        let out = run(&[0x6f08_9c00], ctx, packed);
        assert_eq!(out.v[0], [ctx.v[0][0], 0xffff_ffff_1256_9bdf]);
        assert_eq!(out.fpsr, QC);
    }
}
