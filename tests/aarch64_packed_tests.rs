//! Whole-register lowerings of A64 vector instructions against the lane-by-lane expansion, which is
//! itself checked against an independent oracle when that is enabled.

use microlift::arch::aarch64::{Aarch64, context::Aarch64RegisterContext as Context};
use microlift::backend::CraneliftBackend;
use microlift::core::fpenv::FpEnvironment;
use microlift::core::{LifterConfig, lift_to_code, specialize::Specialization};
use microlift::cranelift_codegen::settings;
use microlift::runtime::{Translation, enter};
use microlift::testkit::EXIT_TRAMPOLINE;

const BASE: u64 = 0x1000;
const RET: u32 = 0xd65f_03c0;
const NATIVE: FpEnvironment = FpEnvironment::Native { afp: false };

fn bytes(words: &[u32]) -> Vec<u8> {
    let words = words.iter().copied().chain([RET]);
    words.flat_map(u32::to_le_bytes).collect()
}

struct Program(Translation);

impl Program {
    fn new(words: &[u32], packed: bool, generic: bool, fp_environment: FpEnvironment) -> Self {
        let mut flags = settings::builder();
        fp_environment.configure(&mut flags);
        let flags = settings::Flags::new(flags);
        let isa = CraneliftBackend::native_isa(flags.clone(), &[]).unwrap();
        let config = LifterConfig {
            fp_environment,
            use_vector_xmm: packed,
            eliminate_dead_flags: true,
            specialization: if generic {
                Specialization::generic()
            } else {
                Specialization::for_isa(&*isa)
            },
            ..Default::default()
        };
        let code = lift_to_code::<Aarch64>(&bytes(words), BASE, config)
            .unwrap_or_else(|err| panic!("{words:08x?}: {err}"));
        let backend = CraneliftBackend::with_flags(flags, &[]).unwrap();
        Self(
            Translation::compile_with(code, BASE, backend)
                .unwrap_or_else(|err| panic!("{words:08x?}: {err}")),
        )
    }

    /// The lane-by-lane expansion, with every NaN chosen in IR.
    fn reference(words: &[u32]) -> Self {
        Self::new(words, false, true, FpEnvironment::Emulated)
    }

    /// Every other way to lift `words` for this host.
    fn variants(words: &[u32]) -> Vec<(&'static str, Self)> {
        let emulated = FpEnvironment::Emulated;
        let mut variants = vec![
            ("packed, generic", Self::new(words, true, true, emulated)),
            (
                "packed, for the host",
                Self::new(words, true, false, emulated),
            ),
            (
                "split, for the host",
                Self::new(words, false, false, emulated),
            ),
        ];
        if cfg!(target_arch = "aarch64") {
            variants.push(("split, host FPCR", Self::new(words, false, true, NATIVE)));
            variants.push(("packed, host FPCR", Self::new(words, true, false, NATIVE)));
        }
        variants
    }

    fn run(&self, mut ctx: Context) -> Context {
        ctx.pc = BASE;
        ctx.x[30] = EXIT_TRAMPOLINE;
        unsafe { enter(&self.0, &mut ctx) };
        assert_eq!(ctx.pc, EXIT_TRAMPOLINE);
        ctx
    }
}

#[cfg(feature = "unicorn-oracle")]
fn check_oracle(words: &[u32], input: &Context, out: &Context) {
    use unicorn_engine::{Arch, Mode, Prot, RegisterARM64 as Reg, Unicorn};
    let mut uc = Unicorn::new(Arch::ARM64, Mode::ARM).unwrap();
    uc.ctl_set_cpu_model(unicorn_engine::Arm64CpuModel::MAX as i32)
        .unwrap();
    uc.mem_map(BASE, 4096, Prot::ALL).unwrap();
    uc.mem_write(BASE, &bytes(words)).unwrap();
    for (reg, v) in [Reg::Q0, Reg::Q1, Reg::Q2].into_iter().zip(input.v) {
        uc.reg_write_long(reg, &v.map(u64::to_le_bytes).concat())
            .unwrap();
    }
    for (reg, x) in [Reg::X0, Reg::X1].into_iter().zip(input.x) {
        uc.reg_write(reg, x).unwrap();
    }
    uc.reg_write(Reg::NZCV, 0).unwrap();
    let end = BASE + 4 * words.len() as u64;
    uc.emu_start(BASE, end, 0, words.len()).unwrap();
    assert_eq!(out.x[0], uc.reg_read(Reg::X0).unwrap(), "{words:08x?} x0");
    assert_eq!(
        out.v[0].map(u64::to_le_bytes).concat(),
        uc.reg_read_long(Reg::Q0).unwrap().to_vec(),
        "{words:08x?} {:x?}",
        &input.v[..3]
    );
}

fn integer_inputs() -> Vec<Context> {
    [
        [
            [0x1234_5678_9abc_def0, 0x8765_4321_fedc_ba98],
            [0x8000_ff00_0000_0000, 0xffff_7ffe_0135_cd02],
            [0x7fff_0033_4412_3456, 0x80ff_1234_fe96_77f8],
        ],
        // Extremes at every lane width, with equal lanes among them.
        [
            [u64::MAX, 0x8000_0000_8000_8080],
            [0x8080_8000_8000_0000, 0x7f7f_7fff_7fff_ffff],
            [0x8080_7fff_ffff_ffff, 0x7f80_7fff_8000_0001],
        ],
        [
            [0x0102_0304_0506_0708, 0x1112_1314_1516_1718],
            [0x2122_2324_2526_2728, 0x3132_3334_3536_3738],
            [0x4142_4344_4546_4748, 0x5152_5354_5556_5758],
        ],
    ]
    .into_iter()
    .map(|v| {
        let mut ctx = Context::new();
        ctx.v[..3].copy_from_slice(&v);
        ctx.x[..2].copy_from_slice(&[0x0fed_cba9_8765_4321, 0x8f1e_2d3c_4b5a_6978]);
        ctx
    })
    .collect()
}

fn check(words: &[u32], inputs: &[Context]) {
    let reference = Program::reference(words);
    let variants = Program::variants(words);
    for input in inputs {
        let want = reference.run(*input);
        #[cfg(feature = "unicorn-oracle")]
        check_oracle(words, input, &want);
        for (name, program) in &variants {
            let got = program.run(*input);
            assert_eq!(want.v, got.v, "{words:08x?} {name} {:x?}", &input.v[..3]);
            assert_eq!(want.x, got.x, "{words:08x?} {name} {:x?}", &input.v[..3]);
        }
    }
}

/// Values around which rounding, comparison and NaN selection change, quiet and signaling NaNs
/// included.
const DOUBLES: [u64; 16] = [
    0,
    0x8000_0000_0000_0000,
    0x3ff0_0000_0000_0000, // 1
    0xbfe0_0000_0000_0000, // -0.5
    0x4004_0000_0000_0000, // 2.5
    0xc00c_cccc_cccc_cccd, // -3.6
    0x41df_ffff_ffe0_0000, // 2^31 - 0.5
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

const SINGLES: [u32; 16] = [
    0,
    0x8000_0000,
    0x3f80_0000, // 1
    0xbf00_0000, // -0.5
    0x4020_0000, // 2.5
    0xc066_6666, // -3.6
    0x4b00_0001, // 2^23 + 1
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

/// Every pair of special values, and of the bits of the wider ones where they are halved.
fn float_inputs(double: bool) -> Vec<Context> {
    let register = |from: usize| {
        if double {
            [DOUBLES[from % 16], DOUBLES[(from + 1) % 16]]
        } else {
            let single = |i: usize| u64::from(SINGLES[(from + i) % 16]);
            [single(0) | single(1) << 32, single(2) | single(3) << 32]
        }
    };
    (0..256)
        .map(|pair| {
            let (i, j) = (pair / 16, pair % 16);
            let mut ctx = Context::new();
            ctx.v[0] = register(i + 3 * j);
            ctx.v[1] = register(i);
            ctx.v[2] = register(j);
            ctx
        })
        .collect()
}

/// Also compares the exceptions raised on the host's floating-point environment.
fn check_floats(words: &[u32], double: bool) {
    let inputs = float_inputs(double);
    for &word in words {
        check(&[word], &inputs);
        if cfg!(target_arch = "aarch64") {
            let [split, packed] =
                [false, true].map(|packed| Program::new(&[word], packed, !packed, NATIVE));
            for input in &inputs {
                assert_eq!(
                    split.run(*input).fpsr,
                    packed.run(*input).fpsr,
                    "{word:08x} exceptions {:x?}",
                    &input.v[..3]
                );
            }
        }
    }
}

/// Run `f` on parts of `words` at once.
fn in_parallel(words: &'static [u32], f: impl Fn(&[u32]) + Sync) {
    std::thread::scope(|scope| {
        for part in words.chunks(words.len().div_ceil(4)) {
            scope.spawn(|| f(part));
        }
    });
}

#[test]
fn packed_single_forms_match_the_lane_by_lane_expansion() {
    in_parallel(PACKED_SINGLES, |words| check_floats(words, false));
}

#[test]
fn packed_double_forms_match_the_lane_by_lane_expansion() {
    in_parallel(PACKED_DOUBLES, |words| check_floats(words, true));
}

#[test]
fn a_register_reads_back_as_written_whatever_shape_wrote_it() {
    for words in FORWARDED {
        check(words, &integer_inputs());
    }
}

/// Vector and scalar forms on singles.
const PACKED_SINGLES: &[u32] = &[
    0x0e22d420, // fadd v0.2s,v1.2s,v2.2s
    0x4e22d420, // fadd v0.4s,v1.4s,v2.4s
    0x0ea2d420, // fsub v0.2s,v1.2s,v2.2s
    0x4ea2d420, // fsub v0.4s,v1.4s,v2.4s
    0x2e22dc20, // fmul v0.2s,v1.2s,v2.2s
    0x6e22dc20, // fmul v0.4s,v1.4s,v2.4s
    0x2e22fc20, // fdiv v0.2s,v1.2s,v2.2s
    0x6e22fc20, // fdiv v0.4s,v1.4s,v2.4s
    0x2ea2d420, // fabd v0.2s,v1.2s,v2.2s
    0x6ea2d420, // fabd v0.4s,v1.4s,v2.4s
    0x0e22f420, // fmax v0.2s,v1.2s,v2.2s
    0x4e22f420, // fmax v0.4s,v1.4s,v2.4s
    0x0ea2f420, // fmin v0.2s,v1.2s,v2.2s
    0x4ea2f420, // fmin v0.4s,v1.4s,v2.4s
    0x0e22c420, // fmaxnm v0.2s,v1.2s,v2.2s
    0x4e22c420, // fmaxnm v0.4s,v1.4s,v2.4s
    0x0ea2c420, // fminnm v0.2s,v1.2s,v2.2s
    0x4ea2c420, // fminnm v0.4s,v1.4s,v2.4s
    0x0e22cc20, // fmla v0.2s,v1.2s,v2.2s
    0x4e22cc20, // fmla v0.4s,v1.4s,v2.4s
    0x0ea2cc20, // fmls v0.2s,v1.2s,v2.2s
    0x4ea2cc20, // fmls v0.4s,v1.4s,v2.4s
    0x0e22e420, // fcmeq v0.2s,v1.2s,v2.2s
    0x4e22e420, // fcmeq v0.4s,v1.4s,v2.4s
    0x2e22e420, // fcmge v0.2s,v1.2s,v2.2s
    0x6e22e420, // fcmge v0.4s,v1.4s,v2.4s
    0x2ea2e420, // fcmgt v0.2s,v1.2s,v2.2s
    0x6ea2e420, // fcmgt v0.4s,v1.4s,v2.4s
    0x2e22ec20, // facge v0.2s,v1.2s,v2.2s
    0x6e22ec20, // facge v0.4s,v1.4s,v2.4s
    0x2ea2ec20, // facgt v0.2s,v1.2s,v2.2s
    0x6ea2ec20, // facgt v0.4s,v1.4s,v2.4s
    0x2e22d420, // faddp v0.2s,v1.2s,v2.2s
    0x6e22d420, // faddp v0.4s,v1.4s,v2.4s
    0x2e22f420, // fmaxp v0.2s,v1.2s,v2.2s
    0x6e22f420, // fmaxp v0.4s,v1.4s,v2.4s
    0x2ea2f420, // fminp v0.2s,v1.2s,v2.2s
    0x6ea2f420, // fminp v0.4s,v1.4s,v2.4s
    0x2e22c420, // fmaxnmp v0.2s,v1.2s,v2.2s
    0x6e22c420, // fmaxnmp v0.4s,v1.4s,v2.4s
    0x2ea2c420, // fminnmp v0.2s,v1.2s,v2.2s
    0x6ea2c420, // fminnmp v0.4s,v1.4s,v2.4s
    0x0fa29020, // fmul v0.2s,v1.2s,v2.s[1]
    0x4fa29820, // fmul v0.4s,v1.4s,v2.s[3]
    0x5f829820, // fmul s0,s1,v2.s[2]
    0x0fa21020, // fmla v0.2s,v1.2s,v2.s[1]
    0x4fa21820, // fmla v0.4s,v1.4s,v2.s[3]
    0x5f821820, // fmla s0,s1,v2.s[2]
    0x0fa25020, // fmls v0.2s,v1.2s,v2.s[1]
    0x4fa25820, // fmls v0.4s,v1.4s,v2.s[3]
    0x5f825820, // fmls s0,s1,v2.s[2]
    0x0ea0d820, // fcmeq v0.2s,v1.2s,#0.0
    0x4ea0d820, // fcmeq v0.4s,v1.4s,#0.0
    0x2ea0c820, // fcmge v0.2s,v1.2s,#0.0
    0x6ea0c820, // fcmge v0.4s,v1.4s,#0.0
    0x0ea0c820, // fcmgt v0.2s,v1.2s,#0.0
    0x4ea0c820, // fcmgt v0.4s,v1.4s,#0.0
    0x2ea0d820, // fcmle v0.2s,v1.2s,#0.0
    0x6ea0d820, // fcmle v0.4s,v1.4s,#0.0
    0x0ea0e820, // fcmlt v0.2s,v1.2s,#0.0
    0x4ea0e820, // fcmlt v0.4s,v1.4s,#0.0
    0x2ea1f820, // fsqrt v0.2s,v1.2s
    0x6ea1f820, // fsqrt v0.4s,v1.4s
    0x0e218820, // frintn v0.2s,v1.2s
    0x4e218820, // frintn v0.4s,v1.4s
    0x0ea18820, // frintp v0.2s,v1.2s
    0x4ea18820, // frintp v0.4s,v1.4s
    0x0e219820, // frintm v0.2s,v1.2s
    0x4e219820, // frintm v0.4s,v1.4s
    0x0ea19820, // frintz v0.2s,v1.2s
    0x4ea19820, // frintz v0.4s,v1.4s
    0x0e21d820, // scvtf v0.2s,v1.2s
    0x4e21d820, // scvtf v0.4s,v1.4s
    0x2e21d820, // ucvtf v0.2s,v1.2s
    0x6e21d820, // ucvtf v0.4s,v1.4s
    0x0e21a820, // fcvtns v0.2s,v1.2s
    0x4e21a820, // fcvtns v0.4s,v1.4s
    0x2e21a820, // fcvtnu v0.2s,v1.2s
    0x6e21a820, // fcvtnu v0.4s,v1.4s
    0x0ea1a820, // fcvtps v0.2s,v1.2s
    0x4ea1a820, // fcvtps v0.4s,v1.4s
    0x2ea1a820, // fcvtpu v0.2s,v1.2s
    0x6ea1a820, // fcvtpu v0.4s,v1.4s
    0x0e21b820, // fcvtms v0.2s,v1.2s
    0x4e21b820, // fcvtms v0.4s,v1.4s
    0x2e21b820, // fcvtmu v0.2s,v1.2s
    0x6e21b820, // fcvtmu v0.4s,v1.4s
    0x0ea1b820, // fcvtzs v0.2s,v1.2s
    0x4ea1b820, // fcvtzs v0.4s,v1.4s
    0x2ea1b820, // fcvtzu v0.2s,v1.2s
    0x6ea1b820, // fcvtzu v0.4s,v1.4s
    0x0f39e420, // scvtf v0.2s,v1.2s,#7
    0x4f20e420, // scvtf v0.4s,v1.4s,#32
    0x2f39e420, // ucvtf v0.2s,v1.2s,#7
    0x6f20e420, // ucvtf v0.4s,v1.4s,#32
    0x0f39fc20, // fcvtzs v0.2s,v1.2s,#7
    0x4f20fc20, // fcvtzs v0.4s,v1.4s,#32
    0x2f39fc20, // fcvtzu v0.2s,v1.2s,#7
    0x6f20fc20, // fcvtzu v0.4s,v1.4s,#32
    0x1e222820, // fadd s0,s1,s2
    0x1e223820, // fsub s0,s1,s2
    0x1e220820, // fmul s0,s1,s2
    0x1e228820, // fnmul s0,s1,s2
    0x1e221820, // fdiv s0,s1,s2
    0x1e224820, // fmax s0,s1,s2
    0x1e225820, // fmin s0,s1,s2
    0x1e226820, // fmaxnm s0,s1,s2
    0x1e227820, // fminnm s0,s1,s2
    0x7ea2d420, // fabd s0,s1,s2
    0x1e21c020, // fsqrt s0,s1
    0x1e214020, // fneg s0,s1
    0x1e20c020, // fabs s0,s1
    0x1e22c020, // fcvt d0,s1
    0x0e617820, // fcvtl v0.2d,v1.2s
    0x4e617820, // fcvtl2 v0.2d,v1.4s
    0x7e30d820, // faddp s0,v1.2s
    0x6e30f820, // fmaxv s0,v1.4s
];

/// Vector and scalar forms on doubles.
const PACKED_DOUBLES: &[u32] = &[
    0x4e62d420, // fadd v0.2d,v1.2d,v2.2d
    0x4ee2d420, // fsub v0.2d,v1.2d,v2.2d
    0x6e62dc20, // fmul v0.2d,v1.2d,v2.2d
    0x6e62fc20, // fdiv v0.2d,v1.2d,v2.2d
    0x6ee2d420, // fabd v0.2d,v1.2d,v2.2d
    0x4e62f420, // fmax v0.2d,v1.2d,v2.2d
    0x4ee2f420, // fmin v0.2d,v1.2d,v2.2d
    0x4e62c420, // fmaxnm v0.2d,v1.2d,v2.2d
    0x4ee2c420, // fminnm v0.2d,v1.2d,v2.2d
    0x4e62cc20, // fmla v0.2d,v1.2d,v2.2d
    0x4ee2cc20, // fmls v0.2d,v1.2d,v2.2d
    0x4e62e420, // fcmeq v0.2d,v1.2d,v2.2d
    0x6e62e420, // fcmge v0.2d,v1.2d,v2.2d
    0x6ee2e420, // fcmgt v0.2d,v1.2d,v2.2d
    0x6e62ec20, // facge v0.2d,v1.2d,v2.2d
    0x6ee2ec20, // facgt v0.2d,v1.2d,v2.2d
    0x6e62d420, // faddp v0.2d,v1.2d,v2.2d
    0x6e62f420, // fmaxp v0.2d,v1.2d,v2.2d
    0x6ee2f420, // fminp v0.2d,v1.2d,v2.2d
    0x6e62c420, // fmaxnmp v0.2d,v1.2d,v2.2d
    0x6ee2c420, // fminnmp v0.2d,v1.2d,v2.2d
    0x4fc29020, // fmul v0.2d,v1.2d,v2.d[0]
    0x4fc21020, // fmla v0.2d,v1.2d,v2.d[0]
    0x4fc25020, // fmls v0.2d,v1.2d,v2.d[0]
    0x4ee0d820, // fcmeq v0.2d,v1.2d,#0.0
    0x5ee0d820, // fcmeq d0,d1,#0.0
    0x6ee0c820, // fcmge v0.2d,v1.2d,#0.0
    0x7ee0c820, // fcmge d0,d1,#0.0
    0x4ee0c820, // fcmgt v0.2d,v1.2d,#0.0
    0x5ee0c820, // fcmgt d0,d1,#0.0
    0x6ee0d820, // fcmle v0.2d,v1.2d,#0.0
    0x7ee0d820, // fcmle d0,d1,#0.0
    0x4ee0e820, // fcmlt v0.2d,v1.2d,#0.0
    0x5ee0e820, // fcmlt d0,d1,#0.0
    0x6ee1f820, // fsqrt v0.2d,v1.2d
    0x4e618820, // frintn v0.2d,v1.2d
    0x4ee18820, // frintp v0.2d,v1.2d
    0x4e619820, // frintm v0.2d,v1.2d
    0x4ee19820, // frintz v0.2d,v1.2d
    0x4e61d820, // scvtf v0.2d,v1.2d
    0x6e61d820, // ucvtf v0.2d,v1.2d
    0x4e61a820, // fcvtns v0.2d,v1.2d
    0x6e61a820, // fcvtnu v0.2d,v1.2d
    0x4ee1a820, // fcvtps v0.2d,v1.2d
    0x6ee1a820, // fcvtpu v0.2d,v1.2d
    0x4e61b820, // fcvtms v0.2d,v1.2d
    0x6e61b820, // fcvtmu v0.2d,v1.2d
    0x4ee1b820, // fcvtzs v0.2d,v1.2d
    0x6ee1b820, // fcvtzu v0.2d,v1.2d
    0x4f40e420, // scvtf v0.2d,v1.2d,#64
    0x6f40e420, // ucvtf v0.2d,v1.2d,#64
    0x4f40fc20, // fcvtzs v0.2d,v1.2d,#64
    0x6f40fc20, // fcvtzu v0.2d,v1.2d,#64
    0x1e622820, // fadd d0,d1,d2
    0x1e623820, // fsub d0,d1,d2
    0x1e620820, // fmul d0,d1,d2
    0x1e628820, // fnmul d0,d1,d2
    0x1e621820, // fdiv d0,d1,d2
    0x1e624820, // fmax d0,d1,d2
    0x1e625820, // fmin d0,d1,d2
    0x1e626820, // fmaxnm d0,d1,d2
    0x1e627820, // fminnm d0,d1,d2
    0x7ee2d420, // fabd d0,d1,d2
    0x1e61c020, // fsqrt d0,d1
    0x1e614020, // fneg d0,d1
    0x1e60c020, // fabs d0,d1
    0x1e624020, // fcvt s0,d1
    0x0e616820, // fcvtn v0.2s,v1.2d
    0x4e616820, // fcvtn2 v0.4s,v1.2d
    0x7e70d820, // faddp d0,v1.2d
];

/// A register written by one instruction and read by the next, whose lift sees through it.
const FORWARDED: &[&[u32]] = &[
    // xtn v0.8b,v1.8h; xtn2 v0.16b,v2.8h
    &[0x0e212820, 0x4e212840],
    // shrn v0.4h,v1.4s,#16; shrn2 v0.8h,v2.4s,#16
    &[0x0f108420, 0x4f108440],
    // rshrn v0.8b,v1.8h,#3; rshrn2 v0.16b,v2.8h,#3
    &[0x0f0d8c20, 0x4f0d8c40],
    // xtn v0.8b,v1.8h; shrn2 v0.16b,v2.8h,#8
    &[0x0e212820, 0x4f088440],
    // uzp1 v0.8b,v1.8b,v2.8b; xtn2 v0.16b,v2.8h
    &[0x0e021820, 0x4e212840],
    // xtn v0.2s,v1.2d; xtn2 v0.8h,v2.4s
    &[0x0ea12820, 0x4e612840],
    // add v0.8b,v1.8b,v2.8b; add v0.16b,v0.16b,v1.16b
    &[0x0e228420, 0x4e218400],
    // add v0.4h,v1.4h,v2.4h; uxtl v0.4s,v0.4h
    &[0x0e628420, 0x2f10a400],
    // mul v0.2s,v1.2s,v2.2s; sxtl2 v0.2d,v0.4s
    &[0x0ea29c20, 0x4f20a400],
    // eor v0.8b,v1.8b,v2.8b; addv b0,v0.8b
    &[0x2e221c20, 0x0e31b800],
    // sub v0.8b,v1.8b,v2.8b; addv b0,v0.16b
    &[0x2e228420, 0x4e31b800],
    // cnt v0.8b,v1.8b; uaddlv h0,v0.8b; fmov w0,s0
    &[0x0e205820, 0x2e303800, 0x1e260000],
    // cnt v0.8b,v1.8b; addv b0,v0.8b; fmov x0,d0
    &[0x0e205820, 0x0e31b800, 0x9e660000],
    // mov b0,v1.b[9]; umov w0,v0.b[1]
    &[0x5e130420, 0x0e033c00],
    // mov h0,v1.h[3]; fmov d0,d0; smov x0,v0.h[0]
    &[0x5e0e0420, 0x1e604000, 0x4e022c00],
    // fadd s0,s1,s2; fmov x0,d0
    &[0x1e222820, 0x9e660000],
    // fadd s0,s1,s2; umov w0,v0.s[1]
    &[0x1e222820, 0x0e0c3c00],
    // fmul d0,d1,d2; umov x0,v0.d[1]; fmov s0,s0
    &[0x1e620820, 0x4e183c00, 0x1e204000],
    // fmov s0,w1; add v0.4s,v0.4s,v1.4s
    &[0x1e270020, 0x4ea18400],
    // fmov d0,x1; fmov s0,s0; fmov x0,d0
    &[0x9e670020, 0x1e204000, 0x9e660000],
    // fmov d0,x1; smov x0,v0.b[0]
    &[0x9e670020, 0x4e012c00],
];
