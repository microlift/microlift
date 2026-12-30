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

#[test]
fn a_register_reads_back_as_written_whatever_shape_wrote_it() {
    for words in FORWARDED {
        check(words, &integer_inputs());
    }
}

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
