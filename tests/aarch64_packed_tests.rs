//! Whole-register lowerings of A64 vector instructions against the lane-by-lane expansion, which is
//! itself checked against an independent oracle when that is enabled.

use microlift::arch::aarch64::{Aarch64, context::Aarch64RegisterContext as Context};
use microlift::backend::{ArtifactBackend, CraneliftBackend};
use microlift::core::fpenv::FpEnvironment;
use microlift::core::{LifterConfig, lift_to_code, specialize::Specialization};
use microlift::cranelift_codegen::isa::CallConv;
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

/// Unicorn wraps the signed difference of `SABD` and `SABA` on words before taking its magnitude.
/// Hardware does not, and agrees with the lane-by-lane expansion.
#[cfg(feature = "unicorn-oracle")]
fn oracle_diverges(word: u32) -> bool {
    // All but Q, the registers, and the bit that tells the two apart.
    const FIXED: u32 = 0xbfe0_f400;
    const WORD_DIFFERENCE: u32 = 0x0ea0_7400;
    word & FIXED == WORD_DIFFERENCE
}

#[cfg(feature = "unicorn-oracle")]
fn check_oracle(words: &[u32], input: &Context, out: &Context) {
    use unicorn_engine::{Arch, Mode, Prot, RegisterARM64 as Reg, Unicorn};
    if words.iter().copied().any(oracle_diverges) {
        return;
    }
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
fn packed_integer_forms_match_the_lane_by_lane_expansion() {
    in_parallel(PACKED_WORDS, |words| {
        let inputs = integer_inputs();
        for &word in words {
            check(&[word], &inputs);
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

#[test]
fn packed_forms_lower_on_every_target_with_vectors() {
    let words = [PACKED_WORDS, PACKED_SINGLES, PACKED_DOUBLES].concat();
    for triple in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let target: target_lexicon::Triple = triple.parse().unwrap();
        // One region of everything: only the lowering matters.
        for words in words.chunks(64) {
            let config = LifterConfig {
                use_vector_xmm: true,
                specialization: Specialization::for_triple(&target),
                ..Default::default()
            };
            let mut code = lift_to_code::<Aarch64>(&bytes(words), BASE, config).unwrap();
            code.func.signature.call_conv = CallConv::triple_default(&target);
            ArtifactBackend::compile_lifted_to_object(code, Some(triple), None, &[])
                .unwrap_or_else(|err| panic!("{triple}: {err}"));
        }
    }
}

const FIRST: usize = 30;
const LONGEST: usize = 4 * 16;
/// Written around a transfer to notice one that is too long.
const GUARD: u8 = 0xa5;

fn lanes(ctx: &Context, reg: usize) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes.copy_from_slice(&ctx.v[reg % 32].map(u64::to_le_bytes).concat());
    bytes
}

fn check_structures(packed: bool, generic: bool) {
    for &(count, elements, size, [load, store, replicate]) in STRUCTURES {
        let what = format!("{count} x {elements} x {size} packed={packed} generic={generic}");
        let program = |word| Program::new(&[word], packed, generic, FpEnvironment::Emulated);
        let used = count * elements * size;
        let mut memory: [u8; LONGEST] = std::array::from_fn(|i| i as u8 + 1);
        let mut ctx = Context::new();
        ctx.v = std::array::from_fn(|i| [0x0101_0101_0101_0101 * i as u64, !(i as u64)]);
        ctx.x[0] = memory.as_mut_ptr() as u64;

        // Element `e` of register `n` is at `e * count + n`, except that LD1 fills them in turn.
        let position = |n: usize, e: usize| {
            if count == 1 { e } else { e * count + n }
        };
        for (word, repeated) in [(load, false), (replicate, true)] {
            let out = program(word).run(ctx);
            for n in 0..count {
                let mut want = [0; 16];
                for e in 0..elements {
                    let from = size * if repeated { n } else { position(n, e) };
                    want[e * size..][..size].copy_from_slice(&memory[from..][..size]);
                }
                assert_eq!(lanes(&out, FIRST + n), want, "{what} {word:08x} v{n}");
            }
        }

        memory.fill(GUARD);
        ctx.x[0] = memory.as_mut_ptr() as u64;
        program(store).run(ctx);
        let mut want = [GUARD; LONGEST];
        for n in 0..count {
            let register = lanes(&ctx, FIRST + n);
            for e in 0..elements {
                want[size * position(n, e)..][..size]
                    .copy_from_slice(&register[e * size..][..size]);
            }
        }
        assert_eq!(memory, want, "{what} {store:08x}, {used} bytes");
    }
}

#[test]
fn structure_transfers_interleave_the_elements_of_consecutive_registers() {
    for (packed, generic) in [(false, true), (true, true), (true, false)] {
        check_structures(packed, generic);
    }
}

/// Vector forms the packed lowering handles, in assorted shapes.
const PACKED_WORDS: &[u32] = &[
    0x0e228420, // add v0.8b,v1.8b,v2.8b
    0x4e228420, // add v0.16b,v1.16b,v2.16b
    0x0e628420, // add v0.4h,v1.4h,v2.4h
    0x6e628420, // sub v0.8h,v1.8h,v2.8h
    0x2ea28420, // sub v0.2s,v1.2s,v2.2s
    0x6ea28420, // sub v0.4s,v1.4s,v2.4s
    0x6ee28c20, // cmeq v0.2d,v1.2d,v2.2d
    0x2e228c20, // cmeq v0.8b,v1.8b,v2.8b
    0x6e228c20, // cmeq v0.16b,v1.16b,v2.16b
    0x0e623420, // cmgt v0.4h,v1.4h,v2.4h
    0x4e623420, // cmgt v0.8h,v1.8h,v2.8h
    0x0ea23420, // cmgt v0.2s,v1.2s,v2.2s
    0x4ea23c20, // cmge v0.4s,v1.4s,v2.4s
    0x4ee23c20, // cmge v0.2d,v1.2d,v2.2d
    0x0e223c20, // cmge v0.8b,v1.8b,v2.8b
    0x6e223420, // cmhi v0.16b,v1.16b,v2.16b
    0x2e623420, // cmhi v0.4h,v1.4h,v2.4h
    0x6e623420, // cmhi v0.8h,v1.8h,v2.8h
    0x2ea23c20, // cmhs v0.2s,v1.2s,v2.2s
    0x6ea23c20, // cmhs v0.4s,v1.4s,v2.4s
    0x6ee23c20, // cmhs v0.2d,v1.2d,v2.2d
    0x0e228c20, // cmtst v0.8b,v1.8b,v2.8b
    0x4e228c20, // cmtst v0.16b,v1.16b,v2.16b
    0x0e628c20, // cmtst v0.4h,v1.4h,v2.4h
    0x4e62bc20, // addp v0.8h,v1.8h,v2.8h
    0x0ea2bc20, // addp v0.2s,v1.2s,v2.2s
    0x4ea2bc20, // addp v0.4s,v1.4s,v2.4s
    0x0e229c20, // mul v0.8b,v1.8b,v2.8b
    0x4e229c20, // mul v0.16b,v1.16b,v2.16b
    0x0e629c20, // mul v0.4h,v1.4h,v2.4h
    0x4e629420, // mla v0.8h,v1.8h,v2.8h
    0x0ea29420, // mla v0.2s,v1.2s,v2.2s
    0x4ea29420, // mla v0.4s,v1.4s,v2.4s
    0x2e229420, // mls v0.8b,v1.8b,v2.8b
    0x6e229420, // mls v0.16b,v1.16b,v2.16b
    0x2e629420, // mls v0.4h,v1.4h,v2.4h
    0x4e626420, // smax v0.8h,v1.8h,v2.8h
    0x0ea26420, // smax v0.2s,v1.2s,v2.2s
    0x4ea26420, // smax v0.4s,v1.4s,v2.4s
    0x0e226c20, // smin v0.8b,v1.8b,v2.8b
    0x4e226c20, // smin v0.16b,v1.16b,v2.16b
    0x0e626c20, // smin v0.4h,v1.4h,v2.4h
    0x6e626420, // umax v0.8h,v1.8h,v2.8h
    0x2ea26420, // umax v0.2s,v1.2s,v2.2s
    0x6ea26420, // umax v0.4s,v1.4s,v2.4s
    0x2e226c20, // umin v0.8b,v1.8b,v2.8b
    0x6e226c20, // umin v0.16b,v1.16b,v2.16b
    0x2e626c20, // umin v0.4h,v1.4h,v2.4h
    0x4e627420, // sabd v0.8h,v1.8h,v2.8h
    0x0ea27420, // sabd v0.2s,v1.2s,v2.2s
    0x4ea27420, // sabd v0.4s,v1.4s,v2.4s
    0x2e227420, // uabd v0.8b,v1.8b,v2.8b
    0x6e227420, // uabd v0.16b,v1.16b,v2.16b
    0x2e627420, // uabd v0.4h,v1.4h,v2.4h
    0x4e627c20, // saba v0.8h,v1.8h,v2.8h
    0x0ea27c20, // saba v0.2s,v1.2s,v2.2s
    0x4ea27c20, // saba v0.4s,v1.4s,v2.4s
    0x2e227c20, // uaba v0.8b,v1.8b,v2.8b
    0x6e227c20, // uaba v0.16b,v1.16b,v2.16b
    0x2e627c20, // uaba v0.4h,v1.4h,v2.4h
    0x4e620420, // shadd v0.8h,v1.8h,v2.8h
    0x0ea20420, // shadd v0.2s,v1.2s,v2.2s
    0x4ea20420, // shadd v0.4s,v1.4s,v2.4s
    0x2e220420, // uhadd v0.8b,v1.8b,v2.8b
    0x6e220420, // uhadd v0.16b,v1.16b,v2.16b
    0x2e620420, // uhadd v0.4h,v1.4h,v2.4h
    0x4e621420, // srhadd v0.8h,v1.8h,v2.8h
    0x0ea21420, // srhadd v0.2s,v1.2s,v2.2s
    0x4ea21420, // srhadd v0.4s,v1.4s,v2.4s
    0x2e221420, // urhadd v0.8b,v1.8b,v2.8b
    0x6e221420, // urhadd v0.16b,v1.16b,v2.16b
    0x2e621420, // urhadd v0.4h,v1.4h,v2.4h
    0x4e622420, // shsub v0.8h,v1.8h,v2.8h
    0x0ea22420, // shsub v0.2s,v1.2s,v2.2s
    0x4ea22420, // shsub v0.4s,v1.4s,v2.4s
    0x2e222420, // uhsub v0.8b,v1.8b,v2.8b
    0x6e222420, // uhsub v0.16b,v1.16b,v2.16b
    0x2e622420, // uhsub v0.4h,v1.4h,v2.4h
    0x4e62a420, // smaxp v0.8h,v1.8h,v2.8h
    0x0ea2a420, // smaxp v0.2s,v1.2s,v2.2s
    0x4ea2a420, // smaxp v0.4s,v1.4s,v2.4s
    0x0e22ac20, // sminp v0.8b,v1.8b,v2.8b
    0x4e22ac20, // sminp v0.16b,v1.16b,v2.16b
    0x0e62ac20, // sminp v0.4h,v1.4h,v2.4h
    0x6e62a420, // umaxp v0.8h,v1.8h,v2.8h
    0x2ea2a420, // umaxp v0.2s,v1.2s,v2.2s
    0x6ea2a420, // umaxp v0.4s,v1.4s,v2.4s
    0x2e22ac20, // uminp v0.8b,v1.8b,v2.8b
    0x6e22ac20, // uminp v0.16b,v1.16b,v2.16b
    0x2e62ac20, // uminp v0.4h,v1.4h,v2.4h
    0x0e221c20, // and v0.8b,v1.8b,v2.8b
    0x4e221c20, // and v0.16b,v1.16b,v2.16b
    0x0ea21c20, // orr v0.8b,v1.8b,v2.8b
    0x4ea21c20, // orr v0.16b,v1.16b,v2.16b
    0x2e221c20, // eor v0.8b,v1.8b,v2.8b
    0x6e221c20, // eor v0.16b,v1.16b,v2.16b
    0x0e621c20, // bic v0.8b,v1.8b,v2.8b
    0x4e621c20, // bic v0.16b,v1.16b,v2.16b
    0x0ee21c20, // orn v0.8b,v1.8b,v2.8b
    0x4ee21c20, // orn v0.16b,v1.16b,v2.16b
    0x2e621c20, // bsl v0.8b,v1.8b,v2.8b
    0x6e621c20, // bsl v0.16b,v1.16b,v2.16b
    0x2ea21c20, // bit v0.8b,v1.8b,v2.8b
    0x6ea21c20, // bit v0.16b,v1.16b,v2.16b
    0x2ee21c20, // bif v0.8b,v1.8b,v2.8b
    0x6ee21c20, // bif v0.16b,v1.16b,v2.16b
    0x0e023820, // zip1 v0.8b,v1.8b,v2.8b
    0x4e023820, // zip1 v0.16b,v1.16b,v2.16b
    0x0e423820, // zip1 v0.4h,v1.4h,v2.4h
    0x4e423820, // zip1 v0.8h,v1.8h,v2.8h
    0x0e823820, // zip1 v0.2s,v1.2s,v2.2s
    0x4e823820, // zip1 v0.4s,v1.4s,v2.4s
    0x4ec23820, // zip1 v0.2d,v1.2d,v2.2d
    0x0e027820, // zip2 v0.8b,v1.8b,v2.8b
    0x4e027820, // zip2 v0.16b,v1.16b,v2.16b
    0x0e427820, // zip2 v0.4h,v1.4h,v2.4h
    0x4e427820, // zip2 v0.8h,v1.8h,v2.8h
    0x0e827820, // zip2 v0.2s,v1.2s,v2.2s
    0x4e827820, // zip2 v0.4s,v1.4s,v2.4s
    0x4ec27820, // zip2 v0.2d,v1.2d,v2.2d
    0x0e021820, // uzp1 v0.8b,v1.8b,v2.8b
    0x4e021820, // uzp1 v0.16b,v1.16b,v2.16b
    0x0e421820, // uzp1 v0.4h,v1.4h,v2.4h
    0x4e421820, // uzp1 v0.8h,v1.8h,v2.8h
    0x0e821820, // uzp1 v0.2s,v1.2s,v2.2s
    0x4e821820, // uzp1 v0.4s,v1.4s,v2.4s
    0x4ec21820, // uzp1 v0.2d,v1.2d,v2.2d
    0x0e025820, // uzp2 v0.8b,v1.8b,v2.8b
    0x4e025820, // uzp2 v0.16b,v1.16b,v2.16b
    0x0e425820, // uzp2 v0.4h,v1.4h,v2.4h
    0x4e425820, // uzp2 v0.8h,v1.8h,v2.8h
    0x0e825820, // uzp2 v0.2s,v1.2s,v2.2s
    0x4e825820, // uzp2 v0.4s,v1.4s,v2.4s
    0x4ec25820, // uzp2 v0.2d,v1.2d,v2.2d
    0x0e022820, // trn1 v0.8b,v1.8b,v2.8b
    0x4e022820, // trn1 v0.16b,v1.16b,v2.16b
    0x0e422820, // trn1 v0.4h,v1.4h,v2.4h
    0x4e422820, // trn1 v0.8h,v1.8h,v2.8h
    0x0e822820, // trn1 v0.2s,v1.2s,v2.2s
    0x4e822820, // trn1 v0.4s,v1.4s,v2.4s
    0x4ec22820, // trn1 v0.2d,v1.2d,v2.2d
    0x0e026820, // trn2 v0.8b,v1.8b,v2.8b
    0x4e026820, // trn2 v0.16b,v1.16b,v2.16b
    0x0e426820, // trn2 v0.4h,v1.4h,v2.4h
    0x4e426820, // trn2 v0.8h,v1.8h,v2.8h
    0x0e826820, // trn2 v0.2s,v1.2s,v2.2s
    0x4e826820, // trn2 v0.4s,v1.4s,v2.4s
    0x4ec26820, // trn2 v0.2d,v1.2d,v2.2d
    0x5ee28420, // add d0,d1,d2
    0x7ee28420, // sub d0,d1,d2
    0x7ee28c20, // cmeq d0,d1,d2
    0x5ee23420, // cmgt d0,d1,d2
    0x7ee23c20, // cmhs d0,d1,d2
    0x5ee28c20, // cmtst d0,d1,d2
    0x4e609820, // cmeq v0.8h,v1.8h,#0
    0x5ee09820, // cmeq d0,d1,#0
    0x4e608820, // cmgt v0.8h,v1.8h,#0
    0x5ee08820, // cmgt d0,d1,#0
    0x6e608820, // cmge v0.8h,v1.8h,#0
    0x7ee08820, // cmge d0,d1,#0
    0x6e609820, // cmle v0.8h,v1.8h,#0
    0x7ee09820, // cmle d0,d1,#0
    0x4e60a820, // cmlt v0.8h,v1.8h,#0
    0x5ee0a820, // cmlt d0,d1,#0
    0x0e20b820, // abs v0.8b,v1.8b
    0x4e20b820, // abs v0.16b,v1.16b
    0x0e60b820, // abs v0.4h,v1.4h
    0x4e60b820, // abs v0.8h,v1.8h
    0x0ea0b820, // abs v0.2s,v1.2s
    0x4ea0b820, // abs v0.4s,v1.4s
    0x4ee0b820, // abs v0.2d,v1.2d
    0x2e20b820, // neg v0.8b,v1.8b
    0x6e20b820, // neg v0.16b,v1.16b
    0x2e60b820, // neg v0.4h,v1.4h
    0x6e60b820, // neg v0.8h,v1.8h
    0x2ea0b820, // neg v0.2s,v1.2s
    0x6ea0b820, // neg v0.4s,v1.4s
    0x6ee0b820, // neg v0.2d,v1.2d
    0x2e205820, // mvn v0.8b,v1.8b
    0x6e205820, // mvn v0.16b,v1.16b
    0x0e205820, // cnt v0.8b,v1.8b
    0x4e205820, // cnt v0.16b,v1.16b
    0x5ee0b820, // abs d0,d1
    0x7ee0b820, // neg d0,d1
    0x2ea0f820, // fneg v0.2s,v1.2s
    0x6ee0f820, // fneg v0.2d,v1.2d
    0x4ea0f820, // fabs v0.4s,v1.4s
    0x6e604820, // clz v0.8h,v1.8h
    0x2e605820, // rbit v0.8b,v1.8b
    0x0e201820, // rev16 v0.8b,v1.8b
    0x4e201820, // rev16 v0.16b,v1.16b
    0x6e200820, // rev32 v0.16b,v1.16b
    0x2e600820, // rev32 v0.4h,v1.4h
    0x0e200820, // rev64 v0.8b,v1.8b
    0x4e600820, // rev64 v0.8h,v1.8h
    0x4ea00820, // rev64 v0.4s,v1.4s
    0x6e020020, // ext v0.16b,v1.16b,v2.16b,#0
    0x6e027820, // ext v0.16b,v1.16b,v2.16b,#15
    0x6e024020, // ext v0.16b,v1.16b,v2.16b,#8
    0x2e020820, // ext v0.8b,v1.8b,v2.8b,#1
    0x2e023820, // ext v0.8b,v1.8b,v2.8b,#7
    0x2f080420, // ushr v0.8b,v1.8b,#8
    0x2f0b0420, // ushr v0.8b,v1.8b,#5
    0x6f080420, // ushr v0.16b,v1.16b,#8
    0x6f0f0420, // ushr v0.16b,v1.16b,#1
    0x2f100420, // ushr v0.4h,v1.4h,#16
    0x2f170420, // ushr v0.4h,v1.4h,#9
    0x6f100420, // ushr v0.8h,v1.8h,#16
    0x6f1f0420, // ushr v0.8h,v1.8h,#1
    0x2f200420, // ushr v0.2s,v1.2s,#32
    0x2f2f0420, // ushr v0.2s,v1.2s,#17
    0x6f200420, // ushr v0.4s,v1.4s,#32
    0x6f3f0420, // ushr v0.4s,v1.4s,#1
    0x6f400420, // ushr v0.2d,v1.2d,#64
    0x6f5f0420, // ushr v0.2d,v1.2d,#33
    0x7f400420, // ushr d0,d1,#64
    0x0f080420, // sshr v0.8b,v1.8b,#8
    0x0f0b0420, // sshr v0.8b,v1.8b,#5
    0x4f080420, // sshr v0.16b,v1.16b,#8
    0x4f0f0420, // sshr v0.16b,v1.16b,#1
    0x0f100420, // sshr v0.4h,v1.4h,#16
    0x0f170420, // sshr v0.4h,v1.4h,#9
    0x4f100420, // sshr v0.8h,v1.8h,#16
    0x4f1f0420, // sshr v0.8h,v1.8h,#1
    0x0f200420, // sshr v0.2s,v1.2s,#32
    0x0f2f0420, // sshr v0.2s,v1.2s,#17
    0x4f200420, // sshr v0.4s,v1.4s,#32
    0x4f3f0420, // sshr v0.4s,v1.4s,#1
    0x4f400420, // sshr v0.2d,v1.2d,#64
    0x4f5f0420, // sshr v0.2d,v1.2d,#33
    0x5f400420, // sshr d0,d1,#64
    0x0f082420, // srshr v0.8b,v1.8b,#8
    0x0f0b2420, // srshr v0.8b,v1.8b,#5
    0x4f082420, // srshr v0.16b,v1.16b,#8
    0x4f0f2420, // srshr v0.16b,v1.16b,#1
    0x0f102420, // srshr v0.4h,v1.4h,#16
    0x0f172420, // srshr v0.4h,v1.4h,#9
    0x4f102420, // srshr v0.8h,v1.8h,#16
    0x4f1f2420, // srshr v0.8h,v1.8h,#1
    0x0f202420, // srshr v0.2s,v1.2s,#32
    0x0f2f2420, // srshr v0.2s,v1.2s,#17
    0x4f202420, // srshr v0.4s,v1.4s,#32
    0x4f3f2420, // srshr v0.4s,v1.4s,#1
    0x4f402420, // srshr v0.2d,v1.2d,#64
    0x4f5f2420, // srshr v0.2d,v1.2d,#33
    0x5f402420, // srshr d0,d1,#64
    0x2f082420, // urshr v0.8b,v1.8b,#8
    0x2f0b2420, // urshr v0.8b,v1.8b,#5
    0x6f082420, // urshr v0.16b,v1.16b,#8
    0x6f0f2420, // urshr v0.16b,v1.16b,#1
    0x2f102420, // urshr v0.4h,v1.4h,#16
    0x2f172420, // urshr v0.4h,v1.4h,#9
    0x6f102420, // urshr v0.8h,v1.8h,#16
    0x6f1f2420, // urshr v0.8h,v1.8h,#1
    0x2f202420, // urshr v0.2s,v1.2s,#32
    0x2f2f2420, // urshr v0.2s,v1.2s,#17
    0x6f202420, // urshr v0.4s,v1.4s,#32
    0x6f3f2420, // urshr v0.4s,v1.4s,#1
    0x6f402420, // urshr v0.2d,v1.2d,#64
    0x6f5f2420, // urshr v0.2d,v1.2d,#33
    0x7f402420, // urshr d0,d1,#64
    0x0f081420, // ssra v0.8b,v1.8b,#8
    0x0f0b1420, // ssra v0.8b,v1.8b,#5
    0x4f081420, // ssra v0.16b,v1.16b,#8
    0x4f0f1420, // ssra v0.16b,v1.16b,#1
    0x0f101420, // ssra v0.4h,v1.4h,#16
    0x0f171420, // ssra v0.4h,v1.4h,#9
    0x4f101420, // ssra v0.8h,v1.8h,#16
    0x4f1f1420, // ssra v0.8h,v1.8h,#1
    0x0f201420, // ssra v0.2s,v1.2s,#32
    0x0f2f1420, // ssra v0.2s,v1.2s,#17
    0x4f201420, // ssra v0.4s,v1.4s,#32
    0x4f3f1420, // ssra v0.4s,v1.4s,#1
    0x4f401420, // ssra v0.2d,v1.2d,#64
    0x4f5f1420, // ssra v0.2d,v1.2d,#33
    0x5f401420, // ssra d0,d1,#64
    0x2f081420, // usra v0.8b,v1.8b,#8
    0x2f0b1420, // usra v0.8b,v1.8b,#5
    0x6f081420, // usra v0.16b,v1.16b,#8
    0x6f0f1420, // usra v0.16b,v1.16b,#1
    0x2f101420, // usra v0.4h,v1.4h,#16
    0x2f171420, // usra v0.4h,v1.4h,#9
    0x6f101420, // usra v0.8h,v1.8h,#16
    0x6f1f1420, // usra v0.8h,v1.8h,#1
    0x2f201420, // usra v0.2s,v1.2s,#32
    0x2f2f1420, // usra v0.2s,v1.2s,#17
    0x6f201420, // usra v0.4s,v1.4s,#32
    0x6f3f1420, // usra v0.4s,v1.4s,#1
    0x6f401420, // usra v0.2d,v1.2d,#64
    0x6f5f1420, // usra v0.2d,v1.2d,#33
    0x7f401420, // usra d0,d1,#64
    0x0f083420, // srsra v0.8b,v1.8b,#8
    0x0f0b3420, // srsra v0.8b,v1.8b,#5
    0x4f083420, // srsra v0.16b,v1.16b,#8
    0x4f0f3420, // srsra v0.16b,v1.16b,#1
    0x0f103420, // srsra v0.4h,v1.4h,#16
    0x0f173420, // srsra v0.4h,v1.4h,#9
    0x4f103420, // srsra v0.8h,v1.8h,#16
    0x4f1f3420, // srsra v0.8h,v1.8h,#1
    0x0f203420, // srsra v0.2s,v1.2s,#32
    0x0f2f3420, // srsra v0.2s,v1.2s,#17
    0x4f203420, // srsra v0.4s,v1.4s,#32
    0x4f3f3420, // srsra v0.4s,v1.4s,#1
    0x4f403420, // srsra v0.2d,v1.2d,#64
    0x4f5f3420, // srsra v0.2d,v1.2d,#33
    0x5f403420, // srsra d0,d1,#64
    0x2f083420, // ursra v0.8b,v1.8b,#8
    0x2f0b3420, // ursra v0.8b,v1.8b,#5
    0x6f083420, // ursra v0.16b,v1.16b,#8
    0x6f0f3420, // ursra v0.16b,v1.16b,#1
    0x2f103420, // ursra v0.4h,v1.4h,#16
    0x2f173420, // ursra v0.4h,v1.4h,#9
    0x6f103420, // ursra v0.8h,v1.8h,#16
    0x6f1f3420, // ursra v0.8h,v1.8h,#1
    0x2f203420, // ursra v0.2s,v1.2s,#32
    0x2f2f3420, // ursra v0.2s,v1.2s,#17
    0x6f203420, // ursra v0.4s,v1.4s,#32
    0x6f3f3420, // ursra v0.4s,v1.4s,#1
    0x6f403420, // ursra v0.2d,v1.2d,#64
    0x6f5f3420, // ursra v0.2d,v1.2d,#33
    0x7f403420, // ursra d0,d1,#64
    0x2f084420, // sri v0.8b,v1.8b,#8
    0x2f0b4420, // sri v0.8b,v1.8b,#5
    0x6f084420, // sri v0.16b,v1.16b,#8
    0x6f0f4420, // sri v0.16b,v1.16b,#1
    0x2f104420, // sri v0.4h,v1.4h,#16
    0x2f174420, // sri v0.4h,v1.4h,#9
    0x6f104420, // sri v0.8h,v1.8h,#16
    0x6f1f4420, // sri v0.8h,v1.8h,#1
    0x2f204420, // sri v0.2s,v1.2s,#32
    0x2f2f4420, // sri v0.2s,v1.2s,#17
    0x6f204420, // sri v0.4s,v1.4s,#32
    0x6f3f4420, // sri v0.4s,v1.4s,#1
    0x6f404420, // sri v0.2d,v1.2d,#64
    0x6f5f4420, // sri v0.2d,v1.2d,#33
    0x7f404420, // sri d0,d1,#64
    0x0f085420, // shl v0.8b,v1.8b,#0
    0x4f0f5420, // shl v0.16b,v1.16b,#7
    0x0f1f5420, // shl v0.4h,v1.4h,#15
    0x4f105420, // shl v0.8h,v1.8h,#0
    0x0f3f5420, // shl v0.2s,v1.2s,#31
    0x4f3f5420, // shl v0.4s,v1.4s,#31
    0x4f405420, // shl v0.2d,v1.2d,#0
    0x5f455420, // shl d0,d1,#5
    0x2f085420, // sli v0.8b,v1.8b,#0
    0x6f0f5420, // sli v0.16b,v1.16b,#7
    0x2f1f5420, // sli v0.4h,v1.4h,#15
    0x6f105420, // sli v0.8h,v1.8h,#0
    0x2f3f5420, // sli v0.2s,v1.2s,#31
    0x6f3f5420, // sli v0.4s,v1.4s,#31
    0x6f405420, // sli v0.2d,v1.2d,#0
    0x7f455420, // sli d0,d1,#5
    0x0e212820, // xtn v0.8b,v1.8h
    0x4e212820, // xtn2 v0.16b,v1.8h
    0x0f088420, // shrn v0.8b,v1.8h,#8
    0x0f0d8420, // shrn v0.8b,v1.8h,#3
    0x4f088420, // shrn2 v0.16b,v1.8h,#8
    0x4f0f8420, // shrn2 v0.16b,v1.8h,#1
    0x0f088c20, // rshrn v0.8b,v1.8h,#8
    0x0f0d8c20, // rshrn v0.8b,v1.8h,#3
    0x4f088c20, // rshrn2 v0.16b,v1.8h,#8
    0x4f0f8c20, // rshrn2 v0.16b,v1.8h,#1
    0x0e224020, // addhn v0.8b,v1.8h,v2.8h
    0x4e224020, // addhn2 v0.16b,v1.8h,v2.8h
    0x0e226020, // subhn v0.8b,v1.8h,v2.8h
    0x4e226020, // subhn2 v0.16b,v1.8h,v2.8h
    0x2e224020, // raddhn v0.8b,v1.8h,v2.8h
    0x6e224020, // raddhn2 v0.16b,v1.8h,v2.8h
    0x2e226020, // rsubhn v0.8b,v1.8h,v2.8h
    0x6e226020, // rsubhn2 v0.16b,v1.8h,v2.8h
    0x0e220020, // saddl v0.8h,v1.8b,v2.8b
    0x4e220020, // saddl2 v0.8h,v1.16b,v2.16b
    0x0e221020, // saddw v0.8h,v1.8h,v2.8b
    0x4e221020, // saddw2 v0.8h,v1.8h,v2.16b
    0x2e220020, // uaddl v0.8h,v1.8b,v2.8b
    0x6e220020, // uaddl2 v0.8h,v1.16b,v2.16b
    0x2e221020, // uaddw v0.8h,v1.8h,v2.8b
    0x6e221020, // uaddw2 v0.8h,v1.8h,v2.16b
    0x0e222020, // ssubl v0.8h,v1.8b,v2.8b
    0x4e222020, // ssubl2 v0.8h,v1.16b,v2.16b
    0x0e223020, // ssubw v0.8h,v1.8h,v2.8b
    0x4e223020, // ssubw2 v0.8h,v1.8h,v2.16b
    0x2e222020, // usubl v0.8h,v1.8b,v2.8b
    0x6e222020, // usubl2 v0.8h,v1.16b,v2.16b
    0x2e223020, // usubw v0.8h,v1.8h,v2.8b
    0x6e223020, // usubw2 v0.8h,v1.8h,v2.16b
    0x0e22c020, // smull v0.8h,v1.8b,v2.8b
    0x4e22c020, // smull2 v0.8h,v1.16b,v2.16b
    0x2e22c020, // umull v0.8h,v1.8b,v2.8b
    0x6e22c020, // umull2 v0.8h,v1.16b,v2.16b
    0x0e228020, // smlal v0.8h,v1.8b,v2.8b
    0x4e228020, // smlal2 v0.8h,v1.16b,v2.16b
    0x2e228020, // umlal v0.8h,v1.8b,v2.8b
    0x6e228020, // umlal2 v0.8h,v1.16b,v2.16b
    0x0e22a020, // smlsl v0.8h,v1.8b,v2.8b
    0x4e22a020, // smlsl2 v0.8h,v1.16b,v2.16b
    0x2e22a020, // umlsl v0.8h,v1.8b,v2.8b
    0x6e22a020, // umlsl2 v0.8h,v1.16b,v2.16b
    0x0e227020, // sabdl v0.8h,v1.8b,v2.8b
    0x4e227020, // sabdl2 v0.8h,v1.16b,v2.16b
    0x2e227020, // uabdl v0.8h,v1.8b,v2.8b
    0x6e227020, // uabdl2 v0.8h,v1.16b,v2.16b
    0x0e225020, // sabal v0.8h,v1.8b,v2.8b
    0x4e225020, // sabal2 v0.8h,v1.16b,v2.16b
    0x2e225020, // uabal v0.8h,v1.8b,v2.8b
    0x6e225020, // uabal2 v0.8h,v1.16b,v2.16b
    0x0f08a420, // sshll v0.8h,v1.8b,#0
    0x4f0fa420, // sshll2 v0.8h,v1.16b,#7
    0x2f08a420, // ushll v0.8h,v1.8b,#0
    0x6f0fa420, // ushll2 v0.8h,v1.16b,#7
    0x2e213820, // shll v0.8h,v1.8b,#8
    0x6e213820, // shll2 v0.8h,v1.16b,#8
    0x0e612820, // xtn v0.4h,v1.4s
    0x4e612820, // xtn2 v0.8h,v1.4s
    0x0f108420, // shrn v0.4h,v1.4s,#16
    0x0f1d8420, // shrn v0.4h,v1.4s,#3
    0x4f108420, // shrn2 v0.8h,v1.4s,#16
    0x4f1f8420, // shrn2 v0.8h,v1.4s,#1
    0x0f108c20, // rshrn v0.4h,v1.4s,#16
    0x0f1d8c20, // rshrn v0.4h,v1.4s,#3
    0x4f108c20, // rshrn2 v0.8h,v1.4s,#16
    0x4f1f8c20, // rshrn2 v0.8h,v1.4s,#1
    0x0e624020, // addhn v0.4h,v1.4s,v2.4s
    0x4e624020, // addhn2 v0.8h,v1.4s,v2.4s
    0x0e626020, // subhn v0.4h,v1.4s,v2.4s
    0x4e626020, // subhn2 v0.8h,v1.4s,v2.4s
    0x2e624020, // raddhn v0.4h,v1.4s,v2.4s
    0x6e624020, // raddhn2 v0.8h,v1.4s,v2.4s
    0x2e626020, // rsubhn v0.4h,v1.4s,v2.4s
    0x6e626020, // rsubhn2 v0.8h,v1.4s,v2.4s
    0x0e620020, // saddl v0.4s,v1.4h,v2.4h
    0x4e620020, // saddl2 v0.4s,v1.8h,v2.8h
    0x0e621020, // saddw v0.4s,v1.4s,v2.4h
    0x4e621020, // saddw2 v0.4s,v1.4s,v2.8h
    0x2e620020, // uaddl v0.4s,v1.4h,v2.4h
    0x6e620020, // uaddl2 v0.4s,v1.8h,v2.8h
    0x2e621020, // uaddw v0.4s,v1.4s,v2.4h
    0x6e621020, // uaddw2 v0.4s,v1.4s,v2.8h
    0x0e622020, // ssubl v0.4s,v1.4h,v2.4h
    0x4e622020, // ssubl2 v0.4s,v1.8h,v2.8h
    0x0e623020, // ssubw v0.4s,v1.4s,v2.4h
    0x4e623020, // ssubw2 v0.4s,v1.4s,v2.8h
    0x2e622020, // usubl v0.4s,v1.4h,v2.4h
    0x6e622020, // usubl2 v0.4s,v1.8h,v2.8h
    0x2e623020, // usubw v0.4s,v1.4s,v2.4h
    0x6e623020, // usubw2 v0.4s,v1.4s,v2.8h
    0x0e62c020, // smull v0.4s,v1.4h,v2.4h
    0x4e62c020, // smull2 v0.4s,v1.8h,v2.8h
    0x2e62c020, // umull v0.4s,v1.4h,v2.4h
    0x6e62c020, // umull2 v0.4s,v1.8h,v2.8h
    0x0e628020, // smlal v0.4s,v1.4h,v2.4h
    0x4e628020, // smlal2 v0.4s,v1.8h,v2.8h
    0x2e628020, // umlal v0.4s,v1.4h,v2.4h
    0x6e628020, // umlal2 v0.4s,v1.8h,v2.8h
    0x0e62a020, // smlsl v0.4s,v1.4h,v2.4h
    0x4e62a020, // smlsl2 v0.4s,v1.8h,v2.8h
    0x2e62a020, // umlsl v0.4s,v1.4h,v2.4h
    0x6e62a020, // umlsl2 v0.4s,v1.8h,v2.8h
    0x0e627020, // sabdl v0.4s,v1.4h,v2.4h
    0x4e627020, // sabdl2 v0.4s,v1.8h,v2.8h
    0x2e627020, // uabdl v0.4s,v1.4h,v2.4h
    0x6e627020, // uabdl2 v0.4s,v1.8h,v2.8h
    0x0e625020, // sabal v0.4s,v1.4h,v2.4h
    0x4e625020, // sabal2 v0.4s,v1.8h,v2.8h
    0x2e625020, // uabal v0.4s,v1.4h,v2.4h
    0x6e625020, // uabal2 v0.4s,v1.8h,v2.8h
    0x0f10a420, // sshll v0.4s,v1.4h,#0
    0x4f1fa420, // sshll2 v0.4s,v1.8h,#15
    0x2f10a420, // ushll v0.4s,v1.4h,#0
    0x6f1fa420, // ushll2 v0.4s,v1.8h,#15
    0x2e613820, // shll v0.4s,v1.4h,#16
    0x6e613820, // shll2 v0.4s,v1.8h,#16
    0x0ea12820, // xtn v0.2s,v1.2d
    0x4ea12820, // xtn2 v0.4s,v1.2d
    0x0f208420, // shrn v0.2s,v1.2d,#32
    0x0f3d8420, // shrn v0.2s,v1.2d,#3
    0x4f208420, // shrn2 v0.4s,v1.2d,#32
    0x4f3f8420, // shrn2 v0.4s,v1.2d,#1
    0x0f208c20, // rshrn v0.2s,v1.2d,#32
    0x0f3d8c20, // rshrn v0.2s,v1.2d,#3
    0x4f208c20, // rshrn2 v0.4s,v1.2d,#32
    0x4f3f8c20, // rshrn2 v0.4s,v1.2d,#1
    0x0ea24020, // addhn v0.2s,v1.2d,v2.2d
    0x4ea24020, // addhn2 v0.4s,v1.2d,v2.2d
    0x0ea26020, // subhn v0.2s,v1.2d,v2.2d
    0x4ea26020, // subhn2 v0.4s,v1.2d,v2.2d
    0x2ea24020, // raddhn v0.2s,v1.2d,v2.2d
    0x6ea24020, // raddhn2 v0.4s,v1.2d,v2.2d
    0x2ea26020, // rsubhn v0.2s,v1.2d,v2.2d
    0x6ea26020, // rsubhn2 v0.4s,v1.2d,v2.2d
    0x0ea20020, // saddl v0.2d,v1.2s,v2.2s
    0x4ea20020, // saddl2 v0.2d,v1.4s,v2.4s
    0x0ea21020, // saddw v0.2d,v1.2d,v2.2s
    0x4ea21020, // saddw2 v0.2d,v1.2d,v2.4s
    0x2ea20020, // uaddl v0.2d,v1.2s,v2.2s
    0x6ea20020, // uaddl2 v0.2d,v1.4s,v2.4s
    0x2ea21020, // uaddw v0.2d,v1.2d,v2.2s
    0x6ea21020, // uaddw2 v0.2d,v1.2d,v2.4s
    0x0ea22020, // ssubl v0.2d,v1.2s,v2.2s
    0x4ea22020, // ssubl2 v0.2d,v1.4s,v2.4s
    0x0ea23020, // ssubw v0.2d,v1.2d,v2.2s
    0x4ea23020, // ssubw2 v0.2d,v1.2d,v2.4s
    0x2ea22020, // usubl v0.2d,v1.2s,v2.2s
    0x6ea22020, // usubl2 v0.2d,v1.4s,v2.4s
    0x2ea23020, // usubw v0.2d,v1.2d,v2.2s
    0x6ea23020, // usubw2 v0.2d,v1.2d,v2.4s
    0x0ea2c020, // smull v0.2d,v1.2s,v2.2s
    0x4ea2c020, // smull2 v0.2d,v1.4s,v2.4s
    0x2ea2c020, // umull v0.2d,v1.2s,v2.2s
    0x6ea2c020, // umull2 v0.2d,v1.4s,v2.4s
    0x0ea28020, // smlal v0.2d,v1.2s,v2.2s
    0x4ea28020, // smlal2 v0.2d,v1.4s,v2.4s
    0x2ea28020, // umlal v0.2d,v1.2s,v2.2s
    0x6ea28020, // umlal2 v0.2d,v1.4s,v2.4s
    0x0ea2a020, // smlsl v0.2d,v1.2s,v2.2s
    0x4ea2a020, // smlsl2 v0.2d,v1.4s,v2.4s
    0x2ea2a020, // umlsl v0.2d,v1.2s,v2.2s
    0x6ea2a020, // umlsl2 v0.2d,v1.4s,v2.4s
    0x0ea27020, // sabdl v0.2d,v1.2s,v2.2s
    0x4ea27020, // sabdl2 v0.2d,v1.4s,v2.4s
    0x2ea27020, // uabdl v0.2d,v1.2s,v2.2s
    0x6ea27020, // uabdl2 v0.2d,v1.4s,v2.4s
    0x0ea25020, // sabal v0.2d,v1.2s,v2.2s
    0x4ea25020, // sabal2 v0.2d,v1.4s,v2.4s
    0x2ea25020, // uabal v0.2d,v1.2s,v2.2s
    0x6ea25020, // uabal2 v0.2d,v1.4s,v2.4s
    0x0f20a420, // sshll v0.2d,v1.2s,#0
    0x4f3fa420, // sshll2 v0.2d,v1.4s,#31
    0x2f20a420, // ushll v0.2d,v1.2s,#0
    0x6f3fa420, // ushll2 v0.2d,v1.4s,#31
    0x2ea13820, // shll v0.2d,v1.2s,#32
    0x6ea13820, // shll2 v0.2d,v1.4s,#32
    0x0f72a820, // smull v0.4s,v1.4h,v2.h[7]
    0x4f72a020, // smull2 v0.4s,v1.8h,v2.h[3]
    0x0fa2a820, // smull v0.2d,v1.2s,v2.s[3]
    0x4f82a020, // smull2 v0.2d,v1.4s,v2.s[0]
    0x2f72a820, // umull v0.4s,v1.4h,v2.h[7]
    0x6f72a020, // umull2 v0.4s,v1.8h,v2.h[3]
    0x2fa2a820, // umull v0.2d,v1.2s,v2.s[3]
    0x6f82a020, // umull2 v0.2d,v1.4s,v2.s[0]
    0x0f722820, // smlal v0.4s,v1.4h,v2.h[7]
    0x4f722020, // smlal2 v0.4s,v1.8h,v2.h[3]
    0x0fa22820, // smlal v0.2d,v1.2s,v2.s[3]
    0x4f822020, // smlal2 v0.2d,v1.4s,v2.s[0]
    0x2f726820, // umlsl v0.4s,v1.4h,v2.h[7]
    0x6f726020, // umlsl2 v0.4s,v1.8h,v2.h[3]
    0x2fa26820, // umlsl v0.2d,v1.2s,v2.s[3]
    0x6f826020, // umlsl2 v0.2d,v1.4s,v2.s[0]
    0x0f528820, // mul v0.4h,v1.4h,v2.h[5]
    0x4f528020, // mul v0.8h,v1.8h,v2.h[1]
    0x4f828820, // mul v0.4s,v1.4s,v2.s[2]
    0x2f520820, // mla v0.4h,v1.4h,v2.h[5]
    0x6f520020, // mla v0.8h,v1.8h,v2.h[1]
    0x6f820820, // mla v0.4s,v1.4s,v2.s[2]
    0x2f524820, // mls v0.4h,v1.4h,v2.h[5]
    0x6f524020, // mls v0.8h,v1.8h,v2.h[1]
    0x6f824820, // mls v0.4s,v1.4s,v2.s[2]
    0x0e202820, // saddlp v0.4h,v1.8b
    0x4e202820, // saddlp v0.8h,v1.16b
    0x0e602820, // saddlp v0.2s,v1.4h
    0x4e602820, // saddlp v0.4s,v1.8h
    0x0ea02820, // saddlp v0.1d,v1.2s
    0x4ea02820, // saddlp v0.2d,v1.4s
    0x2e202820, // uaddlp v0.4h,v1.8b
    0x6e202820, // uaddlp v0.8h,v1.16b
    0x2e602820, // uaddlp v0.2s,v1.4h
    0x6e602820, // uaddlp v0.4s,v1.8h
    0x2ea02820, // uaddlp v0.1d,v1.2s
    0x6ea02820, // uaddlp v0.2d,v1.4s
    0x0e206820, // sadalp v0.4h,v1.8b
    0x4e206820, // sadalp v0.8h,v1.16b
    0x0e606820, // sadalp v0.2s,v1.4h
    0x4e606820, // sadalp v0.4s,v1.8h
    0x0ea06820, // sadalp v0.1d,v1.2s
    0x4ea06820, // sadalp v0.2d,v1.4s
    0x2e206820, // uadalp v0.4h,v1.8b
    0x6e206820, // uadalp v0.8h,v1.16b
    0x2e606820, // uadalp v0.2s,v1.4h
    0x6e606820, // uadalp v0.4s,v1.8h
    0x2ea06820, // uadalp v0.1d,v1.2s
    0x6ea06820, // uadalp v0.2d,v1.4s
    0x5ef1b820, // addp d0,v1.2d
    0x0e31b820, // addv b0,v1.8b
    0x4e31b820, // addv b0,v1.16b
    0x0e71b820, // addv h0,v1.4h
    0x4e71b820, // addv h0,v1.8h
    0x4eb1b820, // addv s0,v1.4s
    0x0e30a820, // smaxv b0,v1.8b
    0x4e30a820, // smaxv b0,v1.16b
    0x0e70a820, // smaxv h0,v1.4h
    0x4e70a820, // smaxv h0,v1.8h
    0x4eb0a820, // smaxv s0,v1.4s
    0x0e31a820, // sminv b0,v1.8b
    0x4e31a820, // sminv b0,v1.16b
    0x0e71a820, // sminv h0,v1.4h
    0x4e71a820, // sminv h0,v1.8h
    0x4eb1a820, // sminv s0,v1.4s
    0x2e30a820, // umaxv b0,v1.8b
    0x6e30a820, // umaxv b0,v1.16b
    0x2e70a820, // umaxv h0,v1.4h
    0x6e70a820, // umaxv h0,v1.8h
    0x6eb0a820, // umaxv s0,v1.4s
    0x2e31a820, // uminv b0,v1.8b
    0x6e31a820, // uminv b0,v1.16b
    0x2e71a820, // uminv h0,v1.4h
    0x6e71a820, // uminv h0,v1.8h
    0x6eb1a820, // uminv s0,v1.4s
    0x0e303820, // saddlv h0,v1.8b
    0x4e303820, // saddlv h0,v1.16b
    0x0e703820, // saddlv s0,v1.4h
    0x4e703820, // saddlv s0,v1.8h
    0x4eb03820, // saddlv d0,v1.4s
    0x2e303820, // uaddlv h0,v1.8b
    0x6e303820, // uaddlv h0,v1.16b
    0x2e703820, // uaddlv s0,v1.4h
    0x6e703820, // uaddlv s0,v1.8h
    0x6eb03820, // uaddlv d0,v1.4s
    0x0e829420, // sdot v0.2s,v1.8b,v2.8b
    0x0fa2e820, // sdot v0.2s,v1.8b,v2.4b[3]
    0x4fa2e020, // sdot v0.4s,v1.16b,v2.4b[1]
    0x2e829420, // udot v0.2s,v1.8b,v2.8b
    0x2fa2e820, // udot v0.2s,v1.8b,v2.4b[3]
    0x6fa2e020, // udot v0.4s,v1.16b,v2.4b[1]
    0x0f04e780, // movi v0.8b,#0x9c
    0x4f04e780, // movi v0.16b,#0x9c
    0x0f00a640, // movi v0.4h,#0x12,lsl #8
    0x4f00d640, // movi v0.4s,#0x12,msl #16
    0x2f05e4c0, // movi d0,#0xff00ff0000ffff00
    0x6f05e4c0, // movi v0.2d,#0xff00ff0000ffff00
    0x6f00e400, // movi v0.2d,#0
    0x0f00e400, // movi v0.8b,#0
    0x2f006640, // mvni v0.2s,#0x12,lsl #24
    0x6f008400, // mvni v0.8h,#0
    0x0f04b420, // orr v0.4h,#0x81,lsl #8
    0x4f045420, // orr v0.4s,#0x81,lsl #16
    0x2f041420, // bic v0.2s,#0x81
    0x6f049420, // bic v0.8h,#0x81
    0x0f07f700, // fmov v0.2s,#-1.5
    0x4f00f400, // fmov v0.4s,#2.0
    0x6f03f400, // fmov v0.2d,#0.5
    0x1e2e1000, // fmov s0,#1.0
    0x1e711000, // fmov d0,#-3.0
    0x1e204020, // fmov s0,s1
    0x1e604020, // fmov d0,d1
    0x0e1b0420, // dup v0.8b,v1.b[13]
    0x4e050420, // dup v0.16b,v1.b[2]
    0x0e1e0420, // dup v0.4h,v1.h[7]
    0x0e1c0420, // dup v0.2s,v1.s[3]
    0x4e180420, // dup v0.2d,v1.d[1]
    0x0e010c20, // dup v0.8b,w1
    0x4e040c20, // dup v0.4s,w1
    0x4e080c20, // dup v0.2d,x1
    0x5e130420, // mov b0,v1.b[9]
    0x5e1a0420, // mov h0,v1.h[6]
    0x5e140420, // mov s0,v1.s[2]
    0x5e180420, // mov d0,v1.d[1]
    0x6e077420, // mov v0.b[3],v1.b[14]
    0x6e162420, // mov v0.h[5],v1.h[2]
    0x6e0c6420, // mov v0.s[1],v1.s[3]
    0x6e180420, // mov v0.d[1],v1.d[0]
    0x4e081c20, // mov v0.d[0],x1
    0x4e141c20, // mov v0.s[2],w1
    0x1e270020, // fmov s0,w1
    0x9e670020, // fmov d0,x1
    0x9eaf0020, // fmov v0.d[1],x1
    0x9e660020, // fmov x0,d1
    0x1e260020, // fmov w0,s1
    0x0e0f3c20, // umov w0,v1.b[7]
    0x4e0e2c20, // smov x0,v1.h[3]
    0x1e620c20, // fcsel d0,d1,d2,eq
    0x1e22bc20, // fcsel s0,s1,s2,lt
    0x0e020020, // tbl v0.8b,{v1.16b},v2.8b
];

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

/// How many registers from V30 on, how many lanes of how many bytes, and the `LDn`, `STn` and
/// `LDnR` that transfer them.
const STRUCTURES: &[(usize, usize, usize, [u32; 3])] = &[
    (1, 16, 1, [0x4c40701e, 0x4c00701e, 0x4d40c01e]), // 1 x .16b
    (2, 16, 1, [0x4c40801e, 0x4c00801e, 0x4d60c01e]), // 2 x .16b
    (3, 16, 1, [0x4c40401e, 0x4c00401e, 0x4d40e01e]), // 3 x .16b
    (4, 16, 1, [0x4c40001e, 0x4c00001e, 0x4d60e01e]), // 4 x .16b
    (1, 8, 2, [0x4c40741e, 0x4c00741e, 0x4d40c41e]),  // 1 x .8h
    (2, 8, 2, [0x4c40841e, 0x4c00841e, 0x4d60c41e]),  // 2 x .8h
    (3, 8, 2, [0x4c40441e, 0x4c00441e, 0x4d40e41e]),  // 3 x .8h
    (4, 8, 2, [0x4c40041e, 0x4c00041e, 0x4d60e41e]),  // 4 x .8h
    (1, 4, 4, [0x4c40781e, 0x4c00781e, 0x4d40c81e]),  // 1 x .4s
    (2, 4, 4, [0x4c40881e, 0x4c00881e, 0x4d60c81e]),  // 2 x .4s
    (3, 4, 4, [0x4c40481e, 0x4c00481e, 0x4d40e81e]),  // 3 x .4s
    (4, 4, 4, [0x4c40081e, 0x4c00081e, 0x4d60e81e]),  // 4 x .4s
    (1, 2, 8, [0x4c407c1e, 0x4c007c1e, 0x4d40cc1e]),  // 1 x .2d
    (2, 2, 8, [0x4c408c1e, 0x4c008c1e, 0x4d60cc1e]),  // 2 x .2d
    (3, 2, 8, [0x4c404c1e, 0x4c004c1e, 0x4d40ec1e]),  // 3 x .2d
    (4, 2, 8, [0x4c400c1e, 0x4c000c1e, 0x4d60ec1e]),  // 4 x .2d
    (1, 8, 1, [0x0c40701e, 0x0c00701e, 0x0d40c01e]),  // 1 x .8b
    (2, 8, 1, [0x0c40801e, 0x0c00801e, 0x0d60c01e]),  // 2 x .8b
    (3, 8, 1, [0x0c40401e, 0x0c00401e, 0x0d40e01e]),  // 3 x .8b
    (4, 8, 1, [0x0c40001e, 0x0c00001e, 0x0d60e01e]),  // 4 x .8b
    (1, 4, 2, [0x0c40741e, 0x0c00741e, 0x0d40c41e]),  // 1 x .4h
    (2, 4, 2, [0x0c40841e, 0x0c00841e, 0x0d60c41e]),  // 2 x .4h
    (3, 4, 2, [0x0c40441e, 0x0c00441e, 0x0d40e41e]),  // 3 x .4h
    (4, 4, 2, [0x0c40041e, 0x0c00041e, 0x0d60e41e]),  // 4 x .4h
    (1, 2, 4, [0x0c40781e, 0x0c00781e, 0x0d40c81e]),  // 1 x .2s
    (2, 2, 4, [0x0c40881e, 0x0c00881e, 0x0d60c81e]),  // 2 x .2s
    (3, 2, 4, [0x0c40481e, 0x0c00481e, 0x0d40e81e]),  // 3 x .2s
    (4, 2, 4, [0x0c40081e, 0x0c00081e, 0x0d60e81e]),  // 4 x .2s
];
