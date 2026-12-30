//! Integer sequences the A64 frontend lifts as one operation, or in the shape a host's own
//! instruction is matched from, against flags read through a block boundary and simple models.

use microlift::arch::aarch64::{Aarch64, context::Aarch64RegisterContext as Context};
use microlift::backend::CraneliftBackend;
use microlift::core::fpenv::FpEnvironment;
use microlift::core::{LifterConfig, lift_to_code, specialize::Specialization};
use microlift::cranelift_codegen::settings;
use microlift::runtime::{Translation, enter};
use microlift::testkit::EXIT_TRAMPOLINE;

const BASE: u64 = 0x1000;
const RET: u32 = 0xd65f_03c0;
/// `b .+4`, which starts a block that knows nothing about where the flags came from.
const NEXT_BLOCK: u32 = 0x1400_0001;

const EMULATED: FpEnvironment = FpEnvironment::Emulated;

struct Program(Translation);

impl Program {
    fn new(words: &[u32], generic: bool, fp_environment: FpEnvironment) -> Self {
        let mut flags = settings::builder();
        fp_environment.configure(&mut flags);
        let flags = settings::Flags::new(flags);
        let isa = CraneliftBackend::native_isa(flags.clone(), &[]).unwrap();
        let config = LifterConfig {
            fp_environment,
            use_vector_xmm: !generic,
            eliminate_dead_flags: true,
            specialization: if generic {
                Specialization::generic()
            } else {
                Specialization::for_isa(&*isa)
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
        Self(Translation::compile_with(code, BASE, backend).unwrap())
    }

    fn run(&self, mut ctx: Context) -> Context {
        ctx.pc = BASE;
        ctx.x[30] = EXIT_TRAMPOLINE;
        unsafe { enter(&self.0, &mut ctx) };
        assert_eq!(ctx.pc, EXIT_TRAMPOLINE);
        ctx
    }
}

fn state(ctx: &Context) -> ([u64; 31], [u8; 4]) {
    (ctx.x, [ctx.n, ctx.z, ctx.c, ctx.vf])
}

#[cfg(feature = "unicorn-oracle")]
fn check_oracle(words: &[u32], input: &Context, out: &Context) {
    use unicorn_engine::{Arch, Mode, Prot, RegisterARM64 as Reg, Unicorn};
    const GPRS: [Reg; 17] = [
        Reg::X0,
        Reg::X1,
        Reg::X2,
        Reg::X3,
        Reg::X4,
        Reg::X5,
        Reg::X6,
        Reg::X7,
        Reg::X8,
        Reg::X9,
        Reg::X10,
        Reg::X11,
        Reg::X12,
        Reg::X13,
        Reg::X14,
        Reg::X15,
        Reg::X16,
    ];
    let mut uc = Unicorn::new(Arch::ARM64, Mode::ARM).unwrap();
    uc.ctl_set_cpu_model(unicorn_engine::Arm64CpuModel::MAX as i32)
        .unwrap();
    uc.mem_map(BASE, 4096, Prot::ALL).unwrap();
    let bytes: Vec<_> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
    uc.mem_write(BASE, &bytes).unwrap();
    for (reg, x) in GPRS.into_iter().zip(input.x) {
        uc.reg_write(reg, x).unwrap();
    }
    for (reg, v) in [Reg::D0, Reg::D1].into_iter().zip(input.v) {
        uc.reg_write(reg, v[0]).unwrap();
    }
    uc.reg_write(Reg::NZCV, 0).unwrap();
    uc.emu_start(BASE, BASE + bytes.len() as u64, 0, words.len())
        .unwrap();
    for (i, reg) in GPRS.into_iter().enumerate() {
        let want = uc.reg_read(reg).unwrap();
        assert_eq!(out.x[i], want, "{words:08x?} {:x?} x{i}", &input.x[..2]);
    }
    let nzcv = uc.reg_read(Reg::NZCV).unwrap() >> 28;
    let want = [3, 2, 1, 0].map(|bit| (nzcv >> bit & 1) as u8);
    assert_eq!(state(out).1, want, "{words:08x?} {:x?}", &input.x[..2]);
}

const INTEGERS: [u64; 14] = [
    0,
    1,
    2,
    5,
    0x7f,
    0x80,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0x1_0000_0000,
    i64::MAX as u64,
    i64::MIN as u64,
    -5i64 as u64,
    u64::MAX,
];

fn integer_pairs() -> Vec<Context> {
    let mut inputs = Vec::new();
    for a in INTEGERS {
        for b in INTEGERS {
            let mut ctx = Context::new();
            ctx.x = std::array::from_fn(|i| 0x1111_1111_1111_1111 * (i as u64 % 16));
            (ctx.x[0], ctx.x[1]) = (a, b);
            inputs.push(ctx);
        }
    }
    inputs
}

/// Every condition after `setter`, fused with it and in a block of its own.
fn check_conditions(setter: &[u32], inputs: &[Context], fp_environment: FpEnvironment) {
    let fused_words = [setter, &CSETS].concat();
    let fused = [true, false].map(|generic| Program::new(&fused_words, generic, fp_environment));
    let apart = [setter, &[NEXT_BLOCK], &CSETS].concat();
    let apart = Program::new(&apart, true, fp_environment);
    for input in inputs {
        let want = apart.run(*input);
        #[cfg(feature = "unicorn-oracle")]
        check_oracle(&fused_words, input, &want);
        for program in &fused {
            let got = program.run(*input);
            assert_eq!(
                state(&want),
                state(&got),
                "{setter:08x?} {:x?}",
                &input.x[..2]
            );
            assert_eq!(want.fpsr, got.fpsr, "{setter:08x?} {:x?}", &input.v[..2]);
        }
    }
}

#[test]
fn every_condition_after_an_integer_flag_writer_agrees_with_its_flags() {
    std::thread::scope(|scope| {
        for setters in INTEGER_FLAGS.chunks(INTEGER_FLAGS.len().div_ceil(4)) {
            scope.spawn(move || {
                let inputs = integer_pairs();
                for setter in setters {
                    check_conditions(setter, &inputs, EMULATED);
                }
            });
        }
    });
}

#[test]
fn every_condition_after_a_float_comparison_agrees_with_its_flags() {
    let floats = [0.0, -0.0, 1.0, -2.5, f64::INFINITY, f64::NAN];
    let mut inputs = Vec::new();
    for a in floats {
        for b in floats {
            for (x0, x1) in [(0, 1), (7, 7)] {
                let mut ctx = Context::new();
                ctx.v[0][0] = a.to_bits();
                ctx.v[1][0] = b.to_bits();
                (ctx.x[0], ctx.x[1]) = (x0, x1);
                inputs.push(ctx);
                // The same values where the low halves are read as singles.
                ctx.v[0][0] = u64::from((a as f32).to_bits());
                ctx.v[1][0] = u64::from((b as f32).to_bits());
                inputs.push(ctx);
            }
        }
    }
    for setter in FLOAT_FLAGS {
        check_conditions(setter, &inputs, EMULATED);
        if cfg!(target_arch = "aarch64") {
            check_conditions(setter, &inputs, FpEnvironment::Native { afp: false });
        }
    }
}

#[test]
fn a_carry_reaches_the_next_limb_from_the_operation_that_set_it() {
    for words in CARRIES {
        let fused = [true, false].map(|generic| Program::new(words, generic, EMULATED));
        let (last, first) = words.split_last().unwrap();
        let apart = [first, &[NEXT_BLOCK, *last]].concat();
        let apart = Program::new(&apart, true, EMULATED);
        for input in integer_pairs() {
            let want = apart.run(input);
            #[cfg(feature = "unicorn-oracle")]
            check_oracle(words, &input, &want);
            for program in &fused {
                let got = program.run(input);
                assert_eq!(
                    state(&want),
                    state(&got),
                    "{words:08x?} {:x?}",
                    &input.x[..2]
                );
            }
        }
    }
}

/// What a bitfield move of `bits`-wide registers leaves in one that held `old`.
fn bitfield(opcode: u32, bits: u32, r: u32, s: u32, src: u64, old: u64) -> u64 {
    let ones = |n: u32| u64::MAX.checked_shr(64 - n).unwrap_or(0);
    let (from, to, count) = if s >= r {
        (r, 0, s - r + 1)
    } else {
        (0, bits - r, s + 1)
    };
    let field = (src >> from & ones(count)) << to;
    let result = match opcode {
        SBFM if src >> s & 1 != 0 => field | !ones(to + count),
        BFM => old & !(ones(count) << to) | field,
        _ => field,
    };
    result & ones(bits)
}

const SBFM: u32 = 0;
const BFM: u32 = 1;
const UBFM: u32 = 2;

#[test]
fn bitfield_moves_place_every_field_at_every_position() {
    let sources = [0x8421_0fed_cba9_8765, 0x7bde_f012_3456_789a];
    const OLD: u64 = 0x5a5a_a5a5_c3c3_3c3c;
    std::thread::scope(|scope| {
        for opcode in [SBFM, BFM, UBFM] {
            for bits in [32, 64] {
                scope.spawn(move || {
                    // Every field of W registers; of X registers, those at or next to an edge.
                    let kept =
                        |i: &u32| bits == 32 || matches!(i, 0 | 1 | 7 | 31 | 32 | 33 | 62 | 63);
                    for r in (0..bits).filter(kept) {
                        let fields = (0..bits).filter(kept);
                        let words: Vec<_> =
                            fields.clone().map(|s| encode(opcode, bits, r, s)).collect();
                        // X2 on, a register per field, as many at a time as there are.
                        for (words, first) in
                            words.chunks(DESTINATIONS).zip((0..).step_by(DESTINATIONS))
                        {
                            let words: Vec<_> =
                                (2..).zip(words).map(|(rd, word)| word | rd).collect();
                            let program = Program::new(&words, false, EMULATED);
                            for src in sources {
                                let mut ctx = Context::new();
                                ctx.x = [OLD; 31];
                                ctx.x[1] = src;
                                let out = program.run(ctx);
                                for (i, s) in
                                    fields.clone().skip(first).take(words.len()).enumerate()
                                {
                                    let src = if bits == 32 { src & 0xffff_ffff } else { src };
                                    let want = bitfield(opcode, bits, r, s, src, OLD);
                                    assert_eq!(
                                        out.x[2 + i],
                                        want,
                                        "opcode {opcode} bits {bits} immr {r} imms {s}"
                                    );
                                }
                            }
                        }
                    }
                });
            }
        }
    });
}

const DESTINATIONS: usize = 24;

/// `SBFM`, `BFM` or `UBFM` from X1 or W1, without a destination.
fn encode(opcode: u32, bits: u32, r: u32, s: u32) -> u32 {
    let wide = u32::from(bits == 64);
    0x1300_0000 | wide << 31 | opcode << 29 | wide << 22 | r << 16 | s << 10 | 1 << 5
}

#[test]
fn division_by_zero_and_its_overflow_give_the_architectural_quotients() {
    // sdiv x3,x0,x1; sdiv w4,w0,w1; udiv x5,x0,x1; udiv w6,w0,w1
    let words = [0x9ac1_0c03, 0x1ac1_0c04, 0x9ac1_0805, 0x1ac1_0806];
    for generic in [true, false] {
        let program = Program::new(&words, generic, EMULATED);
        for input in integer_pairs() {
            let (n, m) = (input.x[0], input.x[1]);
            let signed = (n as i64).checked_div(m as i64);
            let signed_word = (n as i32).checked_div(m as i32);
            let want = [
                signed.unwrap_or(if m == 0 { 0 } else { i64::MIN }) as u64,
                u64::from(signed_word.unwrap_or(if m as u32 == 0 { 0 } else { i32::MIN }) as u32),
                n.checked_div(m).unwrap_or(0),
                u64::from((n as u32).checked_div(m as u32).unwrap_or(0)),
            ];
            assert_eq!(program.run(input).x[3..7], want, "{n:x} / {m:x}");
        }
    }
}

#[test]
fn pair_transfers_move_both_registers_and_write_the_base_back() {
    for generic in [true, false] {
        let mut memory = [1u64, 0x8000_0002_ffff_fffe, 3, 4, 5, 6];
        let base = memory.as_mut_ptr() as u64;
        let mut ctx = Context::new();
        ctx.x[..3].copy_from_slice(&[base, 0xaaaa, 0xbbbb]);
        let run = |word: u32, ctx: Context| Program::new(&[word], generic, EMULATED).run(ctx);

        // stp x1,xzr,[x0,#16]!; stp x1,x2,[x0],#-16
        assert_eq!(run(0xa981_7c01, ctx).x[0], base + 16);
        assert_eq!(memory[2..4], [0xaaaa, 0]);
        ctx.x[0] = base + 32;
        assert_eq!(run(0xa8bf_0801, ctx).x[0], base + 16);
        assert_eq!(memory[4..], [0xaaaa, 0xbbbb]);

        // ldp x3,x4,[x0,#-8]
        ctx.x[0] = base + 8;
        assert_eq!(run(0xa97f_9003, ctx).x[3..5], [1, 0x8000_0002_ffff_fffe]);
        // ldp x3,x0,[x0], whose second destination is its base
        ctx.x[0] = base;
        let out = run(0xa940_0003, ctx);
        assert_eq!((out.x[3], out.x[0]), (1, 0x8000_0002_ffff_fffe));
        // ldp x4,xzr,[x0],#8
        let out = run(0xa8c0_fc04, ctx);
        assert_eq!((out.x[4], out.x[0]), (1, base + 8));
        // ldp w3,w4,[x0]; ldpsw x3,x4,[x0]
        ctx.x[0] = base + 8;
        assert_eq!(run(0x2940_1003, ctx).x[3..5], [0xffff_fffe, 0x8000_0002]);
        let signed = [-2i64 as u64, 0xffff_ffff_8000_0002];
        assert_eq!(run(0x6940_1003, ctx).x[3..5], signed);
    }
}

/// Instructions that leave flags computed from X0 and X1.
const INTEGER_FLAGS: &[&[u32]] = &[
    // adds x2,x0,x1
    &[0xab010002],
    // adds w2,w0,w1
    &[0x2b010002],
    // subs x2,x0,x1
    &[0xeb010002],
    // subs w2,w0,w1
    &[0x6b010002],
    // cmp x0,#0
    &[0xf100001f],
    // cmp w0,#5
    &[0x7100141f],
    // cmn x0,#1
    &[0xb100041f],
    // cmn w0,w1,lsl #3
    &[0x2b010c1f],
    // cmp x0,w1,sxtb
    &[0xeb21801f],
    // ands x2,x0,x1
    &[0xea010002],
    // ands w2,w0,w1
    &[0x6a010002],
    // tst x0,#0xff
    &[0xf2401c1f],
    // bics x2,x0,x1
    &[0xea210002],
    // adds x2,x0,x1; adcs x2,x1,x0
    &[0xab010002, 0xba000022],
    // subs x2,x0,x1; sbcs w2,w1,w0
    &[0xeb010002, 0x7a000022],
    // subs x0,x0,x1
    &[0xeb010000],
    // cmp x0,x1; ccmp x1,#0,#0,eq
    &[0xeb01001f, 0xfa400820],
    // tst w0,w1; ccmp x0,x1,#15,eq
    &[0x6a01001f, 0xfa41000f],
    // adds x2,x0,x1; ccmn x0,#1,#0,eq
    &[0xab010002, 0xba410800],
    // cmp x0,x1; ccmp w1,#1,#4,ne
    &[0xeb01001f, 0x7a411824],
    // tst w0,w1; ccmp w0,w1,#11,ne
    &[0x6a01001f, 0x7a41100b],
    // adds x2,x0,x1; ccmn w0,#0,#4,ne
    &[0xab010002, 0x3a401804],
    // cmp x0,x1; ccmp x1,#31,#2,cs
    &[0xeb01001f, 0xfa5f2822],
    // tst w0,w1; ccmp x0,x1,#13,cs
    &[0x6a01001f, 0xfa41200d],
    // adds x2,x0,x1; ccmn x0,#9,#2,cs
    &[0xab010002, 0xba492802],
    // cmp x0,x1; ccmp w1,#7,#15,cc
    &[0xeb01001f, 0x7a47382f],
    // tst w0,w1; ccmp w0,w1,#0,cc
    &[0x6a01001f, 0x7a413000],
    // adds x2,x0,x1; ccmn w0,#1,#15,cc
    &[0xab010002, 0x3a41380f],
    // cmp x0,x1; ccmp x1,#0,#8,mi
    &[0xeb01001f, 0xfa404828],
    // tst w0,w1; ccmp x0,x1,#7,mi
    &[0x6a01001f, 0xfa414007],
    // adds x2,x0,x1; ccmn x0,#0,#8,mi
    &[0xab010002, 0xba404808],
    // cmp x0,x1; ccmp w1,#1,#1,vs
    &[0xeb01001f, 0x7a416821],
    // tst w0,w1; ccmp w0,w1,#14,vs
    &[0x6a01001f, 0x7a41600e],
    // adds x2,x0,x1; ccmn w0,#9,#1,vs
    &[0xab010002, 0x3a496801],
    // cmp x0,x1; ccmp x1,#31,#9,hi
    &[0xeb01001f, 0xfa5f8829],
    // tst w0,w1; ccmp x0,x1,#6,hi
    &[0x6a01001f, 0xfa418006],
    // adds x2,x0,x1; ccmn x0,#1,#9,hi
    &[0xab010002, 0xba418809],
    // cmp x0,x1; ccmp w1,#7,#6,ls
    &[0xeb01001f, 0x7a479826],
    // tst w0,w1; ccmp w0,w1,#9,ls
    &[0x6a01001f, 0x7a419009],
    // adds x2,x0,x1; ccmn w0,#0,#6,ls
    &[0xab010002, 0x3a409806],
    // cmp x0,x1; ccmp x1,#0,#12,ge
    &[0xeb01001f, 0xfa40a82c],
    // tst w0,w1; ccmp x0,x1,#3,ge
    &[0x6a01001f, 0xfa41a003],
    // adds x2,x0,x1; ccmn x0,#9,#12,ge
    &[0xab010002, 0xba49a80c],
    // cmp x0,x1; ccmp w1,#1,#3,lt
    &[0xeb01001f, 0x7a41b823],
    // tst w0,w1; ccmp w0,w1,#12,lt
    &[0x6a01001f, 0x7a41b00c],
    // adds x2,x0,x1; ccmn w0,#1,#3,lt
    &[0xab010002, 0x3a41b803],
    // cmp x0,x1; ccmp x1,#31,#5,gt
    &[0xeb01001f, 0xfa5fc825],
    // tst w0,w1; ccmp x0,x1,#10,gt
    &[0x6a01001f, 0xfa41c00a],
    // adds x2,x0,x1; ccmn x0,#0,#5,gt
    &[0xab010002, 0xba40c805],
    // cmp x0,x1; ccmp w1,#7,#10,le
    &[0xeb01001f, 0x7a47d82a],
    // tst w0,w1; ccmp w0,w1,#5,le
    &[0x6a01001f, 0x7a41d005],
    // adds x2,x0,x1; ccmn w0,#9,#10,le
    &[0xab010002, 0x3a49d80a],
    // cmp x0,x1; ccmp x1,#0,#7,al
    &[0xeb01001f, 0xfa40e827],
    // tst w0,w1; ccmp x0,x1,#8,al
    &[0x6a01001f, 0xfa41e008],
    // adds x2,x0,x1; ccmn x0,#1,#7,al
    &[0xab010002, 0xba41e807],
    // cmp x0,x1; ccmp x0,#3,#0,ne; ccmp w1,#4,#4,hi
    &[0xeb01001f, 0xfa431800, 0x7a448824],
    // ands x2,x0,x1; ccmn w0,w1,#2,pl; ccmp x1,x0,#8,vc
    &[0xea010002, 0x3a415002, 0xfa407028],
];

/// Instructions that leave flags computed from V0, V1, X0 and X1.
const FLOAT_FLAGS: &[&[u32]] = &[
    // fcmp d0,d1
    &[0x1e612000],
    // fcmpe d1,d0
    &[0x1e602030],
    // fcmp d0,#0.0
    &[0x1e602008],
    // fcmp s0,s1
    &[0x1e212000],
    // fcmp d0,d1; fccmp d1,d0,#5,le
    &[0x1e612000, 0x1e60d425],
    // fcmp d0,d1; fccmpe d1,d0,#10,vc
    &[0x1e612000, 0x1e60743a],
    // cmp x0,x1; fccmp s0,s1,#0,ge
    &[0xeb01001f, 0x1e21a400],
    // fcmp d0,d1; ccmp x0,x1,#9,gt
    &[0x1e612000, 0xfa41c009],
];

/// `cset x3,eq` to `cset x16,le`, in the order of the condition codes.
const CSETS: [u32; 14] = [
    0x9a9f17e3, 0x9a9f07e4, 0x9a9f37e5, 0x9a9f27e6, 0x9a9f57e7, 0x9a9f47e8, 0x9a9f77e9, 0x9a9f67ea,
    0x9a9f97eb, 0x9a9f87ec, 0x9a9fb7ed, 0x9a9fa7ee, 0x9a9fd7ef, 0x9a9fc7f0,
];

/// Chains through the carry, into X3 at the end.
const CARRIES: &[&[u32]] = &[
    // adds x2,x0,x1; adc x3,x1,x0
    &[0xab010002, 0x9a000023],
    // subs x2,x0,x1; sbc x3,x1,x0
    &[0xeb010002, 0xda000023],
    // adds w2,w0,w1; adc x3,x1,x0
    &[0x2b010002, 0x9a000023],
    // adds x2,x0,x1; adc w3,w1,w0
    &[0xab010002, 0x1a000023],
    // subs x2,x0,x1; adc x3,x1,x0
    &[0xeb010002, 0x9a000023],
    // adds x2,x0,x1; sbc x3,x1,x0
    &[0xab010002, 0xda000023],
    // adds x0,x0,x1; adcs x1,x1,x0; adc x3,x0,x1
    &[0xab010000, 0xba000021, 0x9a010003],
    // subs x0,x0,x1; sbcs x1,x1,x0; ngc x3,x0
    &[0xeb010000, 0xfa000021, 0xda0003e3],
    // cmp x0,x1; ccmp x0,#0,#2,eq; sbc x3,x1,x0
    &[0xeb01001f, 0xfa400802, 0xda000023],
    // adds x2,x0,#1; adc x3,x1,xzr
    &[0xb1000402, 0x9a1f0023],
    // cmn x0,x1; adcs x3,x1,x0
    &[0xab01001f, 0xba000023],
];
