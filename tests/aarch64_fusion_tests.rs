//! Integer instructions the A64 frontend lifts in the shape a host's own instruction is matched
//! from, against simple models.

use microlift::arch::aarch64::{Aarch64, context::Aarch64RegisterContext as Context};
use microlift::backend::CraneliftBackend;
use microlift::core::fpenv::FpEnvironment;
use microlift::core::{LifterConfig, lift_to_code, specialize::Specialization};
use microlift::cranelift_codegen::settings;
use microlift::runtime::{Translation, enter};
use microlift::testkit::EXIT_TRAMPOLINE;

const BASE: u64 = 0x1000;
const RET: u32 = 0xd65f_03c0;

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
