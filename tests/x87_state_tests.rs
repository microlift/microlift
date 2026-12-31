//! Instructions that move or discard x87 register state without computing.

use microlift::context::{MXCSR_RESET, X87_CW_RESET};
use microlift::testkit::prelude::*;

const INT: u64 = 1 << 63;
const TOP: u16 = 5;
const EMPTY: [u64; 2] = [0x0123_4567_89ab_cdef, 0x1234];

fn run(bytes: &[u8], ctx: RegisterContext) -> RegisterContext {
    LiftTest::new(bytes).ctx(ctx).no_unicorn().run().ctx
}

/// A distinct value in every physical register, with `ST(2)` empty.
fn populated() -> RegisterContext {
    let mut ctx = RegisterContext::default();
    ctx.fpu_cw = 0x0a72;
    ctx.fpu_sw = 0x4521;
    ctx.fpu_top = TOP;
    ctx.fpu_tag = 0xff & !(1 << ((TOP + 2) & 7));
    for i in 0..8 {
        ctx.fpr[i] = [INT | i as u64, 0x3fff + i as u64];
    }
    ctx
}

fn word(image: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(image[offset..offset + 2].try_into().unwrap())
}

fn register(image: &[u8], offset: usize) -> [u64; 2] {
    let m = u64::from_le_bytes(image[offset..offset + 8].try_into().unwrap());
    [m, u64::from(word(image, offset + 8))]
}

/// `(operand size prefix, environment bytes, stride of its fields)`.
const LAYOUTS: [(&[u8], usize, usize); 2] = [(&[], 28, 4), (&[0x66], 14, 2)];

#[test]
fn saving_stores_registers_in_stack_order_and_resets_the_fpu() {
    for (prefix, env, stride) in LAYOUTS {
        let mut image = [0xaa_u8; 112];
        let mut ctx = populated();
        ctx.rsi = image.as_mut_ptr() as u64;
        let bytes = [prefix, &[0xdd, 0x36, 0xc3]].concat(); // fnsave [rsi]
        let out = run(&bytes, ctx);

        assert_eq!(word(&image, 0), ctx.fpu_cw, "saved before the reset");
        assert_eq!(word(&image, stride), ctx.fpu_sw | TOP << 11);
        assert_eq!(word(&image, 2 * stride), 0b11 << 14, "only R7 is empty");
        for i in 0..8 {
            let physical = (usize::from(TOP) + i) & 7;
            assert_eq!(register(&image, env + 10 * i), ctx.fpr[physical]);
        }
        let end = env + 80;
        assert!(image[end..].iter().all(|&b| b == 0xaa));
        assert_eq!(
            (out.fpu_cw, out.fpu_sw, out.fpu_top, out.fpu_tag),
            (X87_CW_RESET, 0, 0, 0)
        );
    }
}

#[test]
fn restoring_undoes_a_save_whatever_happened_in_between() {
    for (prefix, _, _) in LAYOUTS {
        let mut image = [0_u8; 112];
        let mut ctx = populated();
        ctx.rsi = image.as_mut_ptr() as u64;
        let bytes = [
            prefix,
            &[0xdd, 0x36], // fnsave [rsi]
            &[0xd9, 0xe8], // fld1
            &[0xd9, 0xeb], // fldpi
            prefix,
            &[0xdd, 0x26], // frstor [rsi]
            &[0xc3],
        ]
        .concat();
        let out = run(&bytes, ctx);
        assert_eq!(out.fpr, ctx.fpr);
        assert_eq!((out.fpu_cw, out.fpu_top), (ctx.fpu_cw, ctx.fpu_top));
        assert_eq!(out.fpu_tag, ctx.fpu_tag);
        assert_eq!(out.fpu_sw & !(7 << 11), ctx.fpu_sw);
    }
}

#[test]
fn restored_registers_replace_forwarded_stack_values() {
    let mut image = [0_u8; 112];
    let mut ctx = populated();
    ctx.fpu_tag = 1 << TOP;
    ctx.rsi = image.as_mut_ptr() as u64;
    // fnsave [rsi]; fld1; frstor [rsi]; fld st(0)
    let out = run(&[0xdd, 0x36, 0xd9, 0xe8, 0xdd, 0x26, 0xd9, 0xc0, 0xc3], ctx);
    let top = usize::from(TOP);
    assert_eq!(out.fpr[top - 1], ctx.fpr[top]);
}

/// Bits 16 to 23 of the `MXCSR` field in an FXSAVE image.
const MXCSR_RESERVED_BYTE: usize = 24 + 2;

#[repr(align(16))]
struct Image([u8; 512]);

#[test]
fn fxrstor_reloads_everything_fxsave_stored() {
    for rex in [&[][..], &[0x48]] {
        for vectors in [false, true] {
            let mut image = Image([0; 512]);
            let mut saved = populated();
            saved.rsi = image.0.as_mut_ptr() as u64;
            saved.mxcsr = 0x7fa1;
            for i in 0..16 {
                saved.xmm.0[i] = [0x1111 * i as u64, !(i as u64)];
            }
            let run = |bytes: &[u8], ctx| {
                LiftTest::new(bytes)
                    .ctx(ctx)
                    .with_config(|c| c.use_vector_xmm = vectors)
                    .no_unicorn()
                    .run()
                    .ctx
            };
            run(&[rex, &[0x0f, 0xae, 0x06, 0xc3]].concat(), saved);
            // Reserved bits are not loadable.
            unsafe { (saved.rsi as *mut u8).add(MXCSR_RESERVED_BYTE).write(0xff) };

            let mut other = RegisterContext::default();
            other.rsi = saved.rsi;
            assert_eq!(other.mxcsr, MXCSR_RESET);
            // pxor xmm3, xmm3; fld1; fxrstor [rsi]
            let restore = [
                &[0x66, 0x0f, 0xef, 0xdb, 0xd9, 0xe8],
                rex,
                &[0x0f, 0xae, 0x0e, 0xc3],
            ]
            .concat();
            let out = run(&restore, other);
            assert_eq!(out.fpr, saved.fpr);
            assert_eq!(out.xmm.0[..16], saved.xmm.0[..16]);
            assert_eq!(out.mxcsr, saved.mxcsr);
            assert_eq!((out.fpu_cw, out.fpu_tag), (saved.fpu_cw, saved.fpu_tag));
            assert_eq!(out.fpu_top, saved.fpu_top);
            assert_eq!(out.fpu_sw & !(7 << 11), saved.fpu_sw);
        }
    }
}

#[test]
fn free_and_pop_empties_both_registers() {
    let mut ctx = populated();
    ctx.fpu_tag = 0xff;
    let out = run(&[0xdf, 0xc1, 0xc3], ctx); // ffreep st(1)
    assert_eq!(out.fpu_top, TOP + 1);
    assert_eq!(out.fpu_tag, 0xff & !(0b11 << TOP));
    assert_eq!((out.fpr, out.fpu_sw), (ctx.fpr, ctx.fpu_sw));
}

#[test]
fn unchecked_store_copies_a_value_but_only_pops_an_empty_register() {
    let top = usize::from(TOP);
    let c1 = 1 << 9;
    let mut ctx = populated();
    ctx.fpu_sw = c1;
    // fstpnce st(2), into an empty register
    let out = run(&[0xd9, 0xda, 0xc3], ctx);
    assert_eq!(out.fpr[top + 2], ctx.fpr[top]);
    assert_eq!((out.fpu_top, out.fpu_sw), (TOP + 1, 0));
    assert_eq!(out.fpu_tag, 0xff & !(1 << TOP));

    ctx.fpr[top] = EMPTY;
    ctx.fpu_tag &= !(1 << TOP);
    let out = run(&[0xd9, 0xd9, 0xc3], ctx); // fstpnce st(1)
    assert_eq!(out.fpr, ctx.fpr);
    assert_eq!((out.fpu_top, out.fpu_sw), (TOP + 1, 0), "no stack fault");
    assert_eq!(out.fpu_tag, ctx.fpu_tag);
}

#[test]
fn coprocessor_control_from_the_80287_does_nothing() {
    let ctx = populated();
    // fneni; fndisi; fnsetpm
    let out = run(&[0xdb, 0xe0, 0xdb, 0xe1, 0xdb, 0xe4, 0xc3], ctx);
    assert_eq!(out.fpr, ctx.fpr);
    assert_eq!(
        (out.fpu_cw, out.fpu_sw, out.fpu_top, out.fpu_tag),
        (ctx.fpu_cw, ctx.fpu_sw, ctx.fpu_top, ctx.fpu_tag)
    );
}
