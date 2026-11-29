//! Hardware SSE arithmetic for an AArch64 host. V0/V1 carry the operands, X0 points to MXCSR.
//! Scalar instructions consume only the low lane. Disassembly comments show the single-precision
//! form; the size bit selects double precision. All scratch registers are AAPCS64 caller-saved.
use super::{Op, Shape};

/// Both TBZ and CBZ encode the short forward displacement in words starting at bit 5.
fn forward(words: &mut [u32], branch: usize) {
    let offset = (words.len() - branch) as u32;
    debug_assert!(offset < 1 << 13);
    words[branch] |= offset << 5;
}

pub(super) fn code(op: Op, shape: Shape, host_nan: bool) -> Vec<u8> {
    let double = matches!(shape, Shape::Sd | Shape::Pd);
    let scalar = matches!(shape, Shape::Ss | Shape::Sd);
    let sqrt = matches!(op, Op::Sqrt);
    let muldiv = matches!(op, Op::Mul | Op::Div);
    let sz = u32::from(double) << 22;
    let lane = |single, wide| if double { wide } else { single };
    let mut words = Vec::new();
    // FPCR's two direction bits are the reverse of MXCSR's. Leave traps, DN, FZ and
    // alternative handling disabled, and start with clean exception flags.
    words.extend([
        0xd503_245f, // bti c (compatible hint on earlier cores)
        0xb940_0001, // ldr w1,[x0]
        0xd53b_4402, // mrs x2,fpcr
        0xd53b_4423, // mrs x3,fpsr
        0x530d_3824, // ubfx w4,w1,#13,#2
        0x5ac0_0084, // rbit w4,w4
        0x5308_7c84, // lsr w4,w4,#8
        0xd51b_4404, // msr fpcr,x4
        0xd51b_443f, // msr fpsr,xzr
    ]);
    if scalar {
        words.extend([
            0x1e20_4000 | sz, // fmov s0,s0
            0x1e20_4021 | sz, // fmov s1,s1
        ]);
    }
    if sqrt {
        words.push(0x4ea1_1c20); // mov v0.16b,v1.16b
    }
    // Test all active exponents together. Shifting off the sign and adding 0xa000...
    // maps biased exponents 96..159 (single) or 768..1279 (double) to a lane with
    // both top bits clear. At these magnitudes every nonzero sum, difference, product
    // or quotient is normal, including the difference of adjacent operands.
    // Negative square roots take the general path. Only precision can accrue here.
    words.push(lane(0x4f21_5402, 0x4f41_5402)); // shl v2.4s,v0.4s,#1 / shl v2.2d,v0.2d,#1
    if !sqrt {
        words.push(lane(0x4f21_5423, 0x4f41_5423)); // shl v3.4s,v1.4s,#1 / shl v3.2d,v1.2d,#1
    }
    if double {
        words.extend([
            0xd2f4_0006, // mov x6,#0xa000000000000000
            0x4e08_0cc4, // dup v4.2d,x6
        ]);
    } else {
        words.push(0x4f05_6404); // movi v4.4s,#0xa0,lsl #24
    }
    words.push(0x4ea4_8442 | sz); // add v2.4s,v2.4s,v4.4s
    if sqrt {
        words.push(0x4ea0_a823 | sz); // cmlt v3.4s,v1.4s,#0
    } else {
        words.push(0x4ea4_8463 | sz); // add v3.4s,v3.4s,v4.4s
    }
    words.extend([
        0x4ea3_1c42,                    // orr v2.16b,v2.16b,v3.16b
        lane(0x6f22_0442, 0x6f42_0442), // ushr v2.4s,v2.4s,#30 / ushr v2.2d,v2.2d,#62
    ]);
    if scalar {
        words.push(lane(0x1e26_0046, 0x9e66_0046)); // fmov w6,s2 / fmov x6,d2
    } else {
        words.extend([
            0x6e30_a842, // umaxv b2,v2.16b
            0x0e01_3c46, // umov w6,v2.b[0]
        ]);
    }
    let ordinary = words.len();
    words.push(0x3400_0006); // cbz w6, forward
    // V4 = infinity, V6 = minimum normal, V7 = the quiet-NaN bit. Find the nonzero
    // subnormal lanes before changing any operands.
    words.extend([
        0x4ea0_f802 | sz,               // fabs v2.4s,v0.4s
        0x4ea0_f823 | sz,               // fabs v3.4s,v1.4s
        lane(0x52af_f006, 0xd2ef_fe06), // mov w6,#0x7f800000 / mov x6,#0x7ff0000000000000
        lane(0x4e04_0cc4, 0x4e08_0cc4), // dup v4.4s,w6 / dup v4.2d,x6
        0x6ea0_b886 | sz,               // neg v6.4s,v4.4s
        0x4e24_1cc6,                    // and v6.16b,v6.16b,v4.16b
        0x6f3f_04c7 | sz,               // ushr v7.4s,v6.4s,#1
        0x6ea2_34d0 | sz,               // cmhi v16.4s,v6.4s,v2.4s
        0x4ea2_8c54 | sz,               // cmtst v20.4s,v2.4s,v2.4s
        0x4e34_1e10,                    // and v16.16b,v16.16b,v20.16b
        0x6ea3_34d1 | sz,               // cmhi v17.4s,v6.4s,v3.4s
        0x4ea3_8c74 | sz,               // cmtst v20.4s,v3.4s,v3.4s
        0x4e34_1e31,                    // and v17.16b,v17.16b,v20.16b
    ]);
    // DAZ is independent of output flushing. Remove only the magnitude bits, retaining -0.
    let skip_daz = words.len();
    words.push(0x3630_0001); // tbz w1,#6, forward
    words.extend([
        0x4e30_1c54, // and v20.16b,v2.16b,v16.16b
        0x6e34_1c00, // eor v0.16b,v0.16b,v20.16b
        0x4e31_1c74, // and v20.16b,v3.16b,v17.16b
        0x6e34_1c21, // eor v1.16b,v1.16b,v20.16b
        0x4f00_e410, // movi v16.16b,#0
        0x4f00_e411, // movi v17.16b,#0
    ]);
    forward(&mut words, skip_daz);
    let arithmetic = match op {
        Op::Add => (0x1e21_2815, 0x4e21_d415), // fadd s21,s0,s1 / fadd v21.4s,v0.4s,v1.4s
        Op::Sub => (0x1e21_3815, 0x4ea1_d415), // fsub s21,s0,s1 / fsub v21.4s,v0.4s,v1.4s
        Op::Mul => (0x1e21_0815, 0x6e21_dc15), // fmul s21,s0,s1 / fmul v21.4s,v0.4s,v1.4s
        Op::Div => (0x1e21_1815, 0x6e21_fc15), // fdiv s21,s0,s1 / fdiv v21.4s,v0.4s,v1.4s
        Op::Sqrt => (0x1e21_c035, 0x6ea1_f835), // fsqrt s21,s1 / fsqrt v21.4s,v1.4s
    };
    let arithmetic = if scalar { arithmetic.0 } else { arithmetic.1 } | sz;
    words.push(arithmetic);
    words.push(0xd53b_4425); // mrs x5,fpsr
    if muldiv {
        // ARM tests tininess before rounding. SSE tests after rounding with an unrestricted
        // exponent. Only a result at the minimum normal can disagree. In that rare case,
        // double the numerator and use the same hardware operation and rounding direction.
        // V25 marks the boundary lanes which also need flushing under FTZ.
        words.push(0x4f00_e419); // movi v25.16b,#0
        let no_underflow = words.len();
        words.push(0x3618_0005); // tbz w5,#3, forward
        words.extend([
            0x4ea0_fab6 | sz, // fabs v22.4s,v21.4s
            0x6ea6_8ed7 | sz, // cmeq v23.4s,v22.4s,v6.4s
            0x6e30_aaf8,      // umaxv b24,v23.16b
            0x0e01_3f06,      // umov w6,v24.b[0]
        ]);
        let no_boundary = words.len();
        words.push(0x3400_0006); // cbz w6, forward
        words.push(0x4e20_d418 | sz); // fadd v24.4s,v0.4s,v0.4s
        let scaled = if matches!(op, Op::Mul) {
            0x6e21_df18
        } else {
            0x6e21_ff18
        } | sz;
        words.push(scaled); // fmul/fdiv v24.4s,v24.4s,v1.4s
        words.extend([
            0x4ea0_fb18 | sz,               // fabs v24.4s,v24.4s
            lane(0x4f21_54da, 0x4f41_54da), // shl v26.4s,v6.4s,#1 / shl v26.2d,v6.2d,#1
            0x6eb8_3759 | sz,               // cmhi v25.4s,v26.4s,v24.4s
            0x4e37_1f39,                    // and v25.16b,v25.16b,v23.16b
            0x4e77_1c18,                    // bic v24.16b,v0.16b,v23.16b
            0xd51b_443f,                    // msr fpsr,xzr
        ]);
        // Recheck the other lanes with boundary numerators zeroed, retaining their underflow bit.
        words.push(scaled);
        words.extend([
            0xd53b_4426, // mrs x6,fpsr
            0x121c_78a5, // bic w5,w5,#8
            0x121d_00c6, // and w6,w6,#8
            0x2a06_00a5, // orr w5,w5,w6
            0x6e30_ab38, // umaxv b24,v25.16b
            0x0e01_3f06, // umov w6,v24.b[0]
            0x121d_00c6, // and w6,w6,#8
            0x2a06_00a5, // orr w5,w5,w6
        ]);
        forward(&mut words, no_underflow);
        forward(&mut words, no_boundary);
    }
    // Translate FPSR bits 0 through 4 to MXCSR bits 0, 2, 3, 4 and 5.
    words.extend([
        0x1200_00a6,      // and w6,w5,#1
        0x5301_10a5,      // ubfx w5,w5,#1,#4
        0x2a05_08c6,      // orr w6,w6,w5,lsl #2
        0x2a06_0021,      // orr w1,w1,w6
        0x6ea4_3452 | sz, // cmhi v18.4s,v2.4s,v4.4s
        0x6ea4_3473 | sz, // cmhi v19.4s,v3.4s,v4.4s
    ]);
    // The SSE input-denormal exception excludes unordered lanes, division by zero, and
    // negative square-root arguments. ARM IDC cannot supply this with flush-to-zero disabled.
    if sqrt {
        words.extend([
            0x6ea0_8834 | sz, // cmge v20.4s,v1.4s,#0
            0x4e34_1e34,      // and v20.16b,v17.16b,v20.16b
        ]);
    } else {
        if matches!(op, Op::Div) {
            words.extend([
                0x4ea0_9874 | sz, // cmeq v20.4s,v3.4s,#0
                0x4e74_1e10,      // bic v16.16b,v16.16b,v20.16b
            ]);
        }
        words.extend([
            0x4eb1_1e14, // orr v20.16b,v16.16b,v17.16b
            0x4e72_1e94, // bic v20.16b,v20.16b,v18.16b
            0x4e73_1e94, // bic v20.16b,v20.16b,v19.16b
        ]);
    }
    words.extend([
        0x6e30_aa94,      // umaxv b20,v20.16b
        0x0e01_3e86,      // umov w6,v20.b[0]
        0x121f_00c6,      // and w6,w6,#2
        0x2a06_0021,      // orr w1,w1,w6
        0x4ea0_fab6 | sz, // fabs v22.4s,v21.4s
    ]);
    // Under x86-exact policy a generated NaN is indefinite. In either policy, propagated
    // NaNs preserve the first NaN operand and its payload, with its quiet bit set.
    if !host_nan {
        words.extend([
            0x6ea4_36d7 | sz, // cmhi v23.4s,v22.4s,v4.4s
            0x4f3f_56f7 | sz, // shl v23.4s,v23.4s,#31
            0x4eb7_1eb5,      // orr v21.16b,v21.16b,v23.16b
        ]);
    }
    words.extend([
        0x4ea7_1c37, // orr v23.16b,v1.16b,v7.16b
        0x6e75_1ef3, // bsl v19.16b,v23.16b,v21.16b
    ]);
    if sqrt {
        words.push(0x4eb3_1e60); // mov v0.16b,v19.16b
    } else {
        words.extend([
            0x4ea7_1c17, // orr v23.16b,v0.16b,v7.16b
            0x6e73_1ef2, // bsl v18.16b,v23.16b,v19.16b
            0x4eb2_1e40, // mov v0.16b,v18.16b
        ]);
    }
    // FTZ with masked underflow flushes even an exact subnormal and accrues UE and PE.
    let no_ftz = words.len();
    words.push(0x3678_0001); // tbz w1,#15, forward
    let unmasked = words.len();
    words.push(0x3658_0001); // tbz w1,#11, forward
    words.extend([
        0x6eb6_34d7 | sz, // cmhi v23.4s,v6.4s,v22.4s
        0x4eb6_8ed8 | sz, // cmtst v24.4s,v22.4s,v22.4s
        0x4e38_1ef7,      // and v23.16b,v23.16b,v24.16b
    ]);
    if muldiv {
        words.push(0x4eb9_1ef7); // orr v23.16b,v23.16b,v25.16b
    }
    words.extend([
        0x4e37_1ed8, // and v24.16b,v22.16b,v23.16b
        0x6e38_1c00, // eor v0.16b,v0.16b,v24.16b
        0x6e30_aaf7, // umaxv b23,v23.16b
        0x0e01_3ee6, // umov w6,v23.b[0]
        0x121c_04c6, // and w6,w6,#0x30
        0x2a06_0021, // orr w1,w1,w6
    ]);
    forward(&mut words, no_ftz);
    forward(&mut words, unmasked);
    let save = words.len();
    words.push(0x1400_0000); // b save
    forward(&mut words, ordinary);
    words.push(arithmetic & !31); // Same hardware instruction, destination V0.
    words.extend([
        0xd53b_4425, // mrs x5,fpsr
        0x5304_10a5, // ubfx w5,w5,#4,#1
        0x2a05_1421, // orr w1,w1,w5,lsl #5
    ]);
    words[save] |= (words.len() - save) as u32;
    words.extend([
        0xb900_0001, // str w1,[x0]
        0xd51b_4423, // msr fpsr,x3
        0xd51b_4402, // msr fpcr,x2
        0xd65f_03c0, // ret
    ]);
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}
