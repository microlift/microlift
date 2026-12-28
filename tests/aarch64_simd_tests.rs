//! Compare split and packed register files, with an independent A64 oracle when enabled.
use microlift::arch::aarch64::{Aarch64, context::Aarch64RegisterContext as Context};
use microlift::core::{LifterConfig, lift_to_code, specialize::Specialization};
use microlift::runtime::{Translation, enter};
use microlift::testkit::EXIT_TRAMPOLINE;

const QC: u32 = 1 << 27;
const BASE: u64 = 0x1000;
const RET: u32 = 0xd65f_03c0;

fn run(words: &[u32], mut ctx: Context, packed: bool) -> Context {
    let config = LifterConfig {
        use_vector_xmm: packed,
        eliminate_dead_flags: true,
        specialization: Specialization::host(),
        ..Default::default()
    };
    let bytes: Vec<_> = words
        .iter()
        .copied()
        .chain([RET])
        .flat_map(u32::to_le_bytes)
        .collect();
    let code = lift_to_code::<Aarch64>(&bytes, BASE, config).unwrap();
    let translation = Translation::compile(code, BASE).unwrap();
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
    let split = run(&[word], input, false);
    let packed = run(&[word], input, true);
    assert_eq!(split.v, packed.v);
    assert_eq!(split.fpsr, packed.fpsr);
    assert_eq!(split.v[1..], input.v[1..]);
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
        uc.emu_start(BASE, BASE + 4, 0, 1).unwrap();
        let fpsr = uc.reg_read(Reg::FPSR).unwrap() as u32;
        assert_eq!(split.fpsr & QC, fpsr & QC, "{word:08x} QC");
        let want = uc.reg_read_long(Reg::Q0).unwrap();
        assert_eq!(
            split.v[0].map(u64::to_le_bytes).concat(),
            want.to_vec(),
            "{word:08x}"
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

simd_cases! {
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
            for word in SIMD_WORDS.iter().copied().chain([0x3cc1_0402, 0xfd00_0422]) {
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
    use microlift::backend::CraneliftBackend;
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
