//! Direct calls introduced by native SSE lowering must survive raw code extraction.
#![cfg(feature = "testkit")]

use cranelift_codegen::isa::CallConv;
use microlift::arch::x86_64::X86_64;
use microlift::backend::ArtifactBackend;
use microlift::core::{LifterConfig, lift_to_code};
use object::{Architecture, Object, ObjectSection, ObjectSymbol, RelocationTarget};

#[test]
fn raw_calls_reach_shared_sse_helpers() {
    // Two calls to the same ADDPD helper and one to DIVPD.
    let guest = [
        0x66, 0x0f, 0x58, 0xc1, 0x66, 0x0f, 0x58, 0xc2, 0x66, 0x0f, 0x5e, 0xc1, 0xc3,
    ];
    for triple in [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-apple-darwin",
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
        "aarch64-pc-windows-msvc",
    ] {
        let lift = || {
            let mut code = lift_to_code::<X86_64>(&guest, 0x1000, LifterConfig::default()).unwrap();
            code.func.signature.call_conv = CallConv::SystemV;
            code
        };
        let target = Some(triple);
        let object = ArtifactBackend::compile_lifted_to_object(lift(), target, None, &[]).unwrap();
        let obj = object::File::parse(&*object).unwrap();
        let raw = ArtifactBackend::compile_lifted_to_raw(lift(), target, None).unwrap();
        let section = obj
            .sections()
            .find(|s| s.kind() == object::SectionKind::Text)
            .unwrap();
        let mut targets = Vec::new();
        for (offset, reloc) in section.relocations() {
            let RelocationTarget::Symbol(index) = reloc.target() else {
                continue;
            };
            let sym = obj.symbol_by_index(index).unwrap();
            if !sym.name().unwrap().contains("__microlift_hw_sse_") {
                continue;
            }
            let place = offset as usize;
            let encoded = i32::from_le_bytes(raw[place..place + 4].try_into().unwrap());
            let decoded = match obj.architecture() {
                Architecture::X86_64 => {
                    assert_eq!(raw[place - 1], 0xe8);
                    offset as i64 + 4 + i64::from(encoded)
                }
                Architecture::Aarch64 => {
                    assert_eq!((encoded as u32) >> 26, 0b100101);
                    offset as i64 + i64::from((encoded << 6) >> 4)
                }
                _ => unreachable!(),
            };
            assert_eq!(
                decoded as u64 + section.address(),
                sym.address(),
                "{triple}"
            );
            targets.push(decoded);
        }
        assert_eq!(targets.len(), 3, "{triple}");
        targets.sort_unstable();
        targets.dedup();
        assert_eq!(targets.len(), 2, "{triple}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn jit_divsd_uses_guest_rounding_and_preserves_host_mxcsr() {
    use microlift::testkit::prelude::LiftTest;
    use std::arch::asm;

    for vector in [false, true] {
        let mut run = LiftTest::new(&[0xf2, 0x0f, 0x5e, 0xc1, 0xc3])
            .vector_xmm(vector)
            .compile()
            .unwrap();
        run.ctx.xmm.0[0] = [1.0_f64.to_bits(), 0x4321];
        run.ctx.xmm.0[1] = [3.0_f64.to_bits(), 0];
        run.ctx.mxcsr = 0x5f81; // round up, invalid already sticky
        let host = 0xbfd2_u32; // round down, DAZ, FTZ, denormal and underflow sticky
        let mut saved = 0_u32;
        let mut after = 0_u32;
        // Restore the test thread's control word before performing any assertions.
        unsafe {
            asm!("stmxcsr [{saved}]", "ldmxcsr [{host}]", saved = in(reg) &mut saved,
                 host = in(reg) &host, options(nostack, preserves_flags));
            run.enter();
            asm!("stmxcsr [{after}]", "ldmxcsr [{saved}]", after = in(reg) &mut after,
                 saved = in(reg) &saved, options(nostack, preserves_flags));
        }
        assert_eq!(after, host);
        assert_eq!(run.ctx.xmm.0[0], [0x3fd5_5555_5555_5556, 0x4321]);
        assert_eq!(run.ctx.mxcsr, 0x5fa1); // precision set and input sticky retained
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn shared_helpers_execute_in_raw_and_pic_code() {
    use cranelift_codegen::settings::{self, Configurable};
    use microlift::context::{ExitReason, RegisterContext};
    use microlift::runtime::{arena::CodeArena, jit::JitCompiler};

    // ADDPD, ADDPD, DIVPD. The same ADDPD leaf is called twice.
    let guest = [
        0x66, 0x0f, 0x58, 0xc1, 0x66, 0x0f, 0x58, 0xc1, 0x66, 0x0f, 0x5e, 0xc1, 0xc3,
    ];
    let lift = || {
        let config = LifterConfig {
            exit_trampoline_address: Some(u64::MAX),
            ..Default::default()
        };
        lift_to_code::<X86_64>(&guest, 0x1000, config).unwrap()
    };
    let bytes = ArtifactBackend::compile_lifted_to_raw(lift(), None, None).unwrap();
    let arena = CodeArena::global();
    let raw = arena.code(bytes.len(), 16).unwrap();
    arena.write(raw, |dst| dst.copy_from_slice(&bytes));

    let mut flags = settings::builder();
    flags.set("is_pic", "true").unwrap();
    let isa = ArtifactBackend::get_isa(None, Some(settings::Flags::new(flags)), &[]).unwrap();
    let jit = JitCompiler::new(isa).unwrap();
    let pic = jit.compile(lift()).unwrap();
    for entry in [raw.exec.cast_const(), pic.region.entry] {
        let mut stack = [u64::MAX];
        let mut ctx = RegisterContext::default();
        ctx.rsp = stack.as_mut_ptr() as u64;
        ctx.xmm.0[0] = [6.0_f64.to_bits(), 20.0_f64.to_bits()];
        ctx.xmm.0[1] = [3.0_f64.to_bits(), 4.0_f64.to_bits()];
        let enter: unsafe extern "C" fn(*mut RegisterContext) =
            unsafe { std::mem::transmute(entry) };
        unsafe { enter(&mut ctx) };
        assert_eq!(ctx.exit_reason, ExitReason::Return as u32);
        assert_eq!(ctx.xmm.0[0], [4.0_f64.to_bits(), 7.0_f64.to_bits()]);
    }
}

#[test]
fn all_twenty_arithmetic_forms_emit_the_expected_machine_operation() {
    use iced_x86::{Decoder, DecoderOptions};

    // ARM opcode masks omit register fields; bit 22 below selects double precision.
    let ops = [
        ("add", 0x58, 0x1e20_2800, 0x4e20_d400),
        ("sub", 0x5c, 0x1e20_3800, 0x4ea0_d400),
        ("mul", 0x59, 0x1e20_0800, 0x6e20_dc00),
        ("div", 0x5e, 0x1e20_1800, 0x6e20_fc00),
        ("sqrt", 0x51, 0x1e20_c000, 0x6ea0_f800),
    ];
    let shapes = [
        ("ss", Some(0xf3), false, false),
        ("sd", Some(0xf2), false, true),
        ("ps", None, true, false),
        ("pd", Some(0x66), true, true),
    ];
    let mut program = Vec::new();
    for (_, opc, _, _) in ops {
        for (_, prefix, _, _) in shapes {
            program.extend(prefix);
            program.extend([0x0f, opc, 0xc1]);
        }
    }
    program.push(0xc3);
    for triple in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let mut code = lift_to_code::<X86_64>(&program, 0x1000, LifterConfig::default()).unwrap();
        code.func.signature.call_conv = CallConv::SystemV;
        let object =
            ArtifactBackend::compile_lifted_to_object(code, Some(triple), None, &[]).unwrap();
        let obj = object::File::parse(&*object).unwrap();
        for (op, _, scalar, vector) in ops {
            for (shape, _, packed, double) in shapes {
                let mnemonic = format!("{op}{shape}");
                let name = format!("__microlift_hw_sse_{mnemonic}");
                let sym = obj.symbols().find(|s| s.name() == Ok(&*name)).unwrap();
                let section = obj.section_by_index(sym.section_index().unwrap()).unwrap();
                let bytes = section
                    .data_range(sym.address(), sym.size())
                    .unwrap()
                    .unwrap();
                let found = match obj.architecture() {
                    Architecture::X86_64 => Decoder::new(64, bytes, DecoderOptions::NONE)
                        .into_iter()
                        .any(|insn| {
                            format!("{:?}", insn.mnemonic()).eq_ignore_ascii_case(&mnemonic)
                        }),
                    Architecture::Aarch64 => {
                        let expected: u32 =
                            (if packed { vector } else { scalar }) | (u32::from(double) << 22);
                        bytes.chunks_exact(4).any(|b| {
                            u32::from_le_bytes(b.try_into().unwrap()) & 0xffe0_fc00 == expected
                        })
                    }
                    _ => unreachable!(),
                };
                assert!(found, "{triple}: {mnemonic}");
            }
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn pinned_entry_accounts_for_both_native_helpers() {
    use microlift::arch::x86_64::pin;
    use microlift::core::{link::BlockLinkConfig, pin::PinnedAbi};
    use microlift::testkit::prelude::LiftTest;
    // ADDPD and SQRTPD precede the pinned body in the function namespace.
    let mut run = LiftTest::new(&[0x66, 0x0f, 0x58, 0xc1, 0x66, 0x0f, 0x51, 0xc0, 0xc3])
        .with_config(|config| {
            config.block_link =
                Some(BlockLinkConfig::new(16).pinned(PinnedAbi::new().with(pin::RSP)));
        })
        .compile()
        .unwrap();
    assert_ne!(run.link_target, run.code_ptr);
    run.ctx.xmm.0[0] = [3.0_f64.to_bits(), 5.0_f64.to_bits()];
    run.ctx.xmm.0[1] = [1.0_f64.to_bits(), 4.0_f64.to_bits()];
    run.enter();
    assert_eq!(run.ctx.xmm.0[0], [2.0_f64.to_bits(), 3.0_f64.to_bits()]);
}

#[test]
fn tiny_rounded_results_and_inactive_scalar_lanes_match_x86() {
    use microlift::testkit::prelude::LiftTest;

    let mulss = [0xf3, 0x0f, 0x59, 0xc1, 0xc3];
    let divsd = [0xf2, 0x0f, 0x5e, 0xc1, 0xc3];
    let inactive = [0x7f80_0001_3f80_0000, 0x7ff0_0000_0000_0001];
    // Expected guest results and sticky flags were recorded on x86 hardware.
    let cases = [
        // Maximum subnormal times the next float above one rounds to minimum normal.
        (
            &mulss,
            [0x007f_ffff, 0],
            [0x3f80_0001, 0],
            0x1f80,
            [0x0080_0000, 0],
            0x1fa2,
        ),
        // At the double-precision boundary, round-up plus FTZ raises both UE and PE.
        (
            &divsd,
            [0x0010_0000_0000_0000, 0],
            [0x3ff0_0000_0000_0001, 0],
            0xdf80,
            [0, 0],
            0xdfb0,
        ),
        // Signaling NaNs and denormals in inactive lanes are preserved without exceptions.
        (
            &mulss,
            inactive,
            [0x0000_0001_3f80_0000, 1],
            0x1f80,
            inactive,
            0x1f80,
        ),
    ];
    for (guest, a, b, csr, expected, status) in cases {
        let mut run = LiftTest::new(guest).compile().unwrap();
        run.ctx.xmm.0[0] = a;
        run.ctx.xmm.0[1] = b;
        run.ctx.mxcsr = csr;
        run.enter();
        assert_eq!((run.ctx.xmm.0[0], run.ctx.mxcsr), (expected, status));

        #[cfg(feature = "unicorn-oracle")]
        assert_arm64_output(guest, a, b, csr, expected, status);
    }
}

#[cfg(feature = "unicorn-oracle")]
fn assert_arm64_output(
    guest: &[u8],
    a: [u64; 2],
    b: [u64; 2],
    csr: u32,
    expected: [u64; 2],
    flags: u32,
) {
    use microlift::context::RegisterContext;
    use unicorn_engine::{Arch, Mode, Prot, RegisterARM64 as Reg, Unicorn};

    let mut code = lift_to_code::<X86_64>(guest, 0x1000, LifterConfig::default()).unwrap();
    code.func.signature.call_conv = CallConv::SystemV;
    let bytes =
        ArtifactBackend::compile_lifted_to_raw(code, Some("aarch64-unknown-linux-gnu"), None)
            .unwrap();
    const TEXT: u64 = 0x1000;
    const STOP: u64 = 0x2000;
    const CTX: u64 = 0x3000;
    const GUEST_SP: u64 = 0x4000;
    let xmm = CTX + std::mem::offset_of!(RegisterContext, xmm) as u64;
    let mxcsr = CTX + std::mem::offset_of!(RegisterContext, mxcsr) as u64;
    let mut uc = Unicorn::new(Arch::ARM64, Mode::LITTLE_ENDIAN).unwrap();
    uc.mem_map(TEXT, 0x5000, Prot::ALL).unwrap();
    uc.mem_write(TEXT, &bytes).unwrap();
    uc.mem_write(
        CTX + std::mem::offset_of!(RegisterContext, rsp) as u64,
        &GUEST_SP.to_le_bytes(),
    )
    .unwrap();
    uc.mem_write(GUEST_SP, &u64::MAX.to_le_bytes()).unwrap();
    for (index, word) in a.into_iter().chain(b).enumerate() {
        uc.mem_write(xmm + index as u64 * 8, &word.to_le_bytes())
            .unwrap();
    }
    uc.mem_write(mxcsr, &csr.to_le_bytes()).unwrap();
    for (reg, value) in [
        (Reg::CPACR_EL1, 3 << 20),
        (Reg::FPCR, 0x0140_0000),
        (Reg::FPSR, 0x81),
        (Reg::SP, 0x6000),
        (Reg::X0, CTX),
        (Reg::LR, STOP),
    ] {
        uc.reg_write(reg, value).unwrap();
    }
    uc.emu_start(TEXT, STOP, 0, 3000).unwrap();
    assert_eq!(uc.reg_read(Reg::PC).unwrap(), STOP);
    assert_eq!(uc.reg_read(Reg::FPCR).unwrap(), 0x0140_0000);
    assert_eq!(uc.reg_read(Reg::FPSR).unwrap(), 0x81);
    for (index, word) in expected.into_iter().enumerate() {
        assert_eq!(
            uc.mem_read_as_vec(xmm + index as u64 * 8, 8).unwrap(),
            word.to_le_bytes()
        );
    }
    assert_eq!(uc.mem_read_as_vec(mxcsr, 4).unwrap(), flags.to_le_bytes());
}
