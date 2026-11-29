#![cfg(feature = "testkit")]

use microlift::testkit::prelude::*;
use microlift::{arch::x86_64::jumptable::analyze_jump_tables, context::MemorySegment};

#[test]
fn syscall_saves_pc_and_flags_before_the_callback() {
    unsafe extern "C" fn capture(ctx: *mut RegisterContext) {
        let ctx = unsafe { &mut *ctx };
        ctx.r8 = ctx.rcx;
        ctx.r9 = ctx.r11;
    }
    // STC; STD; SYSCALL; UD2
    let out = LiftTest::new(&[0xf9, 0xfd, 0x0f, 5, 0x0f, 0x0b])
        .at(0x1000)
        .reg(|ctx| ctx.callbacks.handle_syscall = capture)
        .run();
    assert_eq!(out.ctx.r8, 0x1004);
    assert_eq!(out.ctx.r9 & 0x403, 0x403);
}

#[test]
fn an_empty_repeated_port_transfer_never_reaches_the_host() {
    for op in [0x6c, 0x6e] {
        let out = LiftTest::new(&[0x67, 0xf3, op, 0x0f, 0x0b])
            .reg(|c| c.rcx = 1u64 << 32)
            .run();
        assert_eq!(out.exit, ExitReason::Ud2);
    }
}

#[test]
fn system_register_moves_can_use_the_interpreter() {
    unsafe extern "C" fn simulate(ctx: *mut RegisterContext, count: u64) {
        let c = unsafe { &mut *ctx };
        c.rax = count;
        c.rip += count * 3;
    }
    // MOV RAX,CR0; MOV DR0,RAX; UD2
    let out = LiftTest::new(&[0x0f, 0x20, 0xc0, 0x0f, 0x23, 0xc0, 0x0f, 0x0b])
        .with_config(|c| c.interpreter_fallback = true)
        .reg(|c| c.callbacks.interpreter_fallback = simulate)
        .run();
    assert_eq!((out.exit, out.ctx.rax), (ExitReason::Ud2, 2));
}

#[test]
fn far_memory_transfers_are_not_near_calls_or_jumps() {
    use microlift::{
        arch::x86_64::X86_64,
        core::{LifterConfig, lift_to_code},
    };
    for modrm in [0x18, 0x28] {
        // CALL FAR [RAX], JMP FAR [RAX]
        let bytes = [0x48, 0xff, modrm];
        assert!(lift_to_code::<X86_64>(&bytes, 0x1000, LifterConfig::default()).is_err());
        let config = LifterConfig {
            interpreter_fallback: true,
            ..Default::default()
        };
        assert!(lift_to_code::<X86_64>(&bytes, 0x1000, config).is_ok());
    }
}

#[test]
fn iret_and_system_returns_end_the_interpreter_run() {
    use microlift::arch::{
        ControlFlowKind,
        x86_64::decode::{control_flow, decode_one},
    };
    for code in [&[0x48, 0xcf][..], &[0x48, 0x0f, 0x07], &[0x48, 0x0f, 0x35]] {
        assert_eq!(
            control_flow(&decode_one(code, 0).unwrap()).kind,
            ControlFlowKind::Ret
        );
    }
}

#[test]
fn transactional_begin_and_abort_are_control_transfers() {
    use microlift::arch::{
        ControlFlowKind,
        x86_64::decode::{control_flow, decode_one},
    };
    let begin = control_flow(&decode_one(&[0xc7, 0xf8, 8, 0, 0, 0], 0x1000).unwrap());
    assert_eq!(
        (begin.kind, begin.static_targets),
        (ControlFlowKind::CondBranch, vec![0x100e])
    );
    let abort = control_flow(&decode_one(&[0xc6, 0xf8, 1], 0x2000).unwrap());
    assert_eq!(abort.kind, ControlFlowKind::IndirectBranch);
}

#[test]
fn signed_absolute_and_unsigned_relative_table_entries_use_their_load_width() {
    // The guard fixes the count at one, allowing a target outside the region.
    let guard = [0x48, 0x83, 0xff, 0, 0x77, 0x40]; // cmp rdi,0; ja default
    let data = MemorySegment::new(0x2000, 0xffff_f000u32.to_le_bytes().to_vec(), false);
    for (load, suffix, expected) in [
        (&[0x48, 0x63][..], &[][..], 0xffff_ffff_ffff_f000),
        (&[0x8b][..], &[0x48, 0x01, 0xca][..], 0x1_0000_1000),
    ] {
        let mut code = guard.to_vec();
        code.extend([0xb9, 0, 0x20, 0, 0]); // mov ecx,0x2000
        code.extend(load);
        code.extend([0x14, 0xb9]); // edx/rdx,[rcx+rdi*4]
        code.extend(suffix); // add rdx,rcx, for the relative form
        let jmp = 0x1000 + code.len() as u64;
        code.extend([0xff, 0xe2]); // jmp rdx
        let tables = analyze_jump_tables(&code, 0x1000, std::slice::from_ref(&data));
        assert_eq!(tables[&jmp].targets, [expected]);
    }
}

#[test]
fn relative_table_addition_wraps_at_the_destination_width() {
    let data = MemorySegment::new(0x2000, 0x1010u32.to_le_bytes().to_vec(), false);
    let code = [
        0xb9, 0xf0, 0xff, 0xff, 0xff, // mov ecx,0xfffffff0
        0x8b, 0x14, 0xbd, 0, 0x20, 0, 0, // mov edx,[rdi*4+0x2000]
        0x01, 0xca, // add edx,ecx
        0xff, 0xe2, // jmp rdx
    ];
    let tables = analyze_jump_tables(&code, 0x1000, &[data]);
    assert_eq!(tables[&0x100e].targets, [0x1000]);
}

#[test]
fn address_overridden_table_bases_wrap_at_32_bits() {
    let code = [
        0xb9, 0xf8, 0xff, 0xff, 0xff, // mov ecx,-8
        0x67, 0xff, 0x64, 0xc1, 0x10, // jmp qword [ecx+eax*8+16]
    ];
    let data = MemorySegment::new(8, 0x1000u64.to_le_bytes().to_vec(), false);
    let tables = analyze_jump_tables(&code, 0x1000, &[data]);
    assert_eq!(tables[&0x1005].table, 8);
}

#[test]
fn recovery_cannot_publish_an_overflowing_table_extent() {
    let code = [
        0x48, 0x83, 0xf8, 0, 0x77, 0x40, // cmp rax,0; ja default
        0x48, 0xc7, 0xc1, 0xf8, 0xff, 0xff, 0xff, // mov rcx,-8
        0xff, 0x24, 0xc1, // jmp [rcx+rax*8]
    ];
    let data = MemorySegment::new(u64::MAX - 7, 0x1000u64.to_le_bytes().to_vec(), false);
    assert!(analyze_jump_tables(&code, 0x1000, &[data]).is_empty());
}

#[test]
fn a_writable_overlay_invalidates_a_read_only_table_entry() {
    let code = [0xff, 0x24, 0xc5, 0, 0x20, 0, 0]; // jmp [rax*8+0x2000]
    let word = MemorySegment::new(0x2000, 0x1000u64.to_le_bytes().to_vec(), false);
    let overlay = MemorySegment::new(0x2003, vec![0], true);
    assert!(analyze_jump_tables(&code, 0x1000, &[word, overlay]).is_empty());
}

#[test]
fn a_table_pointer_can_be_formed_by_eip_relative_lea() {
    let code = [
        0x67, 0x48, 0x8d, 0x0d, 0xf8, 0x0f, 0, 0, // lea rcx,[eip+0xff8]
        0xff, 0x24, 0xc1, // jmp [rcx+rax*8]
    ];
    let data = MemorySegment::new(0x2000, 0x1000u64.to_le_bytes().to_vec(), false);
    let tables = analyze_jump_tables(&code, 0x1000, &[data]);
    assert_eq!(tables[&0x1008].table, 0x2000);
}

#[test]
fn multiply_effects_kill_the_previous_zero_and_sign_flags() {
    use microlift::arch::x86_64::decode::{decode_one, instruction_effects};
    let effects = instruction_effects(&decode_one(&[0x48, 0xf7, 0xe3], 0).unwrap()); // mul rbx
    for flag in ["cf", "of", "zf", "sf", "af", "pf"] {
        assert!(effects.writes.iter().any(|name| name == flag), "{flag}");
    }
}

#[test]
fn fcom_and_stac_report_their_status_register_outputs() {
    use microlift::arch::x86_64::decode::{decode_one, instruction_effects};
    let cmp = instruction_effects(&decode_one(&[0xd8, 0xd1], 0).unwrap()); // fcom st(1)
    for flag in ["c0", "c1", "c2", "c3"] {
        assert!(cmp.writes.iter().any(|name| name == flag), "{flag}");
    }
    let stac = instruction_effects(&decode_one(&[0x0f, 0x01, 0xcb], 0).unwrap());
    assert!(stac.writes.iter().any(|name| name == "ac"));
}

#[test]
fn address_overridden_movsd_uses_the_string_counter() {
    // With ECX zero there are no memory accesses.
    let out = LiftTest::new(&[0x67, 0xf3, 0xa5, 0x0f, 0x0b])
        .reg(|c| c.rcx = 1u64 << 32)
        .run();
    assert_eq!(out.exit, ExitReason::Ud2);
}

#[test]
fn a_branch_can_bypass_the_register_defining_the_table_base() {
    // JNE dispatch; MOV ECX,0x2000; dispatch: JMP [RCX+RAX*8]
    let code = [0x75, 5, 0xb9, 0, 0x20, 0, 0, 0xff, 0x24, 0xc1];
    let data = MemorySegment::new(0x2000, 0x1000u64.to_le_bytes().to_vec(), false);
    assert!(analyze_jump_tables(&code, 0x1000, &[data]).is_empty());
}

#[test]
fn the_last_guest_byte_can_belong_to_a_jump_table_dispatch() {
    let code = [0xff, 0x24, 0xc5, 0, 0x20, 0, 0]; // jmp [rax*8+0x2000]
    let ip = u64::MAX - 6;
    let data = MemorySegment::new(0x2000, ip.to_le_bytes().to_vec(), false);
    let tables = analyze_jump_tables(&code, ip, std::slice::from_ref(&data));
    assert_eq!(tables[&ip].targets, [ip]);
    assert!(analyze_jump_tables(&code, ip + 1, &[data]).is_empty());
}

#[test]
fn explicit_undefined_opcodes_have_no_fallthrough() {
    use microlift::arch::{
        ControlFlowKind,
        x86_64::decode::{control_flow, decode_one},
    };
    for bytes in [&[0x0f, 0x0b][..], &[0x0f, 0xb9, 0xc0], &[0x0f, 0xff, 0xc0]] {
        assert_eq!(
            control_flow(&decode_one(bytes, 0).unwrap()).kind,
            ControlFlowKind::Invalid
        );
    }
}

#[test]
fn system_and_virtual_machine_entry_end_interpreted_batches() {
    use microlift::arch::{
        ControlFlowKind,
        x86_64::decode::{control_flow, decode_one},
    };
    for bytes in [&[0x0f, 0x34][..], &[0x0f, 0x01, 0xc2], &[0x0f, 0x01, 0xd8]] {
        assert_eq!(
            control_flow(&decode_one(bytes, 0).unwrap()).kind,
            ControlFlowKind::Call {
                static_target: None
            }
        );
    }
}

#[test]
fn far_pointer_tables_are_not_flat_guest_addresses() {
    let code = [0x66, 0xff, 0x2c, 0x85, 0, 0x20, 0, 0]; // jmp far [rax*4+0x2000]
    let table = MemorySegment::new(0x2000, 0x1000u32.to_le_bytes().to_vec(), false);
    assert!(analyze_jump_tables(&code, 0x1000, &[table]).is_empty());
}

#[test]
fn bridge_effects_require_representable_argument_and_return_registers() {
    use iced_x86::Register;
    use microlift::{
        arch::x86_64::abi::abi_bridge_effects, core::abi::CallAbi,
        function_traits::FunctionArgumentType::*,
    };
    let mut abi = CallAbi::sysv_amd64();
    abi.int_arg_regs[0] = Register::FS.into();
    assert!(abi_bridge_effects(&abi, &[None, UnsignedWord]).is_none());
    abi.fp_ret_reg = 16;
    assert!(abi_bridge_effects(&abi, &[DoublePrecisionFp]).is_none());
}

#[test]
fn ip_relative_memory_and_lea_depend_on_the_instruction_pointer() {
    use microlift::arch::x86_64::decode::{decode_one, instruction_effects};
    for (code, reg) in [
        (&[0x48, 0x8b, 5, 0, 0, 0, 0][..], "rip"),
        (&[0x67, 0x48, 0x8d, 5, 0, 0, 0, 0][..], "eip"),
    ] {
        let effects = instruction_effects(&decode_one(code, 0x1000).unwrap());
        assert!(effects.reads.iter().any(|name| name == reg));
    }
    let nop = decode_one(&[0x0f, 0x1f, 5, 0, 0, 0, 0], 0).unwrap();
    assert!(instruction_effects(&nop).reads.is_empty());
}

#[test]
fn segment_base_writes_feed_segmented_memory_reads() {
    use microlift::arch::x86_64::decode::{decode_one, instruction_effects};
    let effects = |bytes: &[u8]| instruction_effects(&decode_one(bytes, 0).unwrap());
    for (prefix, modrm, base) in [(0x64, 0xd0, "fs_base"), (0x65, 0xd8, "gs_base")] {
        assert!(
            effects(&[0xf3, 0x48, 0x0f, 0xae, modrm])
                .writes
                .iter()
                .any(|n| n == base)
        );
        assert!(
            effects(&[prefix, 0x48, 0x8b, 3])
                .reads
                .iter()
                .any(|n| n == base)
        );
        assert!(
            !effects(&[prefix, 0x48, 0x8d, 3])
                .reads
                .iter()
                .any(|n| n == base)
        );
    }
}

#[test]
fn interpreted_system_moves_do_not_advertise_transparent_flag_effects() {
    use microlift::arch::x86_64::{decode::decode_one, flag_effects::flag_effects};
    for code in [[0x0f, 0x20, 0xc0], [0x0f, 0x23, 0xc0]] {
        assert!(flag_effects(&decode_one(&code, 0).unwrap()).is_none());
    }
}

#[test]
fn spill_placement_can_use_the_last_offset_without_wrapping_the_next_one() {
    use microlift::{
        core::abi::{ArgLocation, CallAbi, StackArgs},
        function_traits::FunctionArgumentType::*,
    };
    let mut abi = CallAbi::sysv_amd64().with_stack_args(StackArgs {
        reserved_bytes: u32::MAX - 7,
        slot_bytes: 8,
    });
    abi.int_arg_regs.clear();
    assert_eq!(
        abi.place_args(&[None, UnsignedWord]).unwrap()[0].1,
        ArgLocation::Stack(u32::MAX - 7)
    );
    assert!(
        abi.place_args(&[None, UnsignedWord, UnsignedWord])
            .is_none()
    );
}

#[test]
fn a_full_width_guard_bounds_an_index_copied_from_its_low_dword() {
    let code = [
        0x48, 0x83, 0xff, 1, 0x77, 0x40, // cmp rdi,1; ja default
        0x89, 0xfa, // mov edx,edi
        0xff, 0x24, 0xd5, 0, 0x20, 0, 0, // jmp [rdx*8+0x2000]
    ];
    // Both cases lie outside the local block, so an unbounded walk cannot recover them.
    let entries = [0x3000u64.to_le_bytes(), 0x4000u64.to_le_bytes()].concat();
    let tables = analyze_jump_tables(&code, 0x1000, &[MemorySegment::new(0x2000, entries, false)]);
    assert!(tables[&0x1008].bounded);
    assert_eq!(tables[&0x1008].targets, [0x3000, 0x4000]);
}

#[test]
fn far_return_restores_the_popped_code_selector() {
    let mut frame = [0u64, 0x1234_0033];
    let out = LiftTest::new(&[0x48, 0xcb]).no_unicorn()
        .reg(|ctx| { ctx.rsp = frame.as_mut_ptr() as u64; ctx.cs = 0x23; }).run();
    assert_eq!(out.ctx.cs, 0x33);
}

#[test]
fn zero_trip_addr32_rep_strings_publish_the_zero_extended_count() {
    let src = 0x1234_5678_0000_5678;
    let dst = 0x4321_8765_0000_8765;
    for (opcode, expected_src, expected_dst) in [
        (0xa4, 0x5678, 0x8765), // MOVSB
        (0xaa, src, 0x8765),    // STOSB
        (0xac, src, dst),       // LODSB
    ] {
        let out = LiftTest::new(&[0x67, 0xf3, opcode, 0x0f, 0x0b])
            .no_unicorn()
            .reg(|ctx| {
                ctx.rcx = 0xaaaa_3333_0000_0000;
                ctx.rsi = src;
                ctx.rdi = dst;
            })
            .run();
        assert_eq!((out.ctx.rcx, out.ctx.rsi, out.ctx.rdi), (0, expected_src, expected_dst));
    }
}
