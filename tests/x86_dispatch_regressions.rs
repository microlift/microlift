use iced_x86::{Decoder, DecoderOptions, Register};
use microlift::vsa::{RegisterValueSet, ValueSet, ValueSetAnalyzer, resolved_indirect_targets};

fn jump_targets(prefix: &[u8]) -> Option<Vec<u64>> {
    let mut bytes = prefix.to_vec();
    bytes.extend([0xff, 0xe0]); // jmp rax
    resolved_indirect_targets(&bytes, 0x1000, &[]).jumps.remove(&(0x1000 + prefix.len() as u64))
}

#[test]
fn system_entry_continuations_discard_stale_targets() {
    for system in [&[0x0f, 0x34][..], &[0x0f, 1, 0xc1]] {
        let mut code = vec![0xb8, 0x34, 0x12, 0, 0];
        code.extend(system);
        assert_eq!(jump_targets(&code), None);
    }
}

#[test]
fn function_call_abi_does_not_preserve_gprs_across_int80() {
    let mut pre = RegisterValueSet::new();
    pre.set(Register::RAX, ValueSet::Constant(1));
    let int = Decoder::new(64, &[0xcd, 0x80], DecoderOptions::NONE).decode();
    let post = ValueSetAnalyzer::new().with_standard_abi().transfer(&pre, &int);
    assert_eq!(post.get(Register::RAX), ValueSet::Top);
}

#[test]
fn address_bits_materialized_with_or_reach_indirect_dispatch() {
    // mov eax,0x2000; or eax,0x38
    assert_eq!(jump_targets(&[0xb8, 0, 0x20, 0, 0, 0x83, 0xc8, 0x38]), Some(vec![0x2038]));
}

#[test]
fn subtract_self_resets_an_unknown_address() {
    // sub eax,eax; add rax,0x20
    assert_eq!(jump_targets(&[0x29, 0xc0, 0x48, 0x83, 0xc0, 0x20]), Some(vec![0x20]));
}

#[test]
fn scaled_lea_tracks_wrapped_address_size_without_segment_base() {
    // mov ecx,2; mov eax,-4; addr32 fs lea rax,[eax+ecx*4+1]
    let code = [0xb9, 2, 0, 0, 0, 0xb8, 0xfc, 0xff, 0xff, 0xff, 0x67, 0x64, 0x48, 0x8d, 0x44, 0x88, 1];
    assert_eq!(jump_targets(&code), Some(vec![5]));
}

#[test]
fn relative_offsets_are_extended_at_the_source_width() {
    let mut code = vec![0xbb, 0x80, 0xff, 0xff, 0xff];
    code.extend([0x48, 0x63, 0xc3]); // movsxd rax,ebx
    assert_eq!(jump_targets(&code), Some(vec![(-128i64) as u64]));
    code.truncate(5);
    code.extend([0x0f, 0xb7, 0xc3]); // movzx eax,bx
    assert_eq!(jump_targets(&code), Some(vec![0xff80]));
}

#[test]
fn a_high_byte_source_keeps_its_own_address_bits() {
    // mov ebx,0x1234; mov al,bh via MOVZX (full destination)
    assert_eq!(jump_targets(&[0xbb, 0x34, 0x12, 0, 0, 0x0f, 0xb6, 0xc7]), Some(vec![0x12]));
}

#[test]
fn narrow_pointer_writes_keep_the_untouched_bits() {
    // mov eax,0x12345678; mov ah,0xab
    assert_eq!(jump_targets(&[0xb8, 0x78, 0x56, 0x34, 0x12, 0xb4, 0xab]), Some(vec![0x1234_ab78]));
    assert_eq!(jump_targets(&[0xb4, 0xab]), None);
}

#[test]
fn a_bridge_register_must_hold_its_declared_integer_type() {
    use microlift::{arch::x86_64::abi::abi_bridge_effects, core::abi::CallAbi, function_traits::FunctionArgumentType as F};
    let mut abi = CallAbi::sysv_amd64();
    abi.int_arg_regs[0] = Register::AL.into();
    abi.int_ret_reg = Register::AX.into();
    assert!(abi_bridge_effects(&abi, &[F::None, F::Pointer]).is_none());
    assert!(abi_bridge_effects(&abi, &[F::UnsignedWord]).is_none());
    assert!(abi_bridge_effects(&abi, &[F::UnsignedHalfword, F::UnsignedByte]).is_some());
}

#[test]
fn xmm_masks_do_not_alias_out_of_range_indices() {
    use microlift::arch::x86_64::abi::xmm_mask;
    assert_eq!(xmm_mask(&[0, 15, 16, 31, 32, 255]), xmm_mask(&[0, 15]));
}

#[test]
fn vector_pin_lookup_rejects_scratch_and_wrapped_indices() {
    use cranelift::prelude::{FunctionBuilder, FunctionBuilderContext};
    use cranelift_codegen::ir::Function;
    use microlift::{arch::x86_64::X86_64, core::{GuestArch, LifterConfig, pin::PinnedReg}};
    let mut func = Function::new();
    let mut context = FunctionBuilderContext::new();
    let mut builder = FunctionBuilder::new(&mut func, &mut context);
    let state = X86_64::new_state(&mut builder, &LifterConfig { use_vector_xmm: true, ..Default::default() });
    for idx in [16, 256] {
        assert!(X86_64::pinned_slot_var(&state, PinnedReg::vector(idx)).is_none());
    }
}
