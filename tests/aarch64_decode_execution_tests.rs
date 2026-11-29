use microlift::arch::aarch64::decode::{decode_one, decode_region, instr_next_ip};

#[test]
fn decode_across_the_last_aligned_address() {
    let bytes = [0x1f, 0x20, 0x03, 0xd5].repeat(2); // two NOPs
    let instructions = decode_region(&bytes, u64::MAX - 3);
    assert_eq!(instructions[0].ip, u64::MAX - 3);
    assert_eq!(instr_next_ip(&instructions[0]), 0);
    assert_eq!(instructions[1].ip, 0);
}

fn valid(word: u32) -> bool {
    decode_one(&word.to_le_bytes(), 0x1000).unwrap().valid
}

#[test]
fn logical_immediate_rejects_reserved_element_masks() {
    for (bad, good) in [
        (0x9240_fc20, 0x9240_f820), // 64-bit element of all ones
        (0x3200_f820, 0x3200_f020), // zero-length element
        (0x3240_0020, 0x3200_0020), // 64-bit element in W form
        (0x1200_bc20, 0x1200_b820), // 16-bit element of all ones
    ] {
        assert!(valid(good), "{good:#x}");
        assert!(!valid(bad), "{bad:#x}");
    }
}

#[test]
fn reserved_register_processing_selector_does_not_alias_scalar_ops() {
    for good in [0x9a80_0020, 0x9ac2_0820, 0x5ac0_1020, 0x9a02_0020] {
        assert!(valid(good));
        assert!(!valid(good | 1 << 21));
    }
}

#[test]
fn exception_and_debug_returns_have_no_fallthrough() {
    use microlift::arch::ControlFlowKind;
    use microlift::arch::aarch64::decode::control_flow;
    for word in [0xd69f_03e0u32, 0xd69f_0bff, 0xd69f_0fff, 0xd6bf_03e0] {
        let inst = decode_one(&word.to_le_bytes(), 0x1000).unwrap();
        assert!(inst.valid);
        assert_eq!(control_flow(&inst).kind, ControlFlowKind::IndirectBranch);
    }
}
