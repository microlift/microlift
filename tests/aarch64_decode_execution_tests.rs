use microlift::arch::aarch64::decode::{decode_one, decode_region, instr_next_ip};

#[test]
fn decode_across_the_last_aligned_address() {
    let bytes = [0x1f, 0x20, 0x03, 0xd5].repeat(2); // two NOPs
    let instructions = decode_region(&bytes, u64::MAX - 3);
    assert_eq!(instructions[0].ip, u64::MAX - 3);
    assert_eq!(instr_next_ip(&instructions[0]), 0);
    assert_eq!(instructions[1].ip, 0);
}
