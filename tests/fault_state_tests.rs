//! Guest state at instructions that fault ([`LifterConfig::fault_states`]).

use std::mem::offset_of;

use microlift::arch::x86_64::X86_64;
use microlift::arch::x86_64::context::RegisterContext;
use microlift::backend::CraneliftBackend;
use microlift::core::bridge::{BridgeEffects, BridgeImport, RegMask};
use microlift::core::fault::{HostState, Recovered};
use microlift::core::{LifterConfig, VmResumptionPoints, lift_to_code};

const BASE: u64 = 0x1000;
const IMPORT: u64 = 0x2000;
const RCX: usize = offset_of!(RegisterContext, rcx);
const RSI: usize = offset_of!(RegisterContext, rsi);
const RDI: usize = offset_of!(RegisterContext, rdi);
const RBP: usize = offset_of!(RegisterContext, rbp);
/// `BridgeEffects` numbers registers as x86 encodes them.
const RAX_INDEX: u8 = 0;
const RDI_INDEX: u8 = 7;

/// A host whose registers and frame are all zero: only where a value comes from matters.
struct Zeroed;

impl HostState for Zeroed {
    fn int(&self, _: u8) -> u64 {
        0
    }
    fn vector(&self, _: u8) -> u128 {
        0
    }
    fn frame(&self, _: i32) -> Option<u128> {
        Some(0)
    }
}

/// Where the fields at `offsets` are, at every trap of the instruction at `va`. `bytes` end in
/// `ud2`, as a `ret` may go back to the start and so merges the entry state with later ones.
fn recovered<const N: usize>(
    bytes: &[u8],
    va: u64,
    offsets: [usize; N],
    configure: impl Fn(&mut LifterConfig),
) -> Vec<[Recovered; N]> {
    let mut config = LifterConfig {
        fault_states: true,
        ..LifterConfig::default()
    };
    configure(&mut config);
    let code = lift_to_code::<X86_64>(bytes, BASE, config).unwrap();
    let mut backend = CraneliftBackend::new().unwrap();
    let (_, map) = backend.compile_lifted_with_map(code).unwrap();
    let mut traps = Vec::new();
    for range in map.ranges_for(va) {
        for offset in range.start..range.end {
            let mut fields = [Recovered::Unknown; N];
            let at = map.faults().recover(offset, &Zeroed, |field, value| {
                if let Some(index) = offsets.iter().position(|&o| o == field.offset as usize) {
                    fields[index] = value;
                }
            });
            if let Some(at) = at {
                assert_eq!(at, va);
                traps.push(fields);
            }
        }
    }
    traps
}

unsafe extern "C" fn nothing(_: *mut RegisterContext, _: u64) -> u32 {
    0
}

#[test]
fn a_register_a_bridge_call_stored_over_is_not_read_from_the_context() {
    #[rustfmt::skip]
    let moved_back = [
        0x48, 0x89, 0xFB,              // mov rbx, rdi
        0xBF, 0x05, 0x00, 0x00, 0x00,  // mov edi, 5
        0xE8, 0xF3, 0x0F, 0x00, 0x00,  // call IMPORT
        0x48, 0x89, 0xDF,              // mov rdi, rbx
        0x48, 0x8B, 0x07,              // mov rax, [rdi]
        0x0F, 0x0B,                    // ud2
    ];
    #[rustfmt::skip]
    let untouched = [
        0xE8, 0xFB, 0x0F, 0x00, 0x00,  // call IMPORT
        0x48, 0x8B, 0x07,              // mov rax, [rdi]
        0xBF, 0x05, 0x00, 0x00, 0x00,  // mov edi, 5
        0x0F, 0x0B,                    // ud2
    ];
    let bridged = |config: &mut LifterConfig| {
        let effects = BridgeEffects::new(RegMask::gpr(RDI_INDEX), RegMask::gpr(RAX_INDEX));
        let bridge = BridgeImport::direct("nothing", nothing as *const u8).with_effects(effects);
        config.register_bridge_import(IMPORT, bridge);
        // Coming back in after the call would merge the entry state into every register.
        config.resumption = VmResumptionPoints::None;
    };
    let traps = recovered(&moved_back, BASE + 0x10, [RDI], bridged);
    assert_eq!(traps, [[Recovered::Value(0)]]);
    // The bridge call stores what the field holds anyway, and the exit is after the fault.
    let traps = recovered(&untouched, BASE + 5, [RDI], bridged);
    assert_eq!(traps, [[Recovered::Context]]);
}

#[test]
fn a_fault_in_a_repeated_string_operation_reports_the_elements_done() {
    let ops: [(&[u8], &[usize]); 6] = [
        (&[0xF3, 0xA4, 0x0F, 0x0B], &[RCX, RSI, RDI]), // rep movsb
        (&[0xF3, 0x48, 0xA5, 0x0F, 0x0B], &[RCX, RSI, RDI]), // rep movsq
        (&[0xF3, 0x48, 0xAB, 0x0F, 0x0B], &[RCX, RDI]), // rep stosq
        (&[0xF3, 0x48, 0xAD, 0x0F, 0x0B], &[RCX, RSI]), // rep lodsq
        (&[0xF3, 0x48, 0xA7, 0x0F, 0x0B], &[RCX, RSI, RDI]), // repe cmpsq
        (&[0xF2, 0x48, 0xAF, 0x0F, 0x0B], &[RCX, RDI]), // repne scasq
    ];
    for (bytes, advances) in ops {
        let offsets = [RCX, RSI, RDI];
        let traps = recovered(bytes, BASE, offsets, |_| ());
        assert!(!traps.is_empty(), "{bytes:02x?}");
        for trap in traps {
            for (offset, value) in offsets.into_iter().zip(trap) {
                // The context holds what the registers were before the first element.
                let want = match advances.contains(&offset) {
                    true => Recovered::Value(0),
                    false => Recovered::Context,
                };
                assert_eq!(value, want, "{bytes:02x?} {offset}");
            }
        }
    }
}

#[test]
fn a_faulting_leave_reports_the_state_before_it() {
    for bytes in [&[0xC9, 0x0F, 0x0B][..], &[0x66, 0xC9, 0x0F, 0x0B]] {
        let traps = recovered(bytes, BASE, [RBP], |_| ());
        assert_eq!(traps, [[Recovered::Context]], "{bytes:02x?}");
    }
}
