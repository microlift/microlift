//! System V leaf: XMM0 and XMM1 are the operands, RDI points to the guest MXCSR.
//! Uses only SSE2, caller-saved registers, and eight bytes of private stack.

use super::{Op, Shape};

/// The host flags that are already sticky in the guest may remain set. If this
/// leaves the host's entire word usable for the operation, skip installing a
/// temporary MXCSR. If the operation leaves the saved word intact, skip the restore.
pub(super) fn code(op: Op, shape: Shape) -> Vec<u8> {
    let mut bytes = vec![
        0xf3, 0x0f, 0x1e, 0xfa,       // endbr64  (CET indirect-call target)
        0x48, 0x83, 0xec, 0x08,       // sub rsp,8
        0x0f, 0xae, 0x1c, 0x24,       // stmxcsr [rsp]  (original host state)
        0x8b, 0x07,                   // mov eax,[rdi]
        0xf6, 0xc4, 0x08,             // test ah,8  (guest underflow mask)
        0x75, 0x05,                   // jnz +5
        0x25, 0xff, 0x7f, 0x00, 0x00, // and eax,0x7fff  (FTZ is ignored with UM clear)
        0x8b, 0x0c, 0x24,             // mov ecx,[rsp]  (saved host MXCSR)
        0x89, 0xca,                   // mov edx,ecx
        0x21, 0xc2,                   // and edx,eax
        0x83, 0xe2, 0x3f,             // and edx,0x3f  (host flags already set in the guest)
        0x25, 0x40, 0xe0, 0x00, 0x00, // and eax,0xe040  (DAZ, RC, FTZ)
        0x09, 0xd0,                   // or eax,edx
        0x0d, 0x80, 0x1f, 0x00, 0x00, // or eax,0x1f80  (mask all host traps)
        0x39, 0xc8,                   // cmp eax,ecx
        0x74, 0x09,                   // je +9  (already installed)
        0x89, 0x44, 0x24, 0x04,       // mov [rsp+4],eax
        0x0f, 0xae, 0x54, 0x24, 0x04, // ldmxcsr [rsp+4]
    ];
    match shape {
        Shape::Ps => {}
        Shape::Pd => bytes.push(0x66),
        Shape::Ss => bytes.push(0xf3),
        Shape::Sd => bytes.push(0xf2),
    }
    let opcode = match op {
        Op::Add => 0x58,
        Op::Sub => 0x5c,
        Op::Mul => 0x59,
        Op::Div => 0x5e,
        Op::Sqrt => 0x51,
    };
    bytes.extend_from_slice(&[
        0x0f, opcode, 0xc1,           // OP xmm0,xmm1  (SQRT takes its argument from xmm1)
        0x0f, 0xae, 0x5c, 0x24, 0x04, // stmxcsr [rsp+4]  (status after OP)
        0x8b, 0x44, 0x24, 0x04,       // mov eax,[rsp+4]
        0x39, 0xc8,                   // cmp eax,ecx
        0x74, 0x04,                   // je +4  (saved host word is already active)
        0x0f, 0xae, 0x14, 0x24,       // ldmxcsr [rsp]  (restore host controls and status)
        0x83, 0xe0, 0x3f,             // and eax,0x3f
        0x09, 0x07,                   // or [rdi],eax  (accumulate guest sticky flags)
        0x48, 0x83, 0xc4, 0x08,       // add rsp,8
        0xc3,                         // ret
    ]);
    bytes
}
