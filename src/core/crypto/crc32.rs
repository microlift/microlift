//! CRC-32 and CRC-32C accumulators.
//!
//! Byte-at-a-time table algorithm over a read-only [`DataObject`](crate::core::DataObject).
//! Each width is outlined into a shared helper ([`Crc32Kernel`]); the table base is a parameter, not a symbol.

use crate::core::{GuestArch, LiftEngine};
use cranelift::prelude::*;
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::FunctionBuilder;

/// The polynomial a remainder is taken by.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Polynomial {
    /// CRC-32 (IEEE 802.3), as zlib computes it.
    Ieee,
    /// CRC-32C (Castagnoli).
    Castagnoli,
}

impl Polynomial {
    /// In reflected (LSB-first) form.
    const fn reflected(self) -> u32 {
        match self {
            Self::Ieee => 0xEDB8_8320,
            Self::Castagnoli => 0x82F6_3B78,
        }
    }

    fn table_symbol(self) -> &'static str {
        match self {
            Self::Ieee => "__microlift_crc32_table",
            Self::Castagnoli => "__microlift_crc32c_table",
        }
    }

    pub const fn table(self) -> [u32; 256] {
        let mut table = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut acc = i as u32;
            let mut step = 0;
            while step < 8 {
                acc = (acc >> 1) ^ (self.reflected() & (0u32.wrapping_sub(acc & 1)));
                step += 1;
            }
            table[i] = acc;
            i += 1;
        }
        table
    }

    fn table_bytes(self) -> Vec<u8> {
        self.table()
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect()
    }
}

/// Fold `bits` (8/16/32/64) bits of `data` into the `I32` remainder `crc`, reading the table at `table`.
pub fn emit_crc32(
    b: &mut FunctionBuilder,
    crc: Value,
    data: Value,
    bits: u32,
    table: Value,
    flags: MemFlagsData,
) -> Value {
    debug_assert!(matches!(bits, 8 | 16 | 32 | 64));
    let mut acc = crc;
    for byte in 0..bits / 8 {
        let shifted = if byte == 0 {
            data
        } else {
            b.ins().ushr_imm_u(data, i64::from(byte) * 8)
        };
        let low = b.ins().ireduce(types::I32, shifted);
        acc = fold_byte(b, acc, low, table, flags);
    }
    acc
}

/// One table step; reads only the low byte of `data`.
fn fold_byte(
    b: &mut FunctionBuilder,
    crc: Value,
    data: Value,
    table: Value,
    flags: MemFlagsData,
) -> Value {
    let mixed = b.ins().bxor(crc, data);
    let index = b.ins().band_imm_u(mixed, 0xff);
    let offset = b.ins().uextend(types::I64, index);
    let offset = b.ins().ishl_imm_u(offset, 2);
    let address = b.ins().iadd(table, offset);
    // `table_bytes` serializes entries in little-endian order on every target.
    let flags = flags.with_endianness(cranelift_codegen::ir::Endianness::Little);
    let entry = b.ins().load(types::I32, flags, address, 0);
    let shifted = b.ins().ushr_imm_u(crc, 8);
    b.ins().bxor(shifted, entry)
}

/// One outlinable fold of `bits` (8/16/32/64) bits of data.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Crc32Kernel {
    pub polynomial: Polynomial,
    pub bits: u32,
}

impl Crc32Kernel {
    /// Helper symbol; stable so AOT regions linked together share one copy.
    pub fn symbol(self) -> &'static str {
        match (self.polynomial, self.bits) {
            (Polynomial::Ieee, 8) => "__microlift_crc32_u8",
            (Polynomial::Ieee, 16) => "__microlift_crc32_u16",
            (Polynomial::Ieee, 32) => "__microlift_crc32_u32",
            (Polynomial::Ieee, 64) => "__microlift_crc32_u64",
            (Polynomial::Castagnoli, 8) => "__microlift_crc32c_u8",
            (Polynomial::Castagnoli, 16) => "__microlift_crc32c_u16",
            (Polynomial::Castagnoli, 32) => "__microlift_crc32c_u32",
            (Polynomial::Castagnoli, 64) => "__microlift_crc32c_u64",
            _ => unreachable!("no CRC-32 fold of {} bits", self.bits),
        }
    }

    /// `(crc: I32, data: I64, table: I64) -> I32`.
    pub fn signature(self, call_conv: CallConv) -> Signature {
        let mut sig = Signature::new(call_conv);
        sig.params.push(AbiParam::new(types::I32));
        sig.params.push(AbiParam::new(types::I64));
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I32));
        sig
    }

    pub fn build_body(self, b: &mut FunctionBuilder) {
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let p: Vec<Value> = b.block_params(entry).to_vec();
        let flags = crate::core::alias::region_flags(
            b.func,
            crate::core::alias::CONST_DATA_ID,
            "constant tables",
        )
        .with_readonly(true);
        let r = emit_crc32(b, p[0], p[1], self.bits, p[2], flags);
        b.ins().return_(&[r]);
    }
}

impl<A: GuestArch> LiftEngine<'_, A> {
    /// Emit one fold as a call to the shared helper, or inline when outlining is off.
    pub(crate) fn crc32_kernel(&mut self, kernel: Crc32Kernel, crc: Value, data: Value) -> Value {
        let table = self.data_constant(kernel.polynomial.table_symbol(), 4, || {
            kernel.polynomial.table_bytes()
        });

        if !self.outline_helpers() {
            let flags = self.const_data_flags;
            return emit_crc32(&mut self.builder, crc, data, kernel.bits, table, flags);
        }

        let call_conv = self.builder.func.signature.call_conv;
        let func_ref = self.outlined_helper(kernel.symbol(), kernel.signature(call_conv), |b| {
            kernel.build_body(b)
        });
        let call = self.builder.ins().call(func_ref, &[crc, data, table]);
        self.builder.inst_results(call)[0]
    }
}
