//! Byte table lookups. Each table register contributes all 16 bytes, even for 8B.

use super::*;

impl Lifter64<'_> {
    pub(super) fn table_lookup(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
        b: Operand,
    ) -> crate::Result<()> {
        let (
            SIMDRegisterGroup(Size::Q, first, Size::B, count),
            SIMDRegisterElements(_, rm, Size::B),
        ) = (a, b)
        else {
            return Err(unsupported(op));
        };
        const TABLE_BYTES: i64 = 16;
        const BYTE_SHIFT: i64 = u8::BITS.ilog2() as i64;
        const CHUNK_SHIFT: i64 = size_of::<u64>().ilog2() as i64;
        let regs = (0..count).map(|n| (first + u16::from(n)) % 32);
        let table_bytes = i64::from(count) * TABLE_BYTES;
        if self.state.v_hi.is_none() {
            let ty = types::I8X16;
            let indices = self.packed(rm, ty);
            let bytes = self.packed(first, ty);
            let mut v = self.builder.ins().swizzle(bytes, indices);
            for (n, reg) in regs.enumerate().skip(1) {
                let bytes = self.packed(reg, ty);
                // Swizzle zeroes out-of-range indices. Only one table can match.
                let base = self.builder.ins().iconst(types::I8, n as i64 * TABLE_BYTES);
                let base = self.builder.ins().splat(ty, base);
                let index = self.builder.ins().isub(indices, base);
                let part = self.builder.ins().swizzle(bytes, index);
                v = self.builder.ins().bor(v, part);
            }
            if op == TBX {
                let limit = self.builder.ins().iconst(types::I8, table_bytes);
                let limit = self.builder.ins().splat(ty, limit);
                let mask = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, indices, limit);
                let old = self.packed(dst.reg, ty);
                v = self.builder.ins().bitselect(mask, v, old);
            }
            if dst.lanes == 8 {
                let v = self.v_cast(v, types::I64X2);
                let low = self.builder.ins().extractlane(v, 0);
                self.put_lanes(dst.reg, types::I64, &[low]);
            } else {
                self.put_packed(dst.reg, v);
            }
            return Ok(());
        }
        let mut chunks = Vec::new();
        for reg in regs {
            chunks.push(self.lane(reg, types::I64, 0));
            chunks.push(self.lane(reg, types::I64, 1));
        }
        let mut values = Vec::new();
        for i in 0..dst.lanes {
            let index = self.lane(rm, types::I8, i);
            let chunk = self.builder.ins().ushr_imm_u(index, CHUNK_SHIFT);
            let mut source = chunks[0];
            for (j, &part) in chunks.iter().enumerate().skip(1) {
                let hit = self.builder.ins().icmp_imm_u(IntCC::Equal, chunk, j as i64);
                source = self.builder.ins().select(hit, part, source);
            }
            let shift = self.builder.ins().ishl_imm_u(index, BYTE_SHIFT);
            let byte = self.builder.ins().ushr(source, shift);
            let byte = self.builder.ins().ireduce(types::I8, byte);
            let miss = if op == TBX {
                self.lane(dst.reg, types::I8, i)
            } else {
                self.builder.ins().iconst(types::I8, 0)
            };
            let valid = self
                .builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedLessThan, index, table_bytes);
            values.push(self.builder.ins().select(valid, byte, miss));
        }
        self.put_lanes(dst.reg, types::I8, &values);
        Ok(())
    }
}
