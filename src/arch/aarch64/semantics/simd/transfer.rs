//! SIMD loads and stores. Compute writeback before the first access and commit it last.

use super::*;

impl Lifter64<'_> {
    fn transfer_v(&mut self, load: bool, reg: u16, size: Size, addr: Value, offset: i32) {
        let flags = self.guest_flags;
        if size == Size::Q && self.state.v_hi.is_none() {
            if load {
                let v = self.builder.ins().load(types::I64X2, flags, addr, offset);
                self.put_packed(reg, v);
            } else {
                let v = self.packed(reg, types::I64X2);
                self.builder.ins().store(flags, v, addr, offset);
            }
            return;
        }
        if matches!(size, Size::S | Size::D) && self.state.v_hi.is_none() {
            let ty = scalar(size);
            let fp = packed::float_lane_type(ty);
            if load {
                let v = self.builder.ins().load(fp, flags, addr, offset);
                self.put_lanes(reg, ty, &[v]);
            } else {
                let v = self.float_lane(reg, fp, 0);
                self.builder.ins().store(flags, v, addr, offset);
            }
            return;
        }
        let ty = if size == Size::Q {
            types::I64
        } else {
            scalar(size)
        };
        let count = if size == Size::Q { 2 } else { 1 };
        let mut values = Vec::new();
        for i in 0..count {
            let disp = offset + i32::from(i) * ty.bytes() as i32;
            if load {
                values.push(self.builder.ins().load(ty, flags, addr, disp));
            } else {
                let val = self.lane(reg, ty, i);
                self.builder.ins().store(flags, val, addr, disp);
            }
        }
        if load {
            self.put_lanes(reg, ty, &values);
        }
    }

    pub(super) fn simd_transfer(&mut self, instr: &A64Instr) -> crate::Result<()> {
        let op = instr.inst.opcode;
        let [SIMDRegister(size, first), second, third, _] = instr.inst.operands else {
            return Err(unsupported(op));
        };
        let load = matches!(op, LDR | LDUR | LDP | LDNP);
        let (pair, mem) = match second {
            SIMDRegister(_, reg) => (Some(reg), third),
            _ => (None, second),
        };
        let (addr, wb) = match mem {
            PCOffset(offset) => (
                self.runtime_addr(instr.ip.wrapping_add_signed(offset)),
                None,
            ),
            _ => self.mem_address(mem)?,
        };
        self.transfer_v(load, first, size, addr, 0);
        if let Some(reg) = pair {
            self.transfer_v(load, reg, size, addr, scalar(size).bytes() as i32);
        }
        self.apply_writeback(wb);
        Ok(())
    }

    pub(super) fn struct_transfer(
        &mut self,
        op: Opcode,
        group: Operand,
        mem: Operand,
    ) -> crate::Result<()> {
        let (addr, wb) = self.mem_address(mem)?;
        let flags = self.guest_flags;
        let load = !matches!(op, ST1 | ST2 | ST3 | ST4);
        match group {
            SIMDRegisterGroup(width, first, _, count) if matches!(op, LD1 | ST1) => {
                for i in 0..count {
                    let reg = (first + u16::from(i)) % 32;
                    self.transfer_v(
                        load,
                        reg,
                        width,
                        addr,
                        i32::from(i) * scalar(width).bytes() as i32,
                    );
                }
            }
            SIMDRegisterGroupLane(first, size, count, lane) => {
                let ty = scalar(size);
                if u32::from(lane) * ty.bits() >= 128 {
                    return Err(unsupported(op));
                }
                for i in 0..count {
                    let reg = (first + u16::from(i)) % 32;
                    let disp = i32::from(i) * ty.bytes() as i32;
                    if load {
                        let val = self.builder.ins().load(ty, flags, addr, disp);
                        self.insert_lane(reg, ty, lane, val);
                    } else {
                        let val = self.lane(reg, ty, lane);
                        self.builder.ins().store(flags, val, addr, disp);
                    }
                }
            }
            SIMDRegisterGroup(width, first, size, count) if self.packs_simd() => {
                let regs: Vec<_> = (0..count).map(|i| (first + u16::from(i)) % 32).collect();
                let (ty, bits) = (scalar(size), scalar(width).bits());
                match op {
                    LD1R | LD2R | LD3R | LD4R => {
                        for (i, &reg) in regs.iter().enumerate() {
                            let disp = i as i32 * ty.bytes() as i32;
                            let val = self.builder.ins().load(ty, flags, addr, disp);
                            let v = self.builder.ins().splat(packed::full(ty), val);
                            self.put_sized(reg, v, bits);
                        }
                    }
                    LD3 => self.load_triples([regs[0], regs[1], regs[2]], ty, bits, addr),
                    ST3 => self.store_triples([regs[0], regs[1], regs[2]], ty, bits, addr),
                    LD2 | LD4 => self.load_interleaved(&regs, ty, bits, addr),
                    ST2 | ST4 => self.store_interleaved(&regs, ty, bits, addr),
                    _ => return Err(unsupported(op)),
                }
            }
            SIMDRegisterGroup(width, first, size, count) => {
                let ty = scalar(size);
                let lanes = (scalar(width).bits() / ty.bits()) as u8;
                let replicate = matches!(op, LD1R | LD2R | LD3R | LD4R);
                for i in 0..count {
                    let reg = (first + u16::from(i)) % 32;
                    let mut values = Vec::new();
                    for j in 0..if replicate { 1 } else { lanes } {
                        let disp = i32::from(j * count + i) * ty.bytes() as i32;
                        if load {
                            values.push(self.builder.ins().load(ty, flags, addr, disp));
                        } else {
                            let val = self.lane(reg, ty, j);
                            self.builder.ins().store(flags, val, addr, disp);
                        }
                    }
                    if load {
                        values.resize(lanes as usize, values[0]);
                        self.put_lanes(reg, ty, &values);
                    }
                }
            }
            _ => return Err(unsupported(op)),
        }
        self.apply_writeback(wb);
        Ok(())
    }
}
