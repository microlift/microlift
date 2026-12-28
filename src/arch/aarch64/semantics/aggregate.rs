//! AAPCS64 guest placement, independent of the native C register classes.

use super::Lifter64;
use crate::core::abi::{ArgLocation, CallAbi, GuestReg, StackArgs};
use crate::core::aggregate::{
    AAPCS64_REGISTERS_PER_CLASS, Aggregate, AggregateSignature, EIGHTBYTE, Passing, Shape, is_fp,
    width_of,
};
use crate::core::fat_to_cl_type;
use crate::function_traits::FunctionArgumentType as T;
use cranelift::prelude::*;
use cranelift_codegen::ir::{FuncRef, StackSlot};

const INDIRECT_RESULT: u16 = 8;

struct Arguments {
    next: [usize; 2],
    stack: Option<u32>,
    layout: StackArgs,
}

impl Arguments {
    // A group uses consecutive registers or exhausts that bank and spills in full.
    fn take(&mut self, ty: T, count: usize) -> impl Iterator<Item = ArgLocation> + use<> {
        let fp = is_fp(ty);
        let bank = &mut self.next[usize::from(fp)];
        let first = *bank;
        let width = width_of(ty) as u32;
        let offset = if first + count <= AAPCS64_REGISTERS_PER_CLASS {
            *bank += count;
            None
        } else {
            *bank = AAPCS64_REGISTERS_PER_CLASS;
            Some(
                self.layout
                    .place(&mut self.stack, width, count as u32)
                    .expect("validated AAPCS64 group"),
            )
        };
        (0..count).map(move |i| {
            if let Some(offset) = offset {
                ArgLocation::Stack(offset + i as u32 * width)
            } else if fp {
                ArgLocation::FpReg((first + i) as u8)
            } else {
                ArgLocation::IntReg(GuestReg((first + i) as u32))
            }
        })
    }

    fn scalar(&mut self, ty: T) -> ArgLocation {
        self.take(ty, 1).next().unwrap()
    }
}

fn guest_passing(agg: &Aggregate) -> Passing {
    Passing::from_class(agg.aapcs64_class().expect("validated aggregate alignment"))
}

impl Lifter64<'_> {
    pub(super) fn aggregate_import(
        &mut self,
        target: FuncRef,
        plan: &AggregateSignature,
        abi: &CallAbi,
    ) {
        let layout = abi.stack_args.expect("validated AAPCS64 stack layout");
        let (result, params) = plan.shapes().split_first().unwrap();
        let mut args = Vec::with_capacity(plan.signature.params.len());
        let mut result_slot = None;
        if let Shape::Struct(agg) = result
            && plan.result == Passing::Indirect
        {
            // A large HFA still returns in V registers even on a SysV host.
            let ptr = if guest_passing(agg) == Passing::Indirect {
                self.read_reg_val(INDIRECT_RESULT, false, types::I64)
            } else {
                let slot = self.aggregate_slot(agg);
                result_slot = Some(slot);
                self.builder.ins().stack_addr(types::I64, slot, 0)
            };
            args.push(ptr);
        }

        let mut cursor = Arguments {
            next: [0; 2],
            stack: Some(layout.reserved_bytes),
            layout,
        };
        for (shape, (_, host)) in params.iter().zip(&plan.args) {
            let Shape::Struct(agg) = shape else {
                let ty = shape.scalar().unwrap();
                args.push(self.import_arg(ty, cursor.scalar(ty)));
                continue;
            };
            let slot = match guest_passing(agg) {
                Passing::Registers(regs) => {
                    let values: Vec<_> = cursor
                        .take(regs[0], regs.len())
                        .map(|loc| self.import_arg(regs[0], loc))
                        .collect();
                    if matches!(host, Passing::Registers(native) if native == &regs) {
                        args.extend(values);
                        continue;
                    }
                    self.spill_parts(agg, &values)
                }
                Passing::Indirect => {
                    let ptr = self.import_arg(T::Pointer, cursor.scalar(T::Pointer));
                    self.copy_by_value(agg, ptr)
                }
                _ => unreachable!(),
            };
            match host {
                Passing::Registers(regs) => args.extend(self.reload_parts(slot, regs)),
                Passing::Stack | Passing::Indirect => {
                    args.push(self.builder.ins().stack_addr(types::I64, slot, 0))
                }
                Passing::Scalar(_) => unreachable!(),
            }
        }
        let inst = self.call_native(target, &args);
        let values = self.builder.inst_results(inst).to_vec();
        match result {
            Shape::Scalar(ty) => {
                if let Some(&value) = values.first() {
                    self.scalar_result(0, value, *ty, abi);
                }
            }
            Shape::Struct(agg) => {
                let Passing::Registers(regs) = guest_passing(agg) else {
                    // The native callee wrote directly to [X8]. X0 is not a hidden argument.
                    return;
                };
                let values = if matches!(&plan.result, Passing::Registers(native) if native == &regs)
                {
                    values
                } else {
                    let slot = result_slot.unwrap_or_else(|| self.spill_parts(agg, &values));
                    self.reload_parts(slot, &regs)
                };
                for (i, value) in values.into_iter().enumerate() {
                    self.import_result(i as u16, value);
                }
            }
        }
    }

    fn aggregate_slot(&mut self, agg: &Aggregate) -> StackSlot {
        self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            agg.size.next_multiple_of(EIGHTBYTE) as u32,
            EIGHTBYTE.trailing_zeros() as u8,
        ))
    }

    // A callee can modify a by-value argument. Copy only actual members, never
    // read past the end of a guest object whose size is not a whole word.
    fn copy_by_value(&mut self, agg: &Aggregate, ptr: Value) -> StackSlot {
        let slot = self.aggregate_slot(agg);
        for leaf in &agg.leaves {
            let ty = fat_to_cl_type(leaf.ty).unwrap();
            let offset = leaf.offset as i32;
            let value = self.builder.ins().load(ty, self.guest_flags, ptr, offset);
            self.builder
                .ins()
                .stack_store(types::I64, value, slot, offset);
        }
        slot
    }

    // Reinterpret between packed SysV eightbytes and AAPCS64 members without FP arithmetic.
    fn spill_parts(&mut self, agg: &Aggregate, values: &[Value]) -> StackSlot {
        let slot = self.aggregate_slot(agg);
        let mut offset = 0;
        for &value in values {
            let ty = self.builder.func.dfg.value_type(value);
            self.builder
                .ins()
                .stack_store(types::I64, value, slot, offset);
            offset += ty.bytes() as i32;
        }
        slot
    }

    fn reload_parts(&mut self, slot: StackSlot, regs: &[T]) -> Vec<Value> {
        let mut offset = 0;
        regs.iter()
            .map(|&kind| {
                let ty = fat_to_cl_type(kind).unwrap();
                let value = self.builder.ins().stack_load(types::I64, ty, slot, offset);
                offset += ty.bytes() as i32;
                value
            })
            .collect()
    }
}
