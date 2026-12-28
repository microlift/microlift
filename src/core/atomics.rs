//! Register pair compare-and-swap for guests that allow writeback on failure.

use super::{Atomic128Mode, GuestArch, LiftEngine};
use cranelift::prelude::*;

impl<A: GuestArch> LiftEngine<'_, A> {
    /// Returns the observed halves (low first) and whether the exchange succeeded.
    pub(crate) fn compare_exchange_pair(
        &mut self,
        ptr: Value,
        expected: [Value; 2],
        replacement: [Value; 2],
    ) -> ([Value; 2], Value) {
        let flags = self.guest_flags;
        if self.builder.func.dfg.value_type(expected[0]) == types::I32 {
            // Backends only lower iconcat/isplit for I128.
            let shift = i64::from(types::I32.bits());
            let pack = |this: &mut Self, [lo, hi]: [Value; 2]| {
                let lo = this.builder.ins().uextend(types::I64, lo);
                let hi = this.builder.ins().uextend(types::I64, hi);
                let hi = this.builder.ins().ishl_imm_u(hi, shift);
                this.builder.ins().bor(lo, hi)
            };
            let expected = pack(self, expected);
            let replacement = pack(self, replacement);
            let old = self
                .builder
                .ins()
                .atomic_cas(flags, ptr, expected, replacement);
            let succeeded = self.builder.ins().icmp(IntCC::Equal, old, expected);
            let hi = self.builder.ins().ushr_imm_u(old, shift);
            let halves = [old, hi].map(|v| self.builder.ins().ireduce(types::I32, v));
            return (halves, succeeded);
        }

        match self.config.atomic128 {
            Atomic128Mode::Native => {
                let expected = self.builder.ins().iconcat(expected[0], expected[1]);
                let replacement = self.builder.ins().iconcat(replacement[0], replacement[1]);
                let old = self
                    .builder
                    .ins()
                    .atomic_cas(flags, ptr, expected, replacement);
                let succeeded = self.builder.ins().icmp(IntCC::Equal, old, expected);
                let (lo, hi) = self.builder.ins().isplit(old);
                ([lo, hi], succeeded)
            }
            Atomic128Mode::Emulated => {
                // FIXME (ACCURACY): Two plain accesses per pair are not atomic.
                let offsets = [0, types::I64.bytes() as i32];
                let old = offsets.map(|off| self.builder.ins().load(types::I64, flags, ptr, off));
                let lo_eq = self.builder.ins().icmp(IntCC::Equal, old[0], expected[0]);
                let hi_eq = self.builder.ins().icmp(IntCC::Equal, old[1], expected[1]);
                let succeeded = self.builder.ins().band(lo_eq, hi_eq);
                for (i, off) in offsets.into_iter().enumerate() {
                    let value = self.builder.ins().select(succeeded, replacement[i], old[i]);
                    self.builder.ins().store(flags, value, ptr, off);
                }
                (old, succeeded)
            }
            Atomic128Mode::Interpret => unreachable!("guest dispatch must invoke the interpreter"),
        }
    }
}
