use super::{Op, Shape, mark};
use crate::arch::x86_64::{Lifter, context::RegisterContext};
use crate::core::GeneratedNan;
use cranelift::codegen::ir::BlockArg;
use cranelift::prelude::*;

impl Lifter<'_> {
    pub(in crate::arch::x86_64) fn with_native_fp(
        &mut self,
        op: Op,
        a: Value,
        b: Value,
        portable: impl FnOnce(&mut Self) -> Value,
    ) -> Value {
        let shape = match self.builder.func.dfg.value_type(a) {
            types::F32 => Shape::Ss,
            types::F64 => Shape::Sd,
            types::F32X4 => Shape::Ps,
            types::F64X2 => Shape::Pd,
            ty => unreachable!("unexpected SSE operand {ty}"),
        };
        self.native_fp_site(op, shape, false, &[a, b], |s| [portable(s)])[0]
    }

    pub(in crate::arch::x86_64) fn with_native_fp_pair(
        &mut self,
        op: Op,
        shape: Shape,
        a: (Value, Value),
        b: (Value, Value),
        portable: impl FnOnce(&mut Self) -> (Value, Value),
    ) -> (Value, Value) {
        let [lo, hi] = self.native_fp_site(op, shape, true, &[a.0, a.1, b.0, b.1], |s| {
            let (lo, hi) = portable(s);
            [lo, hi]
        });
        (lo, hi)
    }

    /// Standalone CLIF always executes the portable operation. A module that
    /// supplies a native leaf can replace this branch before optimization.
    /// Each site's MXCSR update precedes the next site, including within reductions.
    fn native_fp_site<const R: usize>(
        &mut self,
        op: Op,
        shape: Shape,
        split: bool,
        inputs: &[Value],
        portable: impl FnOnce(&mut Self) -> [Value; R],
    ) -> [Value; R] {
        if self.config.analysis_mode {
            return portable(self);
        }
        let ctx = self.builder.use_var(self.state.context_ptr);
        let ptr = self
            .builder
            .ins()
            .iadd_imm_s(ctx, std::mem::offset_of!(RegisterContext, mxcsr) as i64);
        let entry = self.builder.create_block();
        let fallback = self.builder.create_block();
        let done = self.builder.create_block();

        let mut args = Vec::with_capacity(inputs.len() + 1);
        for value in inputs.iter().copied().chain([ptr]) {
            self.builder
                .append_block_param(entry, self.builder.func.dfg.value_type(value));
            args.push(BlockArg::Value(value));
        }
        for value in &inputs[..R] {
            self.builder
                .append_block_param(done, self.builder.func.dfg.value_type(*value));
        }
        self.builder.ins().jump(entry, &args);
        self.builder.switch_to_block(entry);
        self.builder.seal_block(entry);
        let zero = self.builder.ins().iconst(types::I8, 0);
        let passthrough: [BlockArg; R] =
            std::array::from_fn(|i| self.builder.block_params(entry)[i].into());
        self.builder
            .ins()
            .brif(zero, done, &passthrough, fallback, &[]);
        let host_nan = self.generated_nan() == GeneratedNan::HostDefault;
        mark(self.builder.func, entry, op, shape, host_nan, split);

        self.builder.switch_to_block(fallback);
        self.builder.seal_block(fallback);
        let result = portable(self);
        self.builder.ins().jump(done, &result.map(BlockArg::Value));
        self.builder.switch_to_block(done);
        self.builder.seal_block(done);
        std::array::from_fn(|i| self.builder.block_params(done)[i])
    }
}
