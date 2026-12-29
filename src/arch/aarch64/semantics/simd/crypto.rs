//! The cryptographic extensions: AES and SHA, and SHA-3's three-operand logic.

use super::*;
use crate::core::crypto::aes::AesKernel;
use crate::core::specialize::Spec;

type Words = [Value; 4];

impl Lifter64<'_> {
    fn quads(&mut self, reg: u16) -> [Value; 2] {
        [0, 1].map(|i| self.lane(reg, types::I64, i))
    }

    fn words(&mut self, reg: u16) -> Words {
        [0, 1, 2, 3].map(|i| self.lane(reg, types::I32, i))
    }

    fn sum(&mut self, values: &[Value]) -> Value {
        let mut acc = values[0];
        for &value in &values[1..] {
            acc = self.builder.ins().iadd(acc, value);
        }
        acc
    }

    /// `x` rotated right by each of `rotations`, combined with exclusive or.
    fn sigma(&mut self, x: Value, rotations: &[i64]) -> Value {
        let parts: Vec<_> = rotations
            .iter()
            .map(|&n| self.builder.ins().rotr_imm_u(x, n))
            .collect();
        self.xor_all(&parts)
    }

    /// As [`Self::sigma`], with a last term that is shifted rather than rotated.
    fn schedule_sigma(&mut self, x: Value, rotations: &[i64], shift: i64) -> Value {
        let rotated = self.sigma(x, rotations);
        let shifted = self.builder.ins().ushr_imm_u(x, shift);
        self.builder.ins().bxor(rotated, shifted)
    }

    fn xor_all(&mut self, values: &[Value]) -> Value {
        let mut acc = values[0];
        for &value in &values[1..] {
            acc = self.builder.ins().bxor(acc, value);
        }
        acc
    }

    fn choose(&mut self, x: Value, y: Value, z: Value) -> Value {
        let differ = self.builder.ins().bxor(y, z);
        let taken = self.builder.ins().band(differ, x);
        self.builder.ins().bxor(taken, z)
    }

    fn majority(&mut self, x: Value, y: Value, z: Value) -> Value {
        let both = self.builder.ins().band(x, y);
        let either = self.builder.ins().bor(x, y);
        let third = self.builder.ins().band(either, z);
        self.builder.ins().bor(both, third)
    }

    fn aes_operation(&mut self, op: Opcode, rd: u16, rn: u16) {
        let kernel = match op {
            AESE => AesKernel::EncLast,
            AESD => AesKernel::DecLast,
            AESMC => AesKernel::MixColumns,
            _ => AesKernel::InvMixColumns,
        };
        // Arm adds the key before the transform, where AES-NI adds it after.
        let keyed = matches!(op, AESE | AESD);
        if self.state.v_hi.is_none() && self.config.specialization.allows(Spec::Aes) {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let zero = self.builder.ins().splat(types::I64X2, zero);
            let n = self.packed(rn, types::I64X2);
            let result = match kernel {
                AesKernel::MixColumns => {
                    // A whole round after the inverse of its other steps.
                    let undone = self.native_aes(AesKernel::DecLast, n, Some(zero));
                    self.native_aes(AesKernel::Enc, undone, Some(zero))
                }
                AesKernel::InvMixColumns => self.native_aes(kernel, n, None),
                _ => {
                    let d = self.packed(rd, types::I64X2);
                    let state = self.builder.ins().bxor(d, n);
                    self.native_aes(kernel, state, Some(zero))
                }
            };
            self.put_packed(rd, result);
            return;
        }
        let [mut lo, mut hi] = self.quads(rn);
        let mut operands = vec![];
        if keyed {
            let [d_lo, d_hi] = self.quads(rd);
            lo = self.builder.ins().bxor(lo, d_lo);
            hi = self.builder.ins().bxor(hi, d_hi);
            let zero = self.builder.ins().iconst(types::I64, 0);
            operands.extend([zero, zero]);
        }
        operands.splice(0..0, [lo, hi]);
        let (lo, hi) = self.aes_kernel(kernel, &operands);
        self.put_lanes(rd, types::I64, &[lo, hi]);
    }

    /// Four SHA-1 rounds over `abcd` and `e`.
    fn sha1_rounds(&mut self, op: Opcode, abcd: Words, mut e: Value, w: Words) -> Words {
        let [mut a, mut b, mut c, mut d] = abcd;
        for word in w {
            let mix = match op {
                SHA1C => self.choose(b, c, d),
                SHA1M => self.majority(b, c, d),
                _ => self.xor_all(&[b, c, d]),
            };
            let rotated = self.builder.ins().rotl_imm_u(a, 5);
            let next = self.sum(&[e, rotated, mix, word]);
            e = d;
            d = c;
            c = self.builder.ins().rotl_imm_u(b, 30);
            b = a;
            a = next;
        }
        [a, b, c, d]
    }

    /// Four SHA-256 rounds: the new `abcd` and `efgh`.
    fn sha256_rounds(&mut self, abcd: Words, efgh: Words, w: Words) -> (Words, Words) {
        let [mut a, mut b, mut c, mut d] = abcd;
        let [mut e, mut f, mut g, mut h] = efgh;
        for word in w {
            let mix = self.choose(e, f, g);
            let sigma = self.sigma(e, &[6, 11, 25]);
            let t = self.sum(&[h, sigma, mix, word]);
            let mix = self.majority(a, b, c);
            let sigma = self.sigma(a, &[2, 13, 22]);
            (h, g, f) = (g, f, e);
            e = self.builder.ins().iadd(d, t);
            (d, c, b) = (c, b, a);
            a = self.sum(&[t, sigma, mix]);
        }
        ([a, b, c, d], [e, f, g, h])
    }

    fn sha1(&mut self, op: Opcode, rd: u16, rn: u16, rm: Option<u16>) {
        let result = match (op, rm) {
            (SHA1H, _) => {
                let e = self.lane(rn, types::I32, 0);
                let rotated = self.builder.ins().rotl_imm_u(e, 30);
                self.put_lanes(rd, types::I32, &[rotated]);
                return;
            }
            (SHA1SU1, _) => {
                let [a, b] = [self.words(rd), self.words(rn)];
                let t = [1, 2, 3].map(|i| self.builder.ins().bxor(a[i - 1], b[i]));
                let [r0, r1, r2] = t.map(|x| self.builder.ins().rotl_imm_u(x, 1));
                let last = self.builder.ins().rotl_imm_u(a[3], 1);
                let carried = self.builder.ins().rotl_imm_u(t[0], 2);
                [r0, r1, r2, self.builder.ins().bxor(last, carried)]
            }
            (SHA1SU0, Some(rm)) => {
                let [a, b, c] = [rd, rn, rm].map(|reg| self.words(reg));
                let shifted = [a[2], a[3], b[0], b[1]];
                [0, 1, 2, 3].map(|i| self.xor_all(&[shifted[i], a[i], c[i]]))
            }
            (_, rm) => {
                let e = self.lane(rn, types::I32, 0);
                let abcd = self.words(rd);
                let w = self.words(rm.expect("SHA-1 rounds take a schedule"));
                self.sha1_rounds(op, abcd, e, w)
            }
        };
        self.put_lanes(rd, types::I32, &result);
    }

    fn sha256(&mut self, op: Opcode, rd: u16, rn: u16, rm: Option<u16>) {
        let [d, n] = [rd, rn].map(|reg| self.words(reg));
        let m = rm.map(|reg| self.words(reg));
        let result = match (op, m) {
            (SHA256H, Some(w)) => self.sha256_rounds(d, n, w).0,
            (SHA256H2, Some(w)) => self.sha256_rounds(n, d, w).1,
            (SHA256SU1, Some(m)) => {
                let added = [n[1], n[2], n[3], m[0]];
                let mut result = d;
                for i in 0..4 {
                    // The last two words depend on the first two.
                    let from = if i < 2 { m[i + 2] } else { result[i - 2] };
                    let sigma = self.schedule_sigma(from, &[17, 19], 10);
                    result[i] = self.sum(&[sigma, d[i], added[i]]);
                }
                result
            }
            _ => {
                let next = [d[1], d[2], d[3], n[0]];
                [0, 1, 2, 3].map(|i| {
                    let sigma = self.schedule_sigma(next[i], &[7, 18], 3);
                    self.builder.ins().iadd(sigma, d[i])
                })
            }
        };
        self.put_lanes(rd, types::I32, &result);
    }

    fn sha512(&mut self, op: Opcode, rd: u16, rn: u16, rm: Option<u16>) {
        let [d, n] = [rd, rn].map(|reg| self.quads(reg));
        let m = rm.map(|reg| self.quads(reg));
        let result = match (op, m) {
            (SHA512H, Some(m)) => {
                let sigma = self.sigma(m[1], &[14, 18, 41]);
                let mix = self.choose(m[1], n[0], n[1]);
                let hi = self.sum(&[sigma, mix, d[1]]);
                let e = self.builder.ins().iadd(hi, m[0]);
                let sigma = self.sigma(e, &[14, 18, 41]);
                let mix = self.choose(e, m[1], n[0]);
                [self.sum(&[sigma, mix, d[0]]), hi]
            }
            (SHA512H2, Some(m)) => {
                let sigma = self.sigma(m[0], &[28, 34, 39]);
                let mix = self.majority(n[0], m[1], m[0]);
                let hi = self.sum(&[sigma, mix, d[1]]);
                let sigma = self.sigma(hi, &[28, 34, 39]);
                let mix = self.majority(hi, m[0], m[1]);
                [self.sum(&[sigma, mix, d[0]]), hi]
            }
            (SHA512SU1, Some(m)) => [0, 1].map(|i| {
                let sigma = self.schedule_sigma(n[i], &[19, 61], 6);
                self.sum(&[sigma, d[i], m[i]])
            }),
            _ => {
                let next = [d[1], n[0]];
                [0, 1].map(|i| {
                    let sigma = self.schedule_sigma(next[i], &[1, 8], 7);
                    self.builder.ins().iadd(sigma, d[i])
                })
            }
        };
        self.put_lanes(rd, types::I64, &result);
    }

    fn sha3_logic(
        &mut self,
        op: Opcode,
        rd: u16,
        n: u16,
        m: u16,
        last: Operand,
    ) -> crate::Result<()> {
        let [n, m] = [n, m].map(|reg| self.quads(reg));
        let result = match (op, last) {
            (EOR3, SIMDRegisterElements(_, a, _)) => {
                let a = self.quads(a);
                [0, 1].map(|i| self.xor_all(&[n[i], m[i], a[i]]))
            }
            (BCAX, SIMDRegisterElements(_, a, _)) => {
                let a = self.quads(a);
                [0, 1].map(|i| {
                    let cleared = self.builder.ins().band_not(m[i], a[i]);
                    self.builder.ins().bxor(n[i], cleared)
                })
            }
            (XAR, amount) => {
                let amount = super::integer::shift_count(amount)?;
                [0, 1].map(|i| {
                    let mixed = self.builder.ins().bxor(n[i], m[i]);
                    self.builder.ins().rotr_imm_u(mixed, amount)
                })
            }
            _ => [0, 1].map(|i| {
                let rotated = self.builder.ins().rotl_imm_u(m[i], 1);
                self.builder.ins().bxor(n[i], rotated)
            }),
        };
        self.put_lanes(rd, types::I64, &result);
        Ok(())
    }

    pub(super) fn simd_crypto(&mut self, instr: &A64Instr) -> crate::Result<()> {
        let op = instr.inst.opcode;
        let register = |operand| match operand {
            SIMDRegister(_, reg) | SIMDRegisterElements(_, reg, _) => Some(reg),
            _ => None,
        };
        let [dst, a, b, c] = instr.inst.operands;
        let (Some(rd), Some(rn)) = (register(dst), register(a)) else {
            return Err(unsupported(op));
        };
        match (op, register(b)) {
            (AESE | AESD | AESMC | AESIMC, _) => self.aes_operation(op, rd, rn),
            (PMULL | PMULL2, Some(rm)) => {
                let half = u8::from(op == PMULL2);
                let [x, y] = [rn, rm].map(|reg| self.lane(reg, types::I64, half));
                let (lo, hi) = self.clmul_kernel(x, y);
                self.put_lanes(rd, types::I64, &[lo, hi]);
            }
            (EOR3 | BCAX | RAX1 | XAR, Some(rm)) => self.sha3_logic(op, rd, rn, rm, c)?,
            (SHA1C | SHA1P | SHA1M | SHA1H | SHA1SU0 | SHA1SU1, rm) => self.sha1(op, rd, rn, rm),
            (SHA256H | SHA256H2 | SHA256SU0 | SHA256SU1, rm) => self.sha256(op, rd, rn, rm),
            (SHA512H | SHA512H2 | SHA512SU0 | SHA512SU1, rm) => self.sha512(op, rd, rn, rm),
            _ => return Err(unsupported(op)),
        }
        Ok(())
    }
}
