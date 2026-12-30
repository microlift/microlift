//! Masks for constant permutations of 128-bit vectors.

/// Index of the first byte of a shuffle's second operand.
const SECOND_OPERAND: u32 = 16;

/// Build a 16-byte shuffle mask from a lane-level selector: `pick(j)` is the source lane (across
/// both operands) of result lane `j`, `bits` the lane width.
pub(crate) fn lane_shuffle_mask(bits: u32, mut pick: impl FnMut(u32) -> u32) -> [u8; 16] {
    let stride = bits / 8;
    let lanes = 128 / bits;
    let mut mask = [0u8; 16];
    for out in 0..lanes {
        let src = pick(out);
        // An index past the first operand's lanes addresses the second, whose bytes start at 16.
        let base = if src >= lanes {
            SECOND_OPERAND + (src - lanes) * stride
        } else {
            src * stride
        };
        for k in 0..stride {
            mask[(out * stride + k) as usize] = (base + k) as u8;
        }
    }
    mask
}
