package wgsl

// PackHalfWGSL defines packHalf(v) -> u32: two f32 packed as binary16 (v.x in the low half), each rounded to nearest with ties to even,
// gradual underflow, and ±Inf from 65520 up. The builtin pack2x16float leaves the rounding to the driver, and an adapter that truncates
// doubles the largest error and pulls every value toward zero; integer arithmetic gives the same bits on every adapter.
const PackHalfWGSL = `
fn halfBits(f: f32) -> u32 {
    let b = bitcast<u32>(f);
    let sign = (b >> 16u) & 0x8000u;
    let a = b & 0x7fffffffu;
    if (a >= 0x47800000u) { return sign | select(0x7c00u, 0x7e00u, a > 0x7f800000u); } // 2^16 and up, Inf; NaN
    if (a <= 0x33000000u) { return sign; } // up to 2^-25, half the smallest subnormal
    var m = a - 0x38000000u; // rebias the exponent from 127 to 15
    var drop = 13u;
    if (a < 0x38800000u) { // under 2^-14: a subnormal, whose significand carries its leading 1
        m = (a & 0x7fffffu) | 0x800000u;
        drop = 126u - (a >> 23u);
    }
    let q = m >> drop;
    let rem = m & ((1u << drop) - 1u);
    let tie = 1u << (drop - 1u);
    return sign | (q + select(0u, 1u, rem > tie || (rem == tie && (q & 1u) == 1u))); // a carry moves into the exponent, up to Inf
}
fn packHalf(v: vec2<f32>) -> u32 { return halfBits(v.x) | (halfBits(v.y) << 16u); }
`
