//! Sorting of the small (at most 16 keys) lowest layer, decreasing.
//!
//! One bitonic network on 16 keys, written once over [`NetVec`], which is
//! implemented for the `wide` register types that the backends use as
//! `SimdElem::Simd`. The keys live in `16 / W` registers: 1-2 zmm (AVX-512),
//! 2-4 ymm (AVX2) or 4-8 q (NEON).
//!
//! Stage `(k, j)` pairs lane `i` with lane `i ^ j`; lane `i` keeps the max iff
//! `(i & j == 0) == (i & k == 0)`. For `j < W` that is permute + min/max + blend
//! inside every register; for `j >= W` it is a plain min/max of two registers.
//! Unused lanes hold `MIN`, which sorts to the tail, and an already-decreasing
//! layer skips the network.

#[doc(hidden)]
pub trait NetVec: Copy {
    type T: Copy + Ord;
    const W: usize;
    fn splat_min() -> Self;
    fn min(a: Self, b: Self) -> Self;
    fn max(a: Self, b: Self) -> Self;
    /// Lane `l` is `b[l]` if bit `l` of the (constant) `m` is set, else `a[l]`.
    fn blend(m: u32, a: Self, b: Self) -> Self;
    /// Whether `a[l] < a[l + 1]` for some `l`, where `a[W]` is `next[0]`.
    fn unsorted(a: Self, next: Self) -> bool;
    /// Lane `l` gets lane `l ^ J` (`J < W`).
    fn xor_perm<const J: usize>(self) -> Self;
    /// Keys `off..off + W` of the `n` keys at `p` (`4 <= n <= 16`), `MIN` past `n`.
    unsafe fn load(p: *const Self::T, off: usize, n: usize) -> Self;
    /// Store `cur` (keys `off..off + W`); `prev` holds keys `off - W..off`.
    unsafe fn store(prev: Self, cur: Self, p: *mut Self::T, off: usize, n: usize);
}

#[inline(always)]
fn stage<V: NetVec, const K: usize, const J: usize>(x: &mut [V; 9], regs: usize) {
    for r in 0..regs {
        if J >= V::W {
            let s = r | (J / V::W);
            if s != r {
                let (hi, lo) = (V::max(x[r], x[s]), V::min(x[r], x[s]));
                (x[r], x[s]) = if (r * V::W) & K == 0 {
                    (hi, lo)
                } else {
                    (lo, hi)
                };
            }
        } else {
            // Lanes `i = r * W + l` that keep the max.
            let mask = (0..V::W).fold(0, |m, l| {
                let i = r * V::W + l;
                m | (((((i & J) == 0) == ((i & K) == 0)) as u32) << l)
            });
            let p = x[r].xor_perm::<J>();
            x[r] = V::blend(mask, V::min(x[r], p), V::max(x[r], p));
        }
    }
}

/// Sort the `n` keys at `p` decreasing in `regs` registers (`regs * W` is 8 or 16).
#[inline(always)]
unsafe fn sort_regs<V: NetVec>(p: *mut V::T, n: usize, regs: usize) {
    let mut x = [V::splat_min(); 9];
    let mut unsorted = false;
    for (r, x) in x.iter_mut().enumerate().take(regs) {
        *x = unsafe { V::load(p, r * V::W, n) };
    }
    for r in 0..regs {
        unsorted |= V::unsorted(x[r], x[r + 1]);
    }
    if !unsorted {
        return;
    }
    stage::<V, 2, 1>(&mut x, regs);
    stage::<V, 4, 2>(&mut x, regs);
    stage::<V, 4, 1>(&mut x, regs);
    stage::<V, 8, 4>(&mut x, regs);
    stage::<V, 8, 2>(&mut x, regs);
    stage::<V, 8, 1>(&mut x, regs);
    if regs * V::W == 16 {
        stage::<V, 16, 8>(&mut x, regs);
        stage::<V, 16, 4>(&mut x, regs);
        stage::<V, 16, 2>(&mut x, regs);
        stage::<V, 16, 1>(&mut x, regs);
    }
    for r in 0..regs {
        unsafe { V::store(x[r.saturating_sub(1)], x[r], p, r * V::W, n) };
    }
}

/// Sort `v` decreasing. Fewer than 4 or more than 16 keys use `sort_unstable`.
#[inline(always)]
pub fn sort<V: NetVec>(v: &mut [V::T]) {
    let (n, p) = (v.len(), v.as_mut_ptr());
    if !(4..=16).contains(&n) {
        v.sort_unstable_by(|a, b| b.cmp(a));
    } else if V::W < 16 && n <= 8 {
        // With 2+ registers, 8 keys only need half of them and the first 6 stages.
        unsafe { sort_regs::<V>(p, n, 8 / V::W) }
    } else {
        unsafe { sort_regs::<V>(p, n, 16 / V::W) }
    }
}

/// Reinterpret a register as another type of the same size (`wide` types and
/// raw intrinsic registers, for which every bit pattern is valid).
#[inline(always)]
fn cast<A: Copy, B: Copy>(a: A) -> B {
    const { assert!(size_of::<A>() == size_of::<B>()) };
    unsafe { std::mem::transmute_copy(&a) }
}

/// How many of the keys `off..off + w` are among the `n` keys.
#[inline(always)]
fn cnt(off: usize, n: usize, w: usize) -> usize {
    n.saturating_sub(off).min(w)
}

/// [`NetVec`] for `wide` types: compare/select come from `wide`, and the
/// raw-register module `$m` supplies the permutes and the masked load/store
/// (`e` is the key size in bytes; offsets and counts are in keys).
///
/// AVX-512 compares and min/max all key types natively, so 512-bit registers
/// hold the keys as they are. Narrower registers only compare signed: there,
/// keys are held as signed lanes (`$s`), with the sign bit of unsigned keys
/// flipped on load and back on store. Where `wide`'s min/max is not one
/// instruction (64-bit lanes), `min` and `max` are written to share one compare.
macro_rules! netvec {
    ($m:ident: $($v:ident = $t:ty as $s:ident),*) => {$(
        impl NetVec for wide::$v {
            type T = $t;
            const W: usize = size_of::<Self>() / size_of::<$t>();
            #[inline(always)]
            fn splat_min() -> Self {
                Self::splat(<$t>::MIN ^ flip!($t))
            }
            #[inline(always)]
            fn min(a: Self, b: Self) -> Self {
                let (a, b): (wide::$s, wide::$s) = (cast(a), cast(b));
                cast(if native_min_max!($t) { a.min(b) } else { a.simd_gt(b).select(b, a) })
            }
            #[inline(always)]
            fn max(a: Self, b: Self) -> Self {
                let (a, b): (wide::$s, wide::$s) = (cast(a), cast(b));
                cast(if native_min_max!($t) { a.max(b) } else { a.simd_gt(b).select(a, b) })
            }
            #[inline(always)]
            fn blend(m: u32, a: Self, b: Self) -> Self {
                let mask = Self::new(std::array::from_fn(|l| if (m >> l) & 1 == 1 { !0 } else { 0 }));
                mask.select(b, a)
            }
            #[inline(always)]
            fn unsorted(a: Self, next: Self) -> bool {
                let shifted: wide::$s = cast(unsafe { $m::shr(cast(a), cast(next), size_of::<$t>()) });
                cast::<_, wide::$s>(a).simd_lt(shifted).any()
            }
            #[inline(always)]
            fn xor_perm<const J: usize>(self) -> Self {
                cast(unsafe { $m::perm(cast(self), J * size_of::<$t>()) })
            }
            #[inline(always)]
            unsafe fn load(p: *const $t, off: usize, n: usize) -> Self {
                let pad = cast(Self::splat(<$t>::MIN));
                let x: Self = cast(unsafe { $m::load(p as *const u8, off, n, pad, size_of::<$t>()) });
                x ^ Self::splat(flip!($t))
            }
            #[inline(always)]
            unsafe fn store(prev: Self, cur: Self, p: *mut $t, off: usize, n: usize) {
                let f = Self::splat(flip!($t));
                unsafe { $m::store(p as *mut u8, off, n, cast(prev ^ f), cast(cur ^ f), size_of::<$t>()) }
            }
        }
    )*};
}

/// Whether `wide`'s min/max for these lanes is a single instruction.
macro_rules! native_min_max {
    ($t:ty) => {
        size_of::<$t>() == 4 || size_of::<Self>() == 64
    };
}

/// The sign bit for unsigned keys in registers narrower than 512 bits, else 0.
macro_rules! flip {
    ($t:ty) => {
        if <$t>::MIN == 0 && size_of::<Self>() < 64 {
            1 << (8 * size_of::<$t>() - 1)
        } else {
            0
        }
    };
}

/// AVX-512: masked load/store with a lane bitmask.
#[cfg(target_feature = "avx512f")]
#[rustfmt::skip]
mod z512 {
    use std::arch::x86_64::*;
    pub type R = __m512i;
    /// Swap adjacent groups of `bytes` bytes.
    #[inline(always)]
    pub unsafe fn perm(a: R, bytes: usize) -> R {
        unsafe { match bytes {
            4 => _mm512_shuffle_epi32::<0xB1>(a),
            8 => _mm512_shuffle_epi32::<0x4E>(a),
            16 => _mm512_shuffle_i64x2::<0xB1>(a, a),
            _ => _mm512_shuffle_i64x2::<0x4E>(a, a),
        } }
    }
    /// Keys `1..=W` of `a ++ next`.
    #[inline(always)]
    pub unsafe fn shr(a: R, next: R, e: usize) -> R {
        unsafe { if e == 4 { _mm512_alignr_epi32::<1>(next, a) } else { _mm512_alignr_epi64::<1>(next, a) } }
    }
    #[inline(always)]
    pub unsafe fn load(p: *const u8, off: usize, n: usize, pad: R, e: usize) -> R {
        let (k, p) = ((1u32 << super::cnt(off, n, 64 / e)) - 1, unsafe { p.add(off * e) });
        unsafe { if e == 4 { _mm512_mask_loadu_epi32(pad, k as u16, p as _) } else { _mm512_mask_loadu_epi64(pad, k as u8, p as _) } }
    }
    #[inline(always)]
    pub unsafe fn store(p: *mut u8, off: usize, n: usize, _: R, v: R, e: usize) {
        let (k, p) = ((1u32 << super::cnt(off, n, 64 / e)) - 1, unsafe { p.add(off * e) });
        unsafe { if e == 4 { _mm512_mask_storeu_epi32(p as _, k as u16, v) } else { _mm512_mask_storeu_epi64(p as _, k as u8, v) } }
    }
}
#[cfg(target_feature = "avx512f")]
netvec!(z512: u32x16 = u32 as u32x16, i32x16 = i32 as i32x16, u64x8 = u64 as u64x8, i64x8 = i64 as i64x8);

/// AVX2: `maskload`/`maskstore` with a lane mask; `MIN` is blended in.
#[cfg(target_feature = "avx2")]
#[rustfmt::skip]
mod y256 {
    use std::arch::x86_64::*;
    pub type R = __m256i;
    /// Swap adjacent groups of `bytes` bytes.
    #[inline(always)]
    pub unsafe fn perm(a: R, bytes: usize) -> R {
        unsafe { match bytes {
            4 => _mm256_shuffle_epi32::<0xB1>(a),
            8 => _mm256_shuffle_epi32::<0x4E>(a),
            _ => _mm256_permute2x128_si256::<0x01>(a, a),
        } }
    }
    /// Keys `1..=W` of `a ++ next`.
    #[inline(always)]
    pub unsafe fn shr(a: R, next: R, e: usize) -> R {
        unsafe {
            let t = _mm256_permute2x128_si256::<0x21>(a, next);
            if e == 4 { _mm256_alignr_epi8::<4>(t, a) } else { _mm256_alignr_epi8::<8>(t, a) }
        }
    }
    /// All-ones lanes for the keys `off..off + W` that are among the `n` keys.
    #[inline(always)]
    unsafe fn mask(off: usize, n: usize, e: usize) -> R {
        let c = super::cnt(off, n, 32 / e);
        unsafe { if e == 4 {
            _mm256_cmpgt_epi32(_mm256_set1_epi32(c as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7))
        } else {
            _mm256_cmpgt_epi64(_mm256_set1_epi64x(c as i64), _mm256_setr_epi64x(0, 1, 2, 3))
        } }
    }
    #[inline(always)]
    pub unsafe fn load(p: *const u8, off: usize, n: usize, pad: R, e: usize) -> R {
        let (m, p) = (unsafe { mask(off, n, e) }, unsafe { p.add(off * e) });
        unsafe { _mm256_blendv_epi8(pad, if e == 4 { _mm256_maskload_epi32(p as _, m) } else { _mm256_maskload_epi64(p as _, m) }, m) }
    }
    #[inline(always)]
    pub unsafe fn store(p: *mut u8, off: usize, n: usize, _: R, v: R, e: usize) {
        let (m, p) = (unsafe { mask(off, n, e) }, unsafe { p.add(off * e) });
        unsafe { if e == 4 { _mm256_maskstore_epi32(p as _, m, v) } else { _mm256_maskstore_epi64(p as _, m, v) } }
    }
}
#[cfg(target_feature = "avx2")]
netvec!(y256: u32x8 = u32 as i32x8, i32x8 = i32 as i32x8, u64x4 = u64 as i64x4, i64x4 = i64 as i64x4);

/// NEON has no masked load/store. Since `n >= 4 >= W`, a full register ending
/// at the last key is in bounds: a partial register is loaded from there and
/// shifted into place with `tbx` (other lanes keep `MIN`), and stored back as
/// one overlapping full store of the last `W` keys, built with `tbl2`.
#[cfg(target_arch = "aarch64")]
#[rustfmt::skip]
mod neon {
    use std::arch::aarch64::*;
    pub type R = uint8x16_t;
    const IOTA: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    /// Swap adjacent groups of `bytes` bytes.
    #[inline(always)]
    pub unsafe fn perm(a: R, bytes: usize) -> R {
        unsafe { if bytes == 4 { vreinterpretq_u8_u32(vrev64q_u32(vreinterpretq_u32_u8(a))) } else { vextq_u8::<8>(a, a) } }
    }
    /// Keys `1..=W` of `a ++ next`.
    #[inline(always)]
    pub unsafe fn shr(a: R, next: R, e: usize) -> R {
        unsafe { if e == 4 { vextq_u8::<4>(a, next) } else { vextq_u8::<8>(a, next) } }
    }
    #[inline(always)]
    pub unsafe fn load(p: *const u8, off: usize, n: usize, pad: R, e: usize) -> R {
        let c = super::cnt(off, n, 16 / e);
        unsafe {
            let q = vld1q_u8(p.add(off.min(n - 16 / e) * e));
            // Byte `b < c * e` comes from byte `b + 16 - c * e`; the rest get 0xFF (keep `pad`).
            let iota = vld1q_u8(IOTA.as_ptr());
            let idx = vorrq_u8(vaddq_u8(iota, vdupq_n_u8((16 - c * e) as u8)), vcgeq_u8(iota, vdupq_n_u8((c * e) as u8)));
            vqtbx1q_u8(pad, q, idx)
        }
    }
    #[inline(always)]
    pub unsafe fn store(p: *mut u8, off: usize, n: usize, prev: R, cur: R, e: usize) {
        let c = super::cnt(off, n, 16 / e);
        unsafe {
            if c * e == 16 {
                vst1q_u8(p.add(off * e), cur);
            } else if c > 0 {
                // The last `W` keys are bytes `c * e..c * e + 16` of `prev ++ cur`.
                let idx = vaddq_u8(vld1q_u8(IOTA.as_ptr()), vdupq_n_u8((c * e) as u8));
                vst1q_u8(p.add((n - 16 / e) * e), vqtbl2q_u8(uint8x16x2_t(prev, cur), idx));
            }
        }
    }
}
#[cfg(target_arch = "aarch64")]
netvec!(neon: u32x4 = u32 as i32x4, i32x4 = i32 as i32x4, u64x2 = u64 as i64x2, i64x2 = i64 as i64x2);
