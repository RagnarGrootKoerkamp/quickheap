//! Sorting of the small (at most 16 keys) lowest layer, decreasing.
//!
//! The default is `sort_unstable` (a branchy insertion sort for small slices).
//! With AVX-512 the layer is sorted inside registers by a bitonic network:
//! one zmm for 16 x 32-bit keys, two for 16 x 64-bit keys. Loads and stores are
//! masked and the unused lanes hold `MIN`, which sorts to the tail, so no
//! out-of-bounds memory is touched and there are no data-dependent branches.

use std::arch::x86_64::*;

/// Bitonic network on 16 lanes, producing a decreasing order.
/// Stage `(k, j)`: lane `i` meets lane `i ^ j`; it keeps the max iff
/// `(i & j == 0) == (i & k == 0)`.
const STAGES: [(usize, usize); 10] = [
    (2, 1),
    (4, 2),
    (4, 1),
    (8, 4),
    (8, 2),
    (8, 1),
    (16, 8),
    (16, 4),
    (16, 2),
    (16, 1),
];

/// Bitmask of the lanes `base..base + lanes` that keep the max in stage `s`.
const fn max_mask(s: usize, base: usize, lanes: usize) -> u16 {
    let (k, j) = STAGES[s];
    let mut m = 0u16;
    let mut l = 0;
    while l < lanes {
        let i = base + l;
        if ((i & j) == 0) == ((i & k) == 0) {
            m |= 1 << l;
        }
        l += 1;
    }
    m
}

/// Permutation indices `l ^ j` for `lanes` lanes in stage `s` (only for `j < lanes`).
const fn xor_idx<const N: usize>(s: usize) -> [u32; N] {
    let j = STAGES[s].1;
    let mut a = [0u32; N];
    let mut l = 0;
    while l < N {
        a[l] = ((l ^ j) % N) as u32;
        l += 1;
    }
    a
}

/// Layers shorter than this use the scalar sort.
const SIMD_MIN: usize = 4;

const IDX32: [[u32; 16]; 10] = {
    let mut t = [[0; 16]; 10];
    let mut s = 0;
    while s < 10 {
        t[s] = xor_idx::<16>(s);
        s += 1;
    }
    t
};

const MASK32: [u16; 10] = {
    let mut t = [0; 10];
    let mut s = 0;
    while s < 10 {
        t[s] = max_mask(s, 0, 16);
        s += 1;
    }
    t
};

const IDX64: [[u64; 8]; 10] = {
    let mut t = [[0; 8]; 10];
    let mut s = 0;
    while s < 10 {
        let a = xor_idx::<8>(s);
        let mut l = 0;
        while l < 8 {
            t[s][l] = a[l] as u64;
            l += 1;
        }
        s += 1;
    }
    t
};

/// (mask for lanes 0..8, mask for lanes 8..16) per stage.
const MASK64: [(u8, u8); 10] = {
    let mut t = [(0, 0); 10];
    let mut s = 0;
    while s < 10 {
        t[s] = (max_mask(s, 0, 8) as u8, max_mask(s, 8, 8) as u8);
        s += 1;
    }
    t
};

macro_rules! sort32 {
    ($name:ident, $t:ty, $max:ident, $min:ident, $cmplt_mask:ident) => {
        #[inline(always)]
        fn $name(v: &mut [$t]) {
            let n = v.len();
            if n < SIMD_MIN || n > 16 {
                v.sort_unstable_by(|a, b| b.cmp(a));
                return;
            }
            unsafe {
                let m = ((1u32 << n) - 1) as u16;
                let pad = _mm512_set1_epi32(<$t>::MIN as i32);
                let mut x = _mm512_mask_loadu_epi32(pad, m, v.as_ptr() as *const i32);
                // Already-decreasing layers (common with many duplicate keys) skip the network
                // and store. Unused tail lanes hold `MIN`, so `x[i] < x[i + 1]` is false there.
                let next = _mm512_alignr_epi32(pad, x, 1);
                if $cmplt_mask(x, next) == 0 {
                    return;
                }
                for s in 0..10 {
                    let idx = _mm512_loadu_si512(IDX32[s].as_ptr() as *const _);
                    let p = _mm512_permutexvar_epi32(idx, x);
                    x = _mm512_mask_blend_epi32(MASK32[s], $min(x, p), $max(x, p));
                }
                _mm512_mask_storeu_epi32(v.as_mut_ptr() as *mut i32, m, x);
            }
        }
    };
}
sort32!(
    sort_u32,
    u32,
    _mm512_max_epu32,
    _mm512_min_epu32,
    _mm512_cmplt_epu32_mask
);
sort32!(
    sort_i32,
    i32,
    _mm512_max_epi32,
    _mm512_min_epi32,
    _mm512_cmplt_epi32_mask
);

macro_rules! sort64 {
    ($name:ident, $t:ty, $max:ident, $min:ident, $cmplt_mask:ident) => {
        #[inline(always)]
        fn $name(v: &mut [$t]) {
            let n = v.len();
            if n < SIMD_MIN || n > 16 {
                v.sort_unstable_by(|a, b| b.cmp(a));
                return;
            }
            unsafe {
                let m = ((1u32 << n) - 1) as u16;
                let pad = _mm512_set1_epi64(<$t>::MIN as i64);
                let p0 = v.as_ptr() as *const i64;
                let mut a = _mm512_mask_loadu_epi64(pad, m as u8, p0);
                if n <= 8 {
                    let next = _mm512_alignr_epi64(pad, a, 1);
                    if $cmplt_mask(a, next) == 0 {
                        return;
                    }
                    // The first 6 stages sort lanes 0..8 decreasing on their own.
                    for s in 0..6 {
                        let idx = _mm512_loadu_si512(IDX64[s].as_ptr() as *const _);
                        let p = _mm512_permutexvar_epi64(idx, a);
                        a = _mm512_mask_blend_epi64(MASK64[s].0, $min(a, p), $max(a, p));
                    }
                    _mm512_mask_storeu_epi64(v.as_mut_ptr() as *mut i64, m as u8, a);
                    return;
                }
                let mut b = _mm512_mask_loadu_epi64(pad, (m >> 8) as u8, p0.add(8));
                let next_a = _mm512_alignr_epi64(b, a, 1);
                let next_b = _mm512_alignr_epi64(pad, b, 1);
                if ($cmplt_mask(a, next_a) | $cmplt_mask(b, next_b)) == 0 {
                    return;
                }
                for s in 0..10 {
                    if STAGES[s].1 == 8 {
                        // Cross-register stage: lanes 0..8 keep the max.
                        let (hi, lo) = ($max(a, b), $min(a, b));
                        a = hi;
                        b = lo;
                        continue;
                    }
                    let idx = _mm512_loadu_si512(IDX64[s].as_ptr() as *const _);
                    let pa = _mm512_permutexvar_epi64(idx, a);
                    let pb = _mm512_permutexvar_epi64(idx, b);
                    a = _mm512_mask_blend_epi64(MASK64[s].0, $min(a, pa), $max(a, pa));
                    b = _mm512_mask_blend_epi64(MASK64[s].1, $min(b, pb), $max(b, pb));
                }
                let q0 = v.as_mut_ptr() as *mut i64;
                _mm512_mask_storeu_epi64(q0, m as u8, a);
                _mm512_mask_storeu_epi64(q0.add(8), (m >> 8) as u8, b);
            }
        }
    };
}
sort64!(
    sort_u64,
    u64,
    _mm512_max_epu64,
    _mm512_min_epu64,
    _mm512_cmplt_epu64_mask
);
sort64!(
    sort_i64,
    i64,
    _mm512_max_epi64,
    _mm512_min_epi64,
    _mm512_cmplt_epi64_mask
);

pub(crate) trait Avx512SmallSort: Sized {
    fn sort(v: &mut [Self]);
}

macro_rules! small_sort_impl {
    ($($t:ty => $f:ident),*) => {$(
        impl Avx512SmallSort for $t {
            #[inline(always)]
            fn sort(v: &mut [$t]) {
                $f(v)
            }
        }
    )*};
}
small_sort_impl!(u32 => sort_u32, i32 => sort_i32, u64 => sort_u64, i64 => sort_i64);
