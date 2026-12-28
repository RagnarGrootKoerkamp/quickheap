//! Sort a final layer of at most 16 keys into decreasing order.
//!
//! Up to 8 keys use insertion sort. 9..=16 keys run a 16-slot bitonic network:
//! on two AVX2 registers for 32-bit keys, and as straight-line compare-exchanges
//! otherwise. Unused slots hold the type's minimum, which sorts last, so the
//! first `n` slots come out as the sorted layer.

use crate::ElemT;

/// Sorts `layer` (at most 16 keys) into decreasing order.
#[inline(never)]
pub(crate) fn sort_final_descending<T: ElemT>(layer: &mut [T]) {
    let n = layer.len();
    debug_assert!(n <= 16);
    if n <= 8 {
        for i in 1..n {
            let t = layer[i];
            let mut pos = i;
            while pos != 0 && layer[pos - 1] < t {
                layer[pos] = layer[pos - 1];
                pos -= 1;
            }
            layer[pos] = t;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if size_of::<T>() == 4 {
        // SAFETY: T is a 32-bit primitive integer, so i32 has its layout, and n is 9..=16.
        unsafe {
            let p = layer.as_mut_ptr().cast::<i32>();
            if T::min_value() == T::zero() {
                avx2::sort16::<false>(p, n);
            } else {
                avx2::sort16::<true>(p, n);
            }
        }
        return;
    }
    let mut v = [T::min_value(); 16];
    v[..n].copy_from_slice(layer);
    network(&mut v);
    layer.copy_from_slice(&v[..n]);
}

/// One bitonic stage: slot i pairs with i ^ D, and the pair sorts high-first
/// when i & W == 0. Constant W and D let the compiler unroll the loop.
#[inline(always)]
fn stage<T: Copy + Ord, const W: usize, const D: usize>(v: &mut [T; 16]) {
    for i in 0..16 {
        let j = i ^ D;
        if j > i {
            let (hi, lo) = (v[i].max(v[j]), v[i].min(v[j]));
            let up = i & W == 0;
            v[i] = if up { hi } else { lo };
            v[j] = if up { lo } else { hi };
        }
    }
}

#[inline(always)]
fn network<T: Copy + Ord>(v: &mut [T; 16]) {
    stage::<T, 2, 1>(v);
    stage::<T, 4, 2>(v);
    stage::<T, 4, 1>(v);
    stage::<T, 8, 4>(v);
    stage::<T, 8, 2>(v);
    stage::<T, 8, 1>(v);
    stage::<T, 16, 8>(v);
    stage::<T, 16, 4>(v);
    stage::<T, 16, 2>(v);
    stage::<T, 16, 1>(v);
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2 {
    use std::arch::x86_64::*;

    /// Lanes of register `r` that keep the max in stage (w, d).
    const fn keep_max(r: usize, w: usize, d: usize) -> [i32; 8] {
        let mut m = [0; 8];
        let mut l = 0;
        while l < 8 {
            let i = r * 8 + l;
            if ((i & d) == 0) == ((i & w) == 0) {
                m[l] = -1;
            }
            l += 1;
        }
        m
    }

    #[inline(always)]
    unsafe fn min<const SIGNED: bool>(a: __m256i, b: __m256i) -> __m256i {
        unsafe {
            if SIGNED {
                _mm256_min_epi32(a, b)
            } else {
                _mm256_min_epu32(a, b)
            }
        }
    }

    #[inline(always)]
    unsafe fn max<const SIGNED: bool>(a: __m256i, b: __m256i) -> __m256i {
        unsafe {
            if SIGNED {
                _mm256_max_epi32(a, b)
            } else {
                _mm256_max_epu32(a, b)
            }
        }
    }

    #[inline(always)]
    unsafe fn stage<const W: usize, const D: usize, const SIGNED: bool>(
        a: &mut __m256i,
        b: &mut __m256i,
    ) {
        unsafe {
            let (pa, pb) = match D {
                8 => (*b, *a),
                1 => (
                    _mm256_shuffle_epi32::<0xB1>(*a),
                    _mm256_shuffle_epi32::<0xB1>(*b),
                ),
                2 => (
                    _mm256_shuffle_epi32::<0x4E>(*a),
                    _mm256_shuffle_epi32::<0x4E>(*b),
                ),
                _ => (
                    _mm256_permute2x128_si256::<0x01>(*a, *a),
                    _mm256_permute2x128_si256::<0x01>(*b, *b),
                ),
            };
            let ka = const { keep_max(0, W, D) };
            let kb = const { keep_max(1, W, D) };
            let ka = _mm256_loadu_si256(ka.as_ptr().cast());
            let kb = _mm256_loadu_si256(kb.as_ptr().cast());
            *a = _mm256_blendv_epi8(min::<SIGNED>(*a, pa), max::<SIGNED>(*a, pa), ka);
            *b = _mm256_blendv_epi8(min::<SIGNED>(*b, pb), max::<SIGNED>(*b, pb), kb);
        }
    }

    /// Sorts `n` (9..=16) 32-bit keys at `p` into decreasing order. Masked loads
    /// and stores touch only p[0..n).
    #[inline(always)]
    pub(super) unsafe fn sort16<const SIGNED: bool>(p: *mut i32, n: usize) {
        unsafe {
            let count = _mm256_set1_epi32(n as i32);
            let ma = _mm256_cmpgt_epi32(count, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            let mb = _mm256_cmpgt_epi32(count, _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15));
            let low = _mm256_set1_epi32(if SIGNED { i32::MIN } else { 0 });
            let mut a = _mm256_blendv_epi8(low, _mm256_maskload_epi32(p, ma), ma);
            let mut b = _mm256_blendv_epi8(low, _mm256_maskload_epi32(p.add(8), mb), mb);
            stage::<2, 1, SIGNED>(&mut a, &mut b);
            stage::<4, 2, SIGNED>(&mut a, &mut b);
            stage::<4, 1, SIGNED>(&mut a, &mut b);
            stage::<8, 4, SIGNED>(&mut a, &mut b);
            stage::<8, 2, SIGNED>(&mut a, &mut b);
            stage::<8, 1, SIGNED>(&mut a, &mut b);
            stage::<16, 8, SIGNED>(&mut a, &mut b);
            stage::<16, 4, SIGNED>(&mut a, &mut b);
            stage::<16, 2, SIGNED>(&mut a, &mut b);
            stage::<16, 1, SIGNED>(&mut a, &mut b);
            _mm256_maskstore_epi32(p, ma, a);
            _mm256_maskstore_epi32(p.add(8), mb, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::sort_final_descending;

    fn check<T: crate::ElemT + std::fmt::Debug>(keys: &[T]) {
        for n in 0..=keys.len().min(16) {
            let mut got = keys[..n].to_vec();
            sort_final_descending(&mut got);
            let mut want = keys[..n].to_vec();
            want.sort_unstable_by(|a, b| b.cmp(a));
            assert_eq!(got, want, "n = {n}");
        }
    }

    #[test]
    fn sorts_every_length_and_extreme_keys() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..200 {
            let r: Vec<u64> = (0..16).map(|_| next()).collect();
            check(&r.iter().map(|&k| k as i32).collect::<Vec<_>>());
            check(&r.iter().map(|&k| k as u32).collect::<Vec<_>>());
            check(&r.iter().map(|&k| k as i64).collect::<Vec<_>>());
            check(&r);
            // Small ranges give duplicates.
            check(&r.iter().map(|&k| (k % 5) as i32).collect::<Vec<_>>());
        }
        check(&[
            i32::MIN,
            i32::MAX,
            0,
            -1,
            1,
            i32::MIN,
            i32::MAX,
            7,
            7,
            -7,
            3,
            2,
            1,
            0,
            -9,
            5,
        ]);
        check(&[
            0,
            u32::MAX,
            1,
            u32::MAX - 1,
            0,
            9,
            8,
            7,
            6,
            5,
            4,
            3,
            2,
            1,
            0,
            u32::MAX,
        ]);
        check(&[
            i64::MIN,
            i64::MAX,
            0,
            -1,
            1,
            i64::MIN,
            4,
            3,
            2,
            1,
            0,
            -1,
            -2,
            -3,
            -4,
            9,
        ]);
        check(&[
            0,
            u64::MAX,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            u64::MAX,
            0,
        ]);
    }
}
