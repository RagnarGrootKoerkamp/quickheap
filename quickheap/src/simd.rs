use std::fmt::Debug;
#[cfg(target_feature = "avx2")]
use std::mem::transmute;

/// Marker type selecting the AVX2 (256-bit) SIMD backend.
pub struct Avx2;

/// Marker type selecting the AVX-512 (512-bit) SIMD backend.
///
/// `CS` controls how compressed results are written:
/// - `Avx512<true>` (the default) uses `_mm512_maskz_compress_epi*` followed by `_mm512_storeu_si512`.
/// - `Avx512<false>` uses `_mm512_mask_compressstoreu_epi*`. Not default since it's very slow on Zen4.
///
/// Requires compiling with AVX512F and AVX512BW, e.g. `RUSTFLAGS="-C target-feature=+avx512f,+avx512bw"`.
pub struct Avx512<const CS: bool = true>;

/// Marker type selecting the NEON (128-bit) SIMD backend.
pub struct Neon;

pub const ONLY_PIVOTS_TO_CUR: usize = 0;
pub const ONLY_PIVOTS_TO_NEXT: usize = 1;
pub const SPLIT_PIVOTS_CUR_AND_NEXT: usize = 2;
pub const PIVOTS_LE: usize = 3;
pub const PIVOTS_LT: usize = 4;

pub const ABOVE_GT: usize = 0;
pub const ABOVE_GE: usize = 1;

/// Byte shuffles for `vqtbl1q_u8`: table[keep_mask] moves kept lanes to the front.
#[cfg(target_arch = "aarch64")]
const fn build_neon_shuf<const LANES: usize, const N: usize>() -> [[u8; 16]; N] {
    let bytes = 16 / LANES;
    let mut t = [[0xFFu8; 16]; N];
    let mut m = 0;
    while m < N {
        let mut n = 0;
        let mut lane = 0;
        while lane < LANES {
            if (m >> lane) & 1 == 1 {
                let mut b = 0;
                while b < bytes {
                    t[m][n * bytes + b] = (lane * bytes + b) as u8;
                    b += 1;
                }
                n += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    t
}

#[cfg(target_arch = "aarch64")]
pub(crate) static NEON_SHUF32: [[u8; 16]; 16] = build_neon_shuf::<4, 16>();
#[cfg(target_arch = "aarch64")]
pub(crate) static NEON_SHUF64: [[u8; 16]; 4] = build_neon_shuf::<2, 4>();

/// A SIMD backend strategy for element type `T`.
#[allow(clippy::too_many_arguments)]
pub unsafe trait SimdElem<T>: 'static {
    /// Number of SIMD lanes.
    const L: usize;
    /// Maximum value for `T`.
    const MAX: T;
    /// The SIMD vector type (e.g. `i32x8` or `i64x4`).
    type Simd: Copy + Debug + crate::smallsort::NetVec<T = T>;

    /// Sort a layer of at most 16 keys decreasing, in `Simd` registers.
    #[inline(always)]
    fn sort_small_desc(layer: &mut [T]) {
        crate::smallsort::sort::<Self::Simd>(layer)
    }

    fn splat(v: T) -> Self::Simd;

    /// # Safety
    /// `slice` must have at least `L` elements accessible (may read past `slice.len()`).
    unsafe fn simd_from_slice(slice: &[T]) -> Self::Simd;

    /// # Safety
    /// `ptr` must address at least `L` initialized, readable elements.
    unsafe fn simd_from_ptr(ptr: *const T) -> Self::Simd;

    /// Returns bitmask where bit `i` = `a[i] < b[i]`.
    fn simd_lt_bitmask(a: Self::Simd, b: Self::Simd) -> u64;
    /// Returns a SIMD register `[0, 1, 2, ..., L-1]`.
    fn lane_indices() -> Self::Simd;
    fn from_usize(n: usize) -> T;
    fn wrapping_add_one(t: T) -> T;

    /// Bit i = lane i of `keys` goes to the "small" side (below threshold, with the alternating-lane tie rule).
    fn small_mask<const MODE: usize>(
        keys: Self::Simd,
        threshold: Self::Simd,
        pivot_pos: usize,
    ) -> u64;

    fn small_mask_kv(
        keys: Self::Simd,
        vals: Self::Simd,
        threshold: Self::Simd,
        threshold_val: Self::Simd,
    ) -> u64;

    fn simd_min(a: Self::Simd, b: Self::Simd) -> Self::Simd;
    fn simd_eq_bitmask(a: Self::Simd, b: Self::Simd) -> u64;
    fn reduce_min(a: Self::Simd) -> T;

    /// Partition all `L` lanes of `vals` against `threshold`.
    /// # Safety
    /// `cur_write` and `next_write` must have at least `L` elements of capacity beyond their current write index.
    unsafe fn partition_fast<const MODE: usize>(
        vals: Self::Simd,
        threshold: Self::Simd,
        pivot_pos: usize,
        cur_write: *mut T,
        cur_write_cnt: &mut usize,
        next_write: *mut T,
        next_write_cnt: &mut usize,
    );

    /// Like `partition_fast`, but only the first `len` lanes are in range.
    /// # Safety
    /// Same capacity requirements as `partition_fast`.
    unsafe fn partition_slow<const MODE: usize>(
        vals: Self::Simd,
        len: Self::Simd,
        threshold: Self::Simd,
        pivot_pos: usize,
        cur_write: *mut T,
        cur_write_cnt: &mut usize,
        next_write: *mut T,
        next_write_cnt: &mut usize,
    );

    /// Exact 3-way partition of all `L` lanes of `vals` against `pivot`:
    /// `< pivot` -> lt, `== pivot` -> eq, `> pivot` -> gt.
    /// # Safety
    /// Each write pointer must have at least `L` elements of capacity beyond its write index.
    unsafe fn partition_3way_fast<const MASK: bool>(
        vals: Self::Simd,
        pivot: Self::Simd,
        lt_write: *mut T,
        lt_cnt: &mut usize,
        eq_write: *mut T,
        eq_cnt: &mut usize,
        gt_write: *mut T,
        gt_cnt: &mut usize,
    );

    /// Like `partition_3way_fast`, but only the first `len` lanes are in range.
    /// # Safety
    /// Same capacity requirements as `partition_3way_fast`.
    unsafe fn partition_3way_slow<const MASK: bool>(
        vals: Self::Simd,
        len: Self::Simd,
        pivot: Self::Simd,
        lt_write: *mut T,
        lt_cnt: &mut usize,
        eq_write: *mut T,
        eq_cnt: &mut usize,
        gt_write: *mut T,
        gt_cnt: &mut usize,
    );

    /// Partition all `L` lanes of `keys` against `threshold`; `vals` follow their keys.
    /// # Safety
    /// All four write pointers must have at least `L` elements of capacity beyond their write index.
    unsafe fn partition_fast_kv(
        keys: Self::Simd,
        vals: Self::Simd,
        threshold: Self::Simd,
        threshold_val: Self::Simd,
        pivot_pos: usize,
        cur_keys: *mut T,
        cur_vals: *mut T,
        cur_write_cnt: &mut usize,
        next_keys: *mut T,
        next_vals: *mut T,
        next_write_cnt: &mut usize,
    );

    /// Like `partition_fast_kv`, but only the first `len` lanes are in range.
    /// # Safety
    /// Same capacity requirements as `partition_fast_kv`.
    unsafe fn partition_slow_kv(
        keys: Self::Simd,
        vals: Self::Simd,
        len: Self::Simd,
        threshold: Self::Simd,
        threshold_val: Self::Simd,
        pivot_pos: usize,
        cur_keys: *mut T,
        cur_vals: *mut T,
        cur_write_cnt: &mut usize,
        next_keys: *mut T,
        next_vals: *mut T,
        next_write_cnt: &mut usize,
    );

    /// Bucket of a lane = `number of pivots < value`, so `pivots.len() == K-1`.
    /// Appends each lane to `writes[bucket]` and bumps `cnts[bucket]`.
    /// Contract: every `writes[b]` needs `>= LANES` elements of slack
    /// (full-vector store, only the first popcount lanes are kept).
    unsafe fn partition_multi_fast<const K: usize, const MODE: usize>(
        vals: Self::Simd,
        pivots: &[Self::Simd],
        writes: &mut [*mut T; K],
        cnts: &mut [usize; K],
    );

    /// Like partition_fast, but only the first `len` lanes of `vals` are valid
    /// (`len` is splatted). Used for the tail. Invalid lanes are dropped.
    unsafe fn partition_multi_slow<const K: usize>(
        vals: Self::Simd,
        len: Self::Simd,
        pivots: &[Self::Simd],
        rand: usize,
        writes: &mut [*mut T; K],
        cnts: &mut [usize; K],
    );

    unsafe fn partition_radix_fast<const B: usize>(
        flip: Self::Simd,
        shift: Self::Simd,
        mask: Self::Simd,
        vals: Self::Simd,
        writes: &mut [*mut T],
        cnts: &mut [usize],
    );

    unsafe fn partition_radix_slow<const B: usize>(
        flip: Self::Simd,
        shift: Self::Simd,
        mask: Self::Simd,
        vals: Self::Simd,
        len: Self::Simd,
        writes: &mut [*mut T],
        cnts: &mut [usize],
    );
}

/// An empty pivot vector whose first 128 slots are initialized, so [`push_position`]'s
/// whole-register loads past its length read initialized memory. Popping pivots and growing
/// the vector keep those bytes initialized.
pub fn pivot_buffer<T: Copy, S: SimdElem<T>>() -> Vec<T> {
    let mut pivots = vec![S::MAX; 128];
    pivots.clear();
    pivots
}

/// Classify the element t against the decreasing list of pivots.
///
/// # Safety
/// While `pivots.len() <= 64`, the SIMD path loads whole registers, up to `S::L - 1` slots past
/// `len`. Those slots must be initialized: build `pivots` with [`pivot_buffer`]. Taking the `Vec`
/// rather than a slice keeps those reads within the pointer's provenance.
#[inline(always)]
#[allow(clippy::ptr_arg)]
pub unsafe fn push_position<T: Copy + Ord, S: SimdElem<T>>(pivots: &Vec<T>, t: T) -> usize {
    debug_assert!(pivots.capacity() >= 64 + S::L);
    if pivots.len() <= 64 {
        let t_simd = S::splat(t);

        let mut target_layer = 0;
        let mut i = 0;
        while i < pivots.len() {
            // The caller must provide initialized padding for this full SIMD load.
            unsafe {
                let vals = (pivots.as_ptr().add(i) as *const S::Simd).read_unaligned();
                target_layer += S::simd_lt_bitmask(t_simd, vals).trailing_ones() as usize;
            }

            i += S::L;
        }
        target_layer.min(pivots.len())
    } else {
        pivots.partition_point(|&p| t < p)
    }
}

/// Partition point using simd.
#[inline(always)]
pub fn insert_pos<T: Copy + Ord, S: SimdElem<T>>(elems: &[T], e: T) -> usize {
    let e_simd = S::splat(e);

    let mut target_pos = 0;
    let mut i = 0;
    while i < elems.len() {
        // The caller must provide initialized padding for this full SIMD load.
        unsafe {
            let vals = (elems.as_ptr().add(i) as *const S::Simd).read_unaligned();
            target_pos += S::simd_lt_bitmask(e_simd, vals).trailing_ones() as usize;
        }

        i += S::L;
    }

    target_pos.min(elems.len())
}

#[inline(never)]
pub fn position_min<T: Copy + Ord, S: SimdElem<T>>(v: &mut [T]) -> usize {
    let mut min_pos = [0; 2];
    let mut min_val = [S::MAX; 2];
    for (i, &[l, r]) in v.as_chunks::<2>().0.iter().enumerate() {
        if l < min_val[0] {
            min_val[0] = l;
            min_pos[0] = i * 2;
        }
        if r < min_val[1] {
            min_val[1] = r;
            min_pos[1] = i * 2 + 1;
        }
    }
    if v.len() % 2 == 1 {
        let l = *v.last().unwrap();
        if l < min_val[0] {
            min_val[0] = l;
            min_pos[0] = v.len() - 1;
        }
    }
    if min_val[0] <= min_val[1] {
        min_pos[0]
    } else {
        min_pos[1]
    }
}

#[inline(always)]
pub fn simd_min_pos<T: Copy + Ord, S: SimdElem<T>>(s: &[T]) -> (T, usize) {
    debug_assert!(!s.is_empty());
    let full = s.len() / S::L * S::L;

    // Pass 1: lane-wise min, then one horizontal reduce.
    let mut acc = S::splat(S::MAX);
    let mut i = 0;
    while i < full {
        acc = S::simd_min(acc, unsafe { S::simd_from_ptr(s.as_ptr().add(i)) });
        i += S::L;
    }
    let mut min = S::reduce_min(acc);
    for &x in &s[full..] {
        min = min.min(x);
    }

    // Pass 2: first lane equal to min.
    let m = S::splat(min);
    let mut i = 0;
    while i < full {
        let mask = S::simd_eq_bitmask(unsafe { S::simd_from_ptr(s.as_ptr().add(i)) }, m);
        if mask != 0 {
            return (min, i + mask.trailing_zeros() as usize);
        }
        i += S::L;
    }
    // Must be in the scalar tail.
    let j = s[full..].iter().position(|&x| x == min).unwrap();
    (min, full + j)
}

// ───────────────────────────── AVX2, 32-bit ─────────────────────────────

#[cfg(target_feature = "avx2")]
macro_rules! impl_simd_elem_32 {
    ($t:ty, $simd:ty) => {
        unsafe impl SimdElem<$t> for Avx2 {
            const L: usize = 8;
            const MAX: $t = <$t>::MAX;
            type Simd = $simd;

            #[inline(always)]
            fn simd_min(a: $simd, b: $simd) -> $simd {
                a.min(b)
            }
            #[inline(always)]
            fn simd_eq_bitmask(a: $simd, b: $simd) -> u64 {
                a.simd_eq(b).to_bitmask() as u64
            }
            #[inline(always)]
            fn reduce_min(a: $simd) -> $t {
                a.to_array().into_iter().min().unwrap()
            }

            #[inline(always)]
            fn splat(v: $t) -> $simd {
                <$simd>::splat(v)
            }

            #[inline(always)]
            unsafe fn simd_from_slice(slice: &[$t]) -> $simd {
                unsafe { <$simd>::from(*(slice.as_ptr() as *const [$t; 8])) }
            }

            #[inline(always)]
            unsafe fn simd_from_ptr(ptr: *const $t) -> $simd {
                unsafe { <$simd>::from(*(ptr as *const [$t; 8])) }
            }

            #[inline(always)]
            fn simd_lt_bitmask(a: $simd, b: $simd) -> u64 {
                a.simd_lt(b).to_bitmask() as u64
            }

            #[inline(always)]
            fn lane_indices() -> $simd {
                <$simd>::from([0 as $t, 1, 2, 3, 4, 5, 6, 7])
            }

            #[inline(always)]
            fn from_usize(n: usize) -> $t {
                n as $t
            }

            #[inline(always)]
            fn wrapping_add_one(t: $t) -> $t {
                t.wrapping_add(1)
            }

            #[inline(always)]
            fn small_mask<const MODE: usize>(keys: $simd, threshold: $simd, rand: usize) -> u64 {
                let lanes = 0xFFu64;

                if MODE == ONLY_PIVOTS_TO_CUR {
                    return ((keys).simd_lt(threshold).to_bitmask() as u64) & lanes;
                }

                if MODE == ONLY_PIVOTS_TO_NEXT {
                    let eq = (threshold.simd_eq(keys).to_bitmask() as u64);
                    return eq & lanes;
                }

                if MODE == SPLIT_PIVOTS_CUR_AND_NEXT {
                    let lt = (threshold.simd_gt(keys).to_bitmask() as u64);
                    let eq = (threshold.simd_eq(keys).to_bitmask() as u64);
                    return (lt | (eq & EQUAL_MASKS[rand % 16])) & lanes;
                }

                if MODE == PIVOTS_LE {
                    return threshold.simd_le(keys).to_bitmask() as u64 & lanes;
                }

                if MODE == PIVOTS_LT {
                    return threshold.simd_lt(keys).to_bitmask() as u64 & lanes;
                }

                unreachable!();
            }

            #[inline(always)]
            fn small_mask_kv(
                keys: $simd,
                vals: $simd,
                threshold: $simd,
                threshold_val: $simd,
            ) -> u64 {
                let lanes = 0xFFu64;
                let lt = threshold.simd_gt(keys).to_bitmask() as u64;
                let pv_lt = vals.simd_lt(threshold_val).to_bitmask() as u64;
                let eq = threshold.simd_eq(keys);
                if eq.any() {
                    (lt | (eq.to_bitmask() as u64 & pv_lt)) & lanes
                } else {
                    lt & lanes
                }
            }

            #[inline(always)]
            unsafe fn partition_fast<const MODE: usize>(
                vals: Self::Simd,
                threshold: Self::Simd,
                pivot_pos: usize,
                cur_write: *mut $t,
                cur_write_cnt: &mut usize,
                next_write: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let small =
                        <Self as SimdElem<$t>>::small_mask::<MODE>(vals, threshold, pivot_pos)
                            as u8;
                    let large = !small;
                    let vals: __m256i = transmute(vals);

                    let key: __m256i = transmute(crate::simd::UNIQSHUF32[small as usize]);
                    _mm256_storeu_si256(
                        cur_write.add(*cur_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *cur_write_cnt += large.count_ones() as usize;

                    let key: __m256i = transmute(crate::simd::UNIQSHUF32[large as usize]);
                    _mm256_storeu_si256(
                        next_write.add(*next_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            #[inline(always)]
            unsafe fn partition_slow<const MODE: usize>(
                vals: Self::Simd,
                len: Self::Simd,
                threshold: Self::Simd,
                pivot_pos: usize,
                cur_write: *mut $t,
                cur_write_cnt: &mut usize,
                next_write: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let mut small =
                        <Self as SimdElem<$t>>::small_mask::<MODE>(vals, threshold, pivot_pos)
                            as u8;
                    let mut large = !small;
                    let in_range = len
                        .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                        .to_bitmask() as u8;
                    small &= in_range;
                    large &= in_range;
                    let vals: __m256i = transmute(vals);

                    let key: __m256i = transmute(crate::simd::UNIQSHUF32[(!large) as usize]);
                    _mm256_storeu_si256(
                        cur_write.add(*cur_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *cur_write_cnt += large.count_ones() as usize;

                    let key: __m256i = transmute(crate::simd::UNIQSHUF32[(!small) as usize]);
                    _mm256_storeu_si256(
                        next_write.add(*next_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            #[inline(always)]
            unsafe fn partition_fast_kv(
                keys: Self::Simd,
                vals: Self::Simd,
                threshold: Self::Simd,
                threshold_val: Self::Simd,
                _: usize,
                cur_keys: *mut $t,
                cur_vals: *mut $t,
                cur_write_cnt: &mut usize,
                next_keys: *mut $t,
                next_vals: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let small =
                        <Self as SimdElem<$t>>::small_mask_kv(keys, vals, threshold, threshold_val)
                            as u8;
                    let large = !small;
                    let keys: __m256i = transmute(keys);
                    let vals: __m256i = transmute(vals);

                    let key: __m256i = transmute(crate::simd::UNIQSHUF32[small as usize]);
                    _mm256_storeu_si256(
                        cur_keys.add(*cur_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(keys, key),
                    );
                    _mm256_storeu_si256(
                        cur_vals.add(*cur_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *cur_write_cnt += large.count_ones() as usize;

                    let key: __m256i = transmute(crate::simd::UNIQSHUF32[large as usize]);
                    _mm256_storeu_si256(
                        next_keys.add(*next_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(keys, key),
                    );
                    _mm256_storeu_si256(
                        next_vals.add(*next_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            #[inline(always)]
            unsafe fn partition_slow_kv(
                keys: Self::Simd,
                vals: Self::Simd,
                len: Self::Simd,
                threshold: Self::Simd,
                threshold_val: Self::Simd,
                _: usize,
                cur_keys: *mut $t,
                cur_vals: *mut $t,
                cur_write_cnt: &mut usize,
                next_keys: *mut $t,
                next_vals: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let mut small =
                        <Self as SimdElem<$t>>::small_mask_kv(keys, vals, threshold, threshold_val)
                            as u8;
                    let mut large = !small;
                    let in_range = len
                        .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                        .to_bitmask() as u8;
                    small &= in_range;
                    large &= in_range;
                    let keys: __m256i = transmute(keys);
                    let vals: __m256i = transmute(vals);

                    let key: __m256i = transmute(crate::simd::UNIQSHUF32[(!large) as usize]);
                    _mm256_storeu_si256(
                        cur_keys.add(*cur_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(keys, key),
                    );
                    _mm256_storeu_si256(
                        cur_vals.add(*cur_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *cur_write_cnt += large.count_ones() as usize;

                    let key: __m256i = transmute(crate::simd::UNIQSHUF32[(!small) as usize]);
                    _mm256_storeu_si256(
                        next_keys.add(*next_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(keys, key),
                    );
                    _mm256_storeu_si256(
                        next_vals.add(*next_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            avx2_partition_multi!($t, UNIQSHUF32, 0xFFu8, u8);
            avx2_partition_3way!($t, UNIQSHUF32, 0xFFu8, u8, 0);
        }
    };
}

// ───────────────────────────── AVX2, 64-bit ─────────────────────────────

#[cfg(target_feature = "avx2")]
macro_rules! impl_simd_elem_64 {
    ($t:ty, $simd:ty) => {
        unsafe impl SimdElem<$t> for Avx2 {
            const L: usize = 4;
            const MAX: $t = <$t>::MAX;
            type Simd = $simd;

            #[inline(always)]
            fn simd_min(a: $simd, b: $simd) -> $simd {
                a.min(b)
            }
            #[inline(always)]
            fn simd_eq_bitmask(a: $simd, b: $simd) -> u64 {
                a.simd_eq(b).to_bitmask() as u64
            }
            #[inline(always)]
            fn reduce_min(a: $simd) -> $t {
                a.to_array().into_iter().min().unwrap()
            }

            #[inline(always)]
            fn splat(v: $t) -> $simd {
                <$simd>::splat(v)
            }

            #[inline(always)]
            unsafe fn simd_from_slice(slice: &[$t]) -> $simd {
                unsafe { <$simd>::from(*(slice.as_ptr() as *const [$t; 4])) }
            }

            #[inline(always)]
            unsafe fn simd_from_ptr(ptr: *const $t) -> $simd {
                unsafe { <$simd>::from(*(ptr as *const [$t; 4])) }
            }

            #[inline(always)]
            fn simd_lt_bitmask(a: $simd, b: $simd) -> u64 {
                a.simd_lt(b).to_bitmask() as u64
            }

            #[inline(always)]
            fn lane_indices() -> $simd {
                <$simd>::from([0 as $t, 1, 2, 3])
            }

            #[inline(always)]
            fn from_usize(n: usize) -> $t {
                n as $t
            }

            #[inline(always)]
            fn wrapping_add_one(t: $t) -> $t {
                t.wrapping_add(1)
            }

            #[inline(always)]
            fn small_mask<const MODE: usize>(keys: $simd, threshold: $simd, rand: usize) -> u64 {
                let lanes = 0xFu64;

                if MODE == ONLY_PIVOTS_TO_CUR {
                    return ((keys).simd_lt(threshold).to_bitmask() as u64) & lanes;
                }

                if MODE == ONLY_PIVOTS_TO_NEXT {
                    let eq = (threshold.simd_eq(keys).to_bitmask() as u64);
                    return eq & lanes;
                }

                if MODE == SPLIT_PIVOTS_CUR_AND_NEXT {
                    let lt = (threshold.simd_gt(keys).to_bitmask() as u64);
                    let eq = (threshold.simd_eq(keys).to_bitmask() as u64);
                    return (lt | (eq & EQUAL_MASKS[rand % 16])) & lanes;
                }

                if MODE == PIVOTS_LE {
                    return threshold.simd_le(keys).to_bitmask() as u64 & lanes;
                }

                if MODE == PIVOTS_LT {
                    return threshold.simd_lt(keys).to_bitmask() as u64 & lanes;
                }

                unreachable!();
            }

            #[inline(always)]
            fn small_mask_kv(
                keys: $simd,
                vals: $simd,
                threshold: $simd,
                threshold_val: $simd,
            ) -> u64 {
                let lanes = 0xFu64;

                let lt = threshold.simd_gt(keys).to_bitmask() as u64;
                let eq = threshold.simd_eq(keys);
                let pv_lt = vals.simd_lt(threshold_val).to_bitmask() as u64;
                if eq.any() {
                    (lt | (eq.to_bitmask() as u64 & pv_lt)) & lanes
                } else {
                    lt & lanes
                }
            }

            #[inline(always)]
            unsafe fn partition_fast<const MODE: usize>(
                vals: $simd,
                threshold: $simd,
                pivot_pos: usize,
                cur_write: *mut $t,
                cur_write_cnt: &mut usize,
                next_write: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let small =
                        <Self as SimdElem<$t>>::small_mask::<MODE>(vals, threshold, pivot_pos)
                            as u8;
                    let large = small ^ 0xF;
                    let vals: __m256i = transmute(vals);

                    // UNIQSHUF64[k] keeps the lanes described by keep_pattern = k ^ 0xF.
                    let key: __m256i = transmute(crate::simd::UNIQSHUF64[small as usize]);
                    _mm256_storeu_si256(
                        cur_write.add(*cur_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *cur_write_cnt += large.count_ones() as usize;

                    let key: __m256i = transmute(crate::simd::UNIQSHUF64[large as usize]);
                    _mm256_storeu_si256(
                        next_write.add(*next_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            #[inline(always)]
            unsafe fn partition_slow<const MODE: usize>(
                vals: $simd,
                len: $simd,
                threshold: $simd,
                pivot_pos: usize,
                cur_write: *mut $t,
                cur_write_cnt: &mut usize,
                next_write: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let in_range = (len
                        .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                        .to_bitmask() as u8)
                        & 0xF;
                    let small =
                        <Self as SimdElem<$t>>::small_mask::<MODE>(vals, threshold, pivot_pos)
                            as u8
                            & in_range;
                    let large = (small ^ 0xF) & in_range;

                    let vals: __m256i = transmute(vals);
                    let key: __m256i = transmute(crate::simd::UNIQSHUF64[(large ^ 0xF) as usize]);
                    _mm256_storeu_si256(
                        cur_write.add(*cur_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *cur_write_cnt += large.count_ones() as usize;

                    let key: __m256i = transmute(crate::simd::UNIQSHUF64[(small ^ 0xF) as usize]);
                    _mm256_storeu_si256(
                        next_write.add(*next_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            #[inline(always)]
            unsafe fn partition_fast_kv(
                keys: $simd,
                vals: $simd,
                threshold: $simd,
                threshold_val: $simd,
                _: usize,
                cur_keys: *mut $t,
                cur_vals: *mut $t,
                cur_write_cnt: &mut usize,
                next_keys: *mut $t,
                next_vals: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let small =
                        <Self as SimdElem<$t>>::small_mask_kv(keys, vals, threshold, threshold_val)
                            as u8;
                    let large = small ^ 0xF;
                    let keys: __m256i = transmute(keys);
                    let vals: __m256i = transmute(vals);

                    let key: __m256i = transmute(crate::simd::UNIQSHUF64[small as usize]);
                    _mm256_storeu_si256(
                        cur_keys.add(*cur_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(keys, key),
                    );
                    _mm256_storeu_si256(
                        cur_vals.add(*cur_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *cur_write_cnt += large.count_ones() as usize;

                    let key: __m256i = transmute(crate::simd::UNIQSHUF64[large as usize]);
                    _mm256_storeu_si256(
                        next_keys.add(*next_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(keys, key),
                    );
                    _mm256_storeu_si256(
                        next_vals.add(*next_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            #[inline(always)]
            unsafe fn partition_slow_kv(
                keys: $simd,
                vals: $simd,
                len: $simd,
                threshold: $simd,
                threshold_val: $simd,
                _: usize,
                cur_keys: *mut $t,
                cur_vals: *mut $t,
                cur_write_cnt: &mut usize,
                next_keys: *mut $t,
                next_vals: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let in_range = (len
                        .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                        .to_bitmask() as u8)
                        & 0xF;
                    let small =
                        <Self as SimdElem<$t>>::small_mask_kv(keys, vals, threshold, threshold_val)
                            as u8
                            & in_range;
                    let large = (small ^ 0xF) & in_range;
                    let keys: __m256i = transmute(keys);
                    let vals: __m256i = transmute(vals);

                    let key: __m256i = transmute(crate::simd::UNIQSHUF64[(large ^ 0xF) as usize]);
                    _mm256_storeu_si256(
                        cur_keys.add(*cur_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(keys, key),
                    );
                    _mm256_storeu_si256(
                        cur_vals.add(*cur_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *cur_write_cnt += large.count_ones() as usize;

                    let key: __m256i = transmute(crate::simd::UNIQSHUF64[(small ^ 0xF) as usize]);
                    _mm256_storeu_si256(
                        next_keys.add(*next_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(keys, key),
                    );
                    _mm256_storeu_si256(
                        next_vals.add(*next_write_cnt) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(vals, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            avx2_partition_multi!($t, UNIQSHUF64, 0xFu8, u8);
            avx2_partition_3way!($t, UNIQSHUF64, 0xFu8, u8, 0xFFFF_FFFF);
        }
    };
}

// ──────────────────────────── AVX-512, 32-bit ────────────────────────────

#[cfg(target_feature = "avx512f")]
macro_rules! impl_simd_elem_32_avx512 {
    ($t:ty, $simd:ty) => {
        unsafe impl<const CS: bool> SimdElem<$t> for Avx512<CS> {
            const L: usize = 16;
            const MAX: $t = <$t>::MAX;
            type Simd = $simd;

            #[inline(always)]
            fn simd_min(a: $simd, b: $simd) -> $simd {
                a.min(b)
            }
            #[inline(always)]
            fn simd_eq_bitmask(a: $simd, b: $simd) -> u64 {
                a.simd_eq(b).to_bitmask() as u64
            }
            #[inline(always)]
            fn reduce_min(a: $simd) -> $t {
                a.to_array().into_iter().min().unwrap()
            }

            #[inline(always)]
            fn splat(v: $t) -> $simd {
                <$simd>::splat(v)
            }

            #[inline(always)]
            unsafe fn simd_from_slice(slice: &[$t]) -> $simd {
                unsafe { <$simd>::from(*(slice.as_ptr() as *const [$t; 16])) }
            }

            #[inline(always)]
            unsafe fn simd_from_ptr(ptr: *const $t) -> $simd {
                unsafe { <$simd>::from(*(ptr as *const [$t; 16])) }
            }

            #[inline(always)]
            fn simd_lt_bitmask(a: $simd, b: $simd) -> u64 {
                a.simd_lt(b).to_bitmask() as u64
            }

            #[inline(always)]
            fn lane_indices() -> $simd {
                <$simd>::from([0 as $t, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
            }

            #[inline(always)]
            fn from_usize(n: usize) -> $t {
                n as $t
            }

            #[inline(always)]
            fn wrapping_add_one(t: $t) -> $t {
                t.wrapping_add(1)
            }

            #[inline(always)]
            fn small_mask<const MODE: usize>(keys: $simd, threshold: $simd, rand: usize) -> u64 {
                let lanes = 0xFFFFu64;

                if MODE == ONLY_PIVOTS_TO_CUR {
                    return ((keys).simd_lt(threshold).to_bitmask() as u64) & lanes;
                }

                if MODE == ONLY_PIVOTS_TO_NEXT {
                    let eq = (threshold.simd_eq(keys).to_bitmask() as u64);
                    return eq & lanes;
                }

                if MODE == SPLIT_PIVOTS_CUR_AND_NEXT {
                    let lt = (threshold.simd_gt(keys).to_bitmask() as u64);
                    let eq = (threshold.simd_eq(keys).to_bitmask() as u64);
                    return (lt | (eq & EQUAL_MASKS[rand % 16])) & lanes;
                }

                if MODE == PIVOTS_LE {
                    return threshold.simd_le(keys).to_bitmask() as u64 & lanes;
                }

                if MODE == PIVOTS_LT {
                    return threshold.simd_lt(keys).to_bitmask() as u64 & lanes;
                }

                unreachable!();
            }

            #[inline(always)]
            fn small_mask_kv(
                keys: $simd,
                vals: $simd,
                threshold: $simd,
                threshold_val: $simd,
            ) -> u64 {
                let lanes = 0xFFFFu64;
                let lt = threshold.simd_gt(keys).to_bitmask() as u64;
                let pv_lt = vals.simd_lt(threshold_val).to_bitmask() as u64;
                let eq = threshold.simd_eq(keys);
                if eq.any() {
                    (lt | (eq.to_bitmask() as u64 & pv_lt)) & lanes
                } else {
                    lt & lanes
                }
            }

            #[inline(always)]
            unsafe fn partition_fast<const MODE: usize>(
                vals: Self::Simd,
                threshold: Self::Simd,
                pivot_pos: usize,
                cur_write: *mut $t,
                cur_write_cnt: &mut usize,
                next_write: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let small =
                        <Self as SimdElem<$t>>::small_mask::<MODE>(vals, threshold, pivot_pos)
                            as u16;
                    let large: u16 = !small;
                    let vals: __m512i = transmute(vals);
                    let large_elems = large.count_ones() as usize;
                    let small_elems = small.count_ones() as usize;

                    if CS {
                        let c_curr = _mm512_maskz_compress_epi32(large, vals);
                        _mm512_storeu_si512(cur_write.add(*cur_write_cnt) as *mut __m512i, c_curr);
                        let c_next = _mm512_maskz_compress_epi32(small, vals);
                        _mm512_storeu_si512(
                            next_write.add(*next_write_cnt) as *mut __m512i,
                            c_next,
                        );
                    } else {
                        _mm512_mask_compressstoreu_epi32(
                            cur_write.add(*cur_write_cnt) as *mut i32,
                            large,
                            vals,
                        );
                        _mm512_mask_compressstoreu_epi32(
                            next_write.add(*next_write_cnt) as *mut i32,
                            small,
                            vals,
                        );
                    }
                    *cur_write_cnt += large_elems;
                    *next_write_cnt += small_elems;
                }
            }

            #[inline(always)]
            unsafe fn partition_slow<const MODE: usize>(
                vals: Self::Simd,
                len: Self::Simd,
                threshold: Self::Simd,
                pivot_pos: usize,
                cur_write: *mut $t,
                cur_write_cnt: &mut usize,
                next_write: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let in_range: u16 = len
                        .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                        .to_bitmask() as u16;

                    let small =
                        <Self as SimdElem<$t>>::small_mask::<MODE>(vals, threshold, pivot_pos)
                            as u16
                            & in_range;
                    let large: u16 = !small & in_range;
                    let vals: __m512i = transmute(vals);
                    let large_elems = large.count_ones() as usize;
                    let small_elems = small.count_ones() as usize;

                    if CS {
                        let c_curr = _mm512_maskz_compress_epi32(large, vals);
                        _mm512_storeu_si512(cur_write.add(*cur_write_cnt) as *mut __m512i, c_curr);
                        let c_next = _mm512_maskz_compress_epi32(small, vals);
                        _mm512_storeu_si512(
                            next_write.add(*next_write_cnt) as *mut __m512i,
                            c_next,
                        );
                    } else {
                        _mm512_mask_compressstoreu_epi32(
                            cur_write.add(*cur_write_cnt) as *mut i32,
                            large,
                            vals,
                        );
                        _mm512_mask_compressstoreu_epi32(
                            next_write.add(*next_write_cnt) as *mut i32,
                            small,
                            vals,
                        );
                    }
                    *cur_write_cnt += large_elems;
                    *next_write_cnt += small_elems;
                }
            }

            #[inline(always)]
            unsafe fn partition_fast_kv(
                keys: Self::Simd,
                vals: Self::Simd,
                threshold: Self::Simd,
                threshold_val: Self::Simd,
                _: usize,
                cur_keys: *mut $t,
                cur_vals: *mut $t,
                cur_write_cnt: &mut usize,
                next_keys: *mut $t,
                next_vals: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let small =
                        <Self as SimdElem<$t>>::small_mask_kv(keys, vals, threshold, threshold_val)
                            as u16;
                    let large: u16 = !small;
                    let keys: __m512i = transmute(keys);
                    let vals: __m512i = transmute(vals);
                    let large_elems = large.count_ones() as usize;
                    let small_elems = small.count_ones() as usize;

                    if CS {
                        _mm512_storeu_si512(
                            cur_keys.add(*cur_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi32(large, keys),
                        );
                        _mm512_storeu_si512(
                            cur_vals.add(*cur_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi32(large, vals),
                        );
                        _mm512_storeu_si512(
                            next_keys.add(*next_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi32(small, keys),
                        );
                        _mm512_storeu_si512(
                            next_vals.add(*next_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi32(small, vals),
                        );
                    } else {
                        _mm512_mask_compressstoreu_epi32(
                            cur_keys.add(*cur_write_cnt) as *mut i32,
                            large,
                            keys,
                        );
                        _mm512_mask_compressstoreu_epi32(
                            cur_vals.add(*cur_write_cnt) as *mut i32,
                            large,
                            vals,
                        );
                        _mm512_mask_compressstoreu_epi32(
                            next_keys.add(*next_write_cnt) as *mut i32,
                            small,
                            keys,
                        );
                        _mm512_mask_compressstoreu_epi32(
                            next_vals.add(*next_write_cnt) as *mut i32,
                            small,
                            vals,
                        );
                    }
                    *cur_write_cnt += large_elems;
                    *next_write_cnt += small_elems;
                }
            }

            #[inline(always)]
            unsafe fn partition_slow_kv(
                keys: Self::Simd,
                vals: Self::Simd,
                len: Self::Simd,
                threshold: Self::Simd,
                threshold_val: Self::Simd,
                _: usize,
                cur_keys: *mut $t,
                cur_vals: *mut $t,
                cur_write_cnt: &mut usize,
                next_keys: *mut $t,
                next_vals: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let in_range: u16 = len
                        .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                        .to_bitmask() as u16;

                    let small =
                        <Self as SimdElem<$t>>::small_mask_kv(keys, vals, threshold, threshold_val)
                            as u16
                            & in_range;
                    let large: u16 = (!small) & in_range;
                    let keys: __m512i = transmute(keys);
                    let vals: __m512i = transmute(vals);
                    let large_elems = large.count_ones() as usize;
                    let small_elems = small.count_ones() as usize;

                    if CS {
                        _mm512_storeu_si512(
                            cur_keys.add(*cur_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi32(large, keys),
                        );
                        _mm512_storeu_si512(
                            cur_vals.add(*cur_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi32(large, vals),
                        );
                        _mm512_storeu_si512(
                            next_keys.add(*next_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi32(small, keys),
                        );
                        _mm512_storeu_si512(
                            next_vals.add(*next_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi32(small, vals),
                        );
                    } else {
                        _mm512_mask_compressstoreu_epi32(
                            cur_keys.add(*cur_write_cnt) as *mut i32,
                            large,
                            keys,
                        );
                        _mm512_mask_compressstoreu_epi32(
                            cur_vals.add(*cur_write_cnt) as *mut i32,
                            large,
                            vals,
                        );
                        _mm512_mask_compressstoreu_epi32(
                            next_keys.add(*next_write_cnt) as *mut i32,
                            small,
                            keys,
                        );
                        _mm512_mask_compressstoreu_epi32(
                            next_vals.add(*next_write_cnt) as *mut i32,
                            small,
                            vals,
                        );
                    }
                    *cur_write_cnt += large_elems;
                    *next_write_cnt += small_elems;
                }
            }

            avx512_partition_multi!(
                $t,
                0xFFFFu16,
                u16,
                _mm512_maskz_compress_epi32,
                _mm512_mask_compressstoreu_epi32,
                i32
            );
            avx512_partition_3way!(
                $t,
                0xFFFFu16,
                u16,
                _mm512_maskz_compress_epi32,
                _mm512_mask_compressstoreu_epi32,
                i32,
                0
            );
        }
    };
}

// ──────────────────────────── AVX-512, 64-bit ────────────────────────────

#[cfg(target_feature = "avx512f")]
macro_rules! impl_simd_elem_64_avx512 {
    ($t:ty, $simd:ty, $min: ident) => {
        unsafe impl<const CS: bool> SimdElem<$t> for Avx512<CS> {
            const L: usize = 8;
            const MAX: $t = <$t>::MAX;
            type Simd = $simd;

            #[inline(always)]
            fn simd_min(a: $simd, b: $simd) -> $simd {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;
                    transmute($min(transmute(a), transmute(b)))
                }
            }

            #[inline(always)]
            fn simd_eq_bitmask(a: $simd, b: $simd) -> u64 {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;
                    _mm512_cmpeq_epi64_mask(transmute(a), transmute(b)) as u64
                }
            }

            #[inline(always)]
            fn reduce_min(a: $simd) -> $t {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;
                    let v: __m512i = transmute(a);
                    let t = $min(v, _mm512_shuffle_i64x2::<0x4E>(v, v)); // swap 256-bit halves
                    let t = $min(t, _mm512_shuffle_i64x2::<0xB1>(t, t)); // swap 128-bit lanes
                    let t = $min(t, _mm512_unpackhi_epi64(t, t)); // swap 64-bit elems
                    _mm_cvtsi128_si64(_mm512_castsi512_si128(t)) as $t
                }
            }

            #[inline(always)]
            fn splat(v: $t) -> $simd {
                <$simd>::splat(v)
            }

            #[inline(always)]
            unsafe fn simd_from_slice(slice: &[$t]) -> $simd {
                unsafe { <$simd>::from(*(slice.as_ptr() as *const [$t; 8])) }
            }

            #[inline(always)]
            unsafe fn simd_from_ptr(ptr: *const $t) -> $simd {
                unsafe { <$simd>::from(*(ptr as *const [$t; 8])) }
            }

            #[inline(always)]
            fn simd_lt_bitmask(a: $simd, b: $simd) -> u64 {
                a.simd_lt(b).to_bitmask() as u64
            }

            #[inline(always)]
            fn lane_indices() -> $simd {
                <$simd>::from([0 as $t, 1, 2, 3, 4, 5, 6, 7])
            }

            #[inline(always)]
            fn from_usize(n: usize) -> $t {
                n as $t
            }

            #[inline(always)]
            fn wrapping_add_one(t: $t) -> $t {
                t.wrapping_add(1)
            }

            #[inline(always)]
            fn small_mask<const MODE: usize>(keys: $simd, threshold: $simd, rand: usize) -> u64 {
                let lanes = 0xFFu64;

                if MODE == ONLY_PIVOTS_TO_CUR {
                    return ((keys).simd_lt(threshold).to_bitmask() as u64) & lanes;
                }

                if MODE == ONLY_PIVOTS_TO_NEXT {
                    let eq = (threshold.simd_eq(keys).to_bitmask() as u64);
                    return eq & lanes;
                }

                if MODE == SPLIT_PIVOTS_CUR_AND_NEXT {
                    let lt = (threshold.simd_gt(keys).to_bitmask() as u64);
                    let eq = (threshold.simd_eq(keys).to_bitmask() as u64);
                    return (lt | (eq & EQUAL_MASKS[rand % 16])) & lanes;
                }

                if MODE == PIVOTS_LE {
                    return threshold.simd_le(keys).to_bitmask() as u64 & lanes;
                }

                if MODE == PIVOTS_LT {
                    return threshold.simd_lt(keys).to_bitmask() as u64 & lanes;
                }

                unreachable!();
            }

            #[inline(always)]
            fn small_mask_kv(
                keys: $simd,
                vals: $simd,
                threshold: $simd,
                threshold_val: $simd,
            ) -> u64 {
                let lanes = 0xFFu64;
                let lt = threshold.simd_gt(keys).to_bitmask() as u64;
                let pv_lt = vals.simd_lt(threshold_val).to_bitmask() as u64;
                let eq = threshold.simd_eq(keys);
                if eq.any() {
                    (lt | (eq.to_bitmask() as u64 & pv_lt)) & lanes
                } else {
                    lt & lanes
                }
            }

            #[inline(always)]
            unsafe fn partition_fast<const MODE: usize>(
                vals: Self::Simd,
                threshold: Self::Simd,
                pivot_pos: usize,
                cur_write: *mut $t,
                cur_write_cnt: &mut usize,
                next_write: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let small =
                        <Self as SimdElem<$t>>::small_mask::<MODE>(vals, threshold, pivot_pos)
                            as u8;
                    let large: u8 = !small;
                    let vals: __m512i = transmute(vals);
                    let large_elems = large.count_ones() as usize;
                    let small_elems = small.count_ones() as usize;

                    if CS {
                        let c_curr = _mm512_maskz_compress_epi64(large, vals);
                        _mm512_storeu_si512(cur_write.add(*cur_write_cnt) as *mut __m512i, c_curr);
                        let c_next = _mm512_maskz_compress_epi64(small, vals);
                        _mm512_storeu_si512(
                            next_write.add(*next_write_cnt) as *mut __m512i,
                            c_next,
                        );
                    } else {
                        _mm512_mask_compressstoreu_epi64(
                            cur_write.add(*cur_write_cnt) as *mut i64,
                            large,
                            vals,
                        );
                        _mm512_mask_compressstoreu_epi64(
                            next_write.add(*next_write_cnt) as *mut i64,
                            small,
                            vals,
                        );
                    }
                    *cur_write_cnt += large_elems;
                    *next_write_cnt += small_elems;
                }
            }

            #[inline(always)]
            unsafe fn partition_slow<const MODE: usize>(
                vals: Self::Simd,
                len: Self::Simd,
                threshold: Self::Simd,
                pivot_pos: usize,
                cur_write: *mut $t,
                cur_write_cnt: &mut usize,
                next_write: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let in_range: u8 = len
                        .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                        .to_bitmask() as u8;

                    let small =
                        <Self as SimdElem<$t>>::small_mask::<MODE>(vals, threshold, pivot_pos)
                            as u8
                            & in_range;
                    let large: u8 = (!small) & in_range;
                    let vals: __m512i = transmute(vals);
                    let large_elems = large.count_ones() as usize;
                    let small_elems = small.count_ones() as usize;

                    if CS {
                        let c_curr = _mm512_maskz_compress_epi64(large, vals);
                        _mm512_storeu_si512(cur_write.add(*cur_write_cnt) as *mut __m512i, c_curr);
                        let c_next = _mm512_maskz_compress_epi64(small, vals);
                        _mm512_storeu_si512(
                            next_write.add(*next_write_cnt) as *mut __m512i,
                            c_next,
                        );
                    } else {
                        _mm512_mask_compressstoreu_epi64(
                            cur_write.add(*cur_write_cnt) as *mut i64,
                            large,
                            vals,
                        );
                        _mm512_mask_compressstoreu_epi64(
                            next_write.add(*next_write_cnt) as *mut i64,
                            small,
                            vals,
                        );
                    }
                    *cur_write_cnt += large_elems;
                    *next_write_cnt += small_elems;
                }
            }

            #[inline(always)]
            unsafe fn partition_fast_kv(
                keys: Self::Simd,
                vals: Self::Simd,
                threshold: Self::Simd,
                threshold_val: Self::Simd,
                _: usize,
                cur_keys: *mut $t,
                cur_vals: *mut $t,
                cur_write_cnt: &mut usize,
                next_keys: *mut $t,
                next_vals: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let small =
                        <Self as SimdElem<$t>>::small_mask_kv(keys, vals, threshold, threshold_val)
                            as u8;
                    let large: u8 = !small;
                    let keys: __m512i = transmute(keys);
                    let vals: __m512i = transmute(vals);
                    let large_elems = large.count_ones() as usize;
                    let small_elems = small.count_ones() as usize;

                    if CS {
                        _mm512_storeu_si512(
                            cur_keys.add(*cur_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi64(large, keys),
                        );
                        _mm512_storeu_si512(
                            cur_vals.add(*cur_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi64(large, vals),
                        );
                        _mm512_storeu_si512(
                            next_keys.add(*next_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi64(small, keys),
                        );
                        _mm512_storeu_si512(
                            next_vals.add(*next_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi64(small, vals),
                        );
                    } else {
                        _mm512_mask_compressstoreu_epi64(
                            cur_keys.add(*cur_write_cnt) as *mut i64,
                            large,
                            keys,
                        );
                        _mm512_mask_compressstoreu_epi64(
                            cur_vals.add(*cur_write_cnt) as *mut i64,
                            large,
                            vals,
                        );
                        _mm512_mask_compressstoreu_epi64(
                            next_keys.add(*next_write_cnt) as *mut i64,
                            small,
                            keys,
                        );
                        _mm512_mask_compressstoreu_epi64(
                            next_vals.add(*next_write_cnt) as *mut i64,
                            small,
                            vals,
                        );
                    }
                    *cur_write_cnt += large_elems;
                    *next_write_cnt += small_elems;
                }
            }

            #[inline(always)]
            unsafe fn partition_slow_kv(
                keys: Self::Simd,
                vals: Self::Simd,
                len: Self::Simd,
                threshold: Self::Simd,
                threshold_val: Self::Simd,
                _: usize,
                cur_keys: *mut $t,
                cur_vals: *mut $t,
                cur_write_cnt: &mut usize,
                next_keys: *mut $t,
                next_vals: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::x86_64::*;
                    use std::mem::transmute;

                    let in_range: u8 = len
                        .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                        .to_bitmask() as u8;

                    let small =
                        <Self as SimdElem<$t>>::small_mask_kv(keys, vals, threshold, threshold_val)
                            as u8
                            & in_range;
                    let large: u8 = (!small) & in_range;
                    let keys: __m512i = transmute(keys);
                    let vals: __m512i = transmute(vals);
                    let large_elems = large.count_ones() as usize;
                    let small_elems = small.count_ones() as usize;

                    if CS {
                        _mm512_storeu_si512(
                            cur_keys.add(*cur_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi64(large, keys),
                        );
                        _mm512_storeu_si512(
                            cur_vals.add(*cur_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi64(large, vals),
                        );
                        _mm512_storeu_si512(
                            next_keys.add(*next_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi64(small, keys),
                        );
                        _mm512_storeu_si512(
                            next_vals.add(*next_write_cnt) as *mut __m512i,
                            _mm512_maskz_compress_epi64(small, vals),
                        );
                    } else {
                        _mm512_mask_compressstoreu_epi64(
                            cur_keys.add(*cur_write_cnt) as *mut i64,
                            large,
                            keys,
                        );
                        _mm512_mask_compressstoreu_epi64(
                            cur_vals.add(*cur_write_cnt) as *mut i64,
                            large,
                            vals,
                        );
                        _mm512_mask_compressstoreu_epi64(
                            next_keys.add(*next_write_cnt) as *mut i64,
                            small,
                            keys,
                        );
                        _mm512_mask_compressstoreu_epi64(
                            next_vals.add(*next_write_cnt) as *mut i64,
                            small,
                            vals,
                        );
                    }
                    *cur_write_cnt += large_elems;
                    *next_write_cnt += small_elems;
                }
            }

            avx512_partition_multi!(
                $t,
                0xFFu8,
                u8,
                _mm512_maskz_compress_epi64,
                _mm512_mask_compressstoreu_epi64,
                i64
            );
            avx512_partition_3way!(
                $t,
                0xFFu8,
                u8,
                _mm512_maskz_compress_epi64,
                _mm512_mask_compressstoreu_epi64,
                i64,
                0xFFFF_FFFF
            );
        }
    };
}

// ───────────────────────────── NEON, 32-bit ─────────────────────────────

#[cfg(target_arch = "aarch64")]
macro_rules! impl_simd_elem_32_neon {
    ($t:ty, $simd:ty) => {
        unsafe impl SimdElem<$t> for Neon {
            const L: usize = 4;
            const MAX: $t = <$t>::MAX;
            type Simd = $simd;

            #[inline(always)]
            fn simd_min(a: $simd, b: $simd) -> $simd {
                a.min(b)
            }
            #[inline(always)]
            fn simd_eq_bitmask(a: $simd, b: $simd) -> u64 {
                a.simd_eq(b).to_bitmask() as u64
            }
            #[inline(always)]
            fn reduce_min(a: $simd) -> $t {
                a.to_array().into_iter().min().unwrap()
            }

            #[inline(always)]
            fn splat(v: $t) -> $simd {
                <$simd>::splat(v)
            }

            #[inline(always)]
            unsafe fn simd_from_slice(slice: &[$t]) -> $simd {
                unsafe { <$simd>::from(*(slice.as_ptr() as *const [$t; 4])) }
            }

            #[inline(always)]
            unsafe fn simd_from_ptr(ptr: *const $t) -> $simd {
                unsafe { <$simd>::from(*(ptr as *const [$t; 4])) }
            }

            #[inline(always)]
            fn simd_lt_bitmask(a: $simd, b: $simd) -> u64 {
                a.simd_lt(b).to_bitmask() as u64
            }

            #[inline(always)]
            fn lane_indices() -> $simd {
                <$simd>::from([0 as $t, 1, 2, 3])
            }

            #[inline(always)]
            fn from_usize(n: usize) -> $t {
                n as $t
            }

            #[inline(always)]
            fn wrapping_add_one(t: $t) -> $t {
                t.wrapping_add(1)
            }

            #[inline(always)]
            fn small_mask<const MODE: usize>(keys: $simd, threshold: $simd, rand: usize) -> u64 {
                let lanes = 0xFu64;

                if MODE == ONLY_PIVOTS_TO_CUR {
                    return ((keys).simd_lt(threshold).to_bitmask() as u64) & lanes;
                }

                if MODE == ONLY_PIVOTS_TO_NEXT {
                    let eq = (threshold.simd_eq(keys).to_bitmask() as u64);
                    return eq & lanes;
                }

                if MODE == SPLIT_PIVOTS_CUR_AND_NEXT {
                    let lt = (threshold.simd_gt(keys).to_bitmask() as u64);
                    let eq = (threshold.simd_eq(keys).to_bitmask() as u64);
                    return (lt | (eq & EQUAL_MASKS[rand % 16])) & lanes;
                }

                unreachable!();
            }

            #[inline(always)]
            fn small_mask_kv(
                keys: $simd,
                vals: $simd,
                threshold: $simd,
                threshold_val: $simd,
            ) -> u64 {
                let lanes = 0xFu64;
                let lt = threshold.simd_gt(keys).to_bitmask() as u64;
                let pv_lt = vals.simd_lt(threshold_val).to_bitmask() as u64;
                let eq = threshold.simd_eq(keys);
                if eq.any() {
                    (lt | (eq.to_bitmask() as u64 & pv_lt)) & lanes
                } else {
                    lt & lanes
                }
            }

            #[inline(always)]
            unsafe fn partition_fast<const MODE: usize>(
                vals: $simd,
                threshold: $simd,
                pivot_pos: usize,
                cur_write: *mut $t,
                cur_write_cnt: &mut usize,
                next_write: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::aarch64::*;
                    use std::mem::transmute;

                    let small: u8 =
                        <Self as SimdElem<$t>>::small_mask::<MODE>(vals, threshold, pivot_pos)
                            as u8;
                    let large: u8 = small ^ 0xF;
                    let v: uint8x16_t = transmute(vals);

                    let key = vld1q_u8(NEON_SHUF32[large as usize].as_ptr());
                    vst1q_u8(cur_write.add(*cur_write_cnt) as *mut u8, vqtbl1q_u8(v, key));
                    *cur_write_cnt += large.count_ones() as usize;

                    let key = vld1q_u8(NEON_SHUF32[small as usize].as_ptr());
                    vst1q_u8(
                        next_write.add(*next_write_cnt) as *mut u8,
                        vqtbl1q_u8(v, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            #[inline(always)]
            unsafe fn partition_slow<const MODE: usize>(
                vals: $simd,
                len: $simd,
                threshold: $simd,
                pivot_pos: usize,
                cur_write: *mut $t,
                cur_write_cnt: &mut usize,
                next_write: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::aarch64::*;
                    use std::mem::transmute;

                    let in_range: u8 = (len
                        .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                        .to_bitmask() as u8)
                        & 0xF;

                    let small: u8 =
                        <Self as SimdElem<$t>>::small_mask::<MODE>(vals, threshold, pivot_pos)
                            as u8
                            & in_range;
                    let large = (small ^ 0xF) & in_range;
                    let v: uint8x16_t = transmute(vals);

                    let key = vld1q_u8(NEON_SHUF32[large as usize].as_ptr());
                    vst1q_u8(cur_write.add(*cur_write_cnt) as *mut u8, vqtbl1q_u8(v, key));
                    *cur_write_cnt += large.count_ones() as usize;

                    let key = vld1q_u8(NEON_SHUF32[small as usize].as_ptr());
                    vst1q_u8(
                        next_write.add(*next_write_cnt) as *mut u8,
                        vqtbl1q_u8(v, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            #[inline(always)]
            unsafe fn partition_fast_kv(
                keys: $simd,
                vals: $simd,
                threshold: $simd,
                threshold_val: Self::Simd,
                _: usize,
                cur_keys: *mut $t,
                cur_vals: *mut $t,
                cur_write_cnt: &mut usize,
                next_keys: *mut $t,
                next_vals: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::aarch64::*;
                    use std::mem::transmute;

                    let small =
                        <Self as SimdElem<$t>>::small_mask_kv(keys, vals, threshold, threshold_val)
                            as u8;
                    let large: u8 = small ^ 0xF;
                    let k: uint8x16_t = transmute(keys);
                    let v: uint8x16_t = transmute(vals);

                    let key = vld1q_u8(NEON_SHUF32[large as usize].as_ptr());
                    vst1q_u8(cur_keys.add(*cur_write_cnt) as *mut u8, vqtbl1q_u8(k, key));
                    vst1q_u8(cur_vals.add(*cur_write_cnt) as *mut u8, vqtbl1q_u8(v, key));
                    *cur_write_cnt += large.count_ones() as usize;

                    let key = vld1q_u8(NEON_SHUF32[small as usize].as_ptr());
                    vst1q_u8(
                        next_keys.add(*next_write_cnt) as *mut u8,
                        vqtbl1q_u8(k, key),
                    );
                    vst1q_u8(
                        next_vals.add(*next_write_cnt) as *mut u8,
                        vqtbl1q_u8(v, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            #[inline(always)]
            unsafe fn partition_slow_kv(
                keys: $simd,
                vals: $simd,
                len: $simd,
                threshold: $simd,
                threshold_val: Self::Simd,
                _: usize,
                cur_keys: *mut $t,
                cur_vals: *mut $t,
                cur_write_cnt: &mut usize,
                next_keys: *mut $t,
                next_vals: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::aarch64::*;
                    use std::mem::transmute;

                    let in_range: u8 = (len
                        .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                        .to_bitmask() as u8)
                        & 0xF;

                    let small =
                        <Self as SimdElem<$t>>::small_mask_kv(keys, vals, threshold, threshold_val)
                            as u8
                            & in_range;

                    let large = (small ^ 0xF) & in_range;
                    let k: uint8x16_t = transmute(keys);
                    let v: uint8x16_t = transmute(vals);

                    let key = vld1q_u8(NEON_SHUF32[large as usize].as_ptr());
                    vst1q_u8(cur_keys.add(*cur_write_cnt) as *mut u8, vqtbl1q_u8(k, key));
                    vst1q_u8(cur_vals.add(*cur_write_cnt) as *mut u8, vqtbl1q_u8(v, key));
                    *cur_write_cnt += large.count_ones() as usize;

                    let key = vld1q_u8(NEON_SHUF32[small as usize].as_ptr());
                    vst1q_u8(
                        next_keys.add(*next_write_cnt) as *mut u8,
                        vqtbl1q_u8(k, key),
                    );
                    vst1q_u8(
                        next_vals.add(*next_write_cnt) as *mut u8,
                        vqtbl1q_u8(v, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            neon_partition_multi!($t, NEON_SHUF32, 0xFu8);
            neon_partition_3way!($t, NEON_SHUF32, 0xFu8, 0);
        }
    };
}

// ───────────────────────────── NEON, 64-bit ─────────────────────────────

#[cfg(target_arch = "aarch64")]
macro_rules! impl_simd_elem_64_neon {
    ($t:ty, $simd:ty) => {
        unsafe impl SimdElem<$t> for Neon {
            const L: usize = 2;
            const MAX: $t = <$t>::MAX;
            type Simd = $simd;

            #[inline(always)]
            fn simd_min(a: $simd, b: $simd) -> $simd {
                a.min(b)
            }
            #[inline(always)]
            fn simd_eq_bitmask(a: $simd, b: $simd) -> u64 {
                a.simd_eq(b).to_bitmask() as u64
            }
            #[inline(always)]
            fn reduce_min(a: $simd) -> $t {
                a.to_array().into_iter().min().unwrap()
            }

            #[inline(always)]
            fn splat(v: $t) -> $simd {
                <$simd>::splat(v)
            }

            #[inline(always)]
            unsafe fn simd_from_slice(slice: &[$t]) -> $simd {
                unsafe { <$simd>::from(*(slice.as_ptr() as *const [$t; 2])) }
            }

            #[inline(always)]
            unsafe fn simd_from_ptr(ptr: *const $t) -> $simd {
                unsafe { <$simd>::from(*(ptr as *const [$t; 2])) }
            }

            #[inline(always)]
            fn simd_lt_bitmask(a: $simd, b: $simd) -> u64 {
                a.simd_lt(b).to_bitmask() as u64
            }

            #[inline(always)]
            fn lane_indices() -> $simd {
                <$simd>::from([0 as $t, 1])
            }

            #[inline(always)]
            fn from_usize(n: usize) -> $t {
                n as $t
            }

            #[inline(always)]
            fn wrapping_add_one(t: $t) -> $t {
                t.wrapping_add(1)
            }

            #[inline(always)]
            fn small_mask<const MODE: usize>(keys: $simd, threshold: $simd, rand: usize) -> u64 {
                let lanes = 0xFu64;

                if MODE == ONLY_PIVOTS_TO_CUR {
                    return ((keys).simd_lt(threshold).to_bitmask() as u64) & lanes;
                }

                if MODE == ONLY_PIVOTS_TO_NEXT {
                    let eq = (threshold.simd_eq(keys).to_bitmask() as u64);
                    return eq & lanes;
                }

                if MODE == SPLIT_PIVOTS_CUR_AND_NEXT {
                    let lt = (threshold.simd_gt(keys).to_bitmask() as u64);
                    let eq = (threshold.simd_eq(keys).to_bitmask() as u64);
                    return (lt | (eq & EQUAL_MASKS[rand % 16])) & lanes;
                }

                if MODE == PIVOTS_LE {
                    return threshold.simd_le(keys).to_bitmask() as u64 & lanes;
                }

                if MODE == PIVOTS_LT {
                    return threshold.simd_lt(keys).to_bitmask() as u64 & lanes;
                }

                unreachable!();
            }

            #[inline(always)]
            fn small_mask_kv(
                keys: $simd,
                vals: $simd,
                threshold: $simd,
                threshold_val: $simd,
            ) -> u64 {
                let lanes = 0xFu64;
                let lt = threshold.simd_gt(keys).to_bitmask() as u64;
                let pv_lt = vals.simd_lt(threshold_val).to_bitmask() as u64;
                let eq = threshold.simd_eq(keys);
                if eq.any() {
                    (lt | (eq.to_bitmask() as u64 & pv_lt)) & lanes
                } else {
                    lt & lanes
                }
            }

            #[inline(always)]
            unsafe fn partition_fast<const MODE: usize>(
                vals: $simd,
                threshold: $simd,
                pivot_pos: usize,
                cur_write: *mut $t,
                cur_write_cnt: &mut usize,
                next_write: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::aarch64::*;
                    use std::mem::transmute;

                    let small =
                        <Self as SimdElem<$t>>::small_mask::<MODE>(vals, threshold, pivot_pos)
                            as u8;
                    let large: u8 = small ^ 0x3;
                    let v: uint8x16_t = transmute(vals);

                    let key = vld1q_u8(NEON_SHUF64[large as usize].as_ptr());
                    vst1q_u8(cur_write.add(*cur_write_cnt) as *mut u8, vqtbl1q_u8(v, key));
                    *cur_write_cnt += large.count_ones() as usize;

                    let key = vld1q_u8(NEON_SHUF64[small as usize].as_ptr());
                    vst1q_u8(
                        next_write.add(*next_write_cnt) as *mut u8,
                        vqtbl1q_u8(v, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            #[inline(always)]
            unsafe fn partition_slow<const MODE: usize>(
                vals: $simd,
                len: $simd,
                threshold: $simd,
                pivot_pos: usize,
                cur_write: *mut $t,
                cur_write_cnt: &mut usize,
                next_write: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::aarch64::*;
                    use std::mem::transmute;

                    let in_range: u8 = (len
                        .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                        .to_bitmask() as u8)
                        & 0x3;

                    let small =
                        <Self as SimdElem<$t>>::small_mask::<MODE>(vals, threshold, pivot_pos)
                            as u8
                            & in_range;
                    let large = (small ^ 0x3) & in_range;
                    let v: uint8x16_t = transmute(vals);

                    let key = vld1q_u8(NEON_SHUF64[large as usize].as_ptr());
                    vst1q_u8(cur_write.add(*cur_write_cnt) as *mut u8, vqtbl1q_u8(v, key));
                    *cur_write_cnt += large.count_ones() as usize;

                    let key = vld1q_u8(NEON_SHUF64[small as usize].as_ptr());
                    vst1q_u8(
                        next_write.add(*next_write_cnt) as *mut u8,
                        vqtbl1q_u8(v, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            #[inline(always)]
            unsafe fn partition_fast_kv(
                keys: $simd,
                vals: $simd,
                threshold: $simd,
                threshold_val: Self::Simd,
                _: usize,
                cur_keys: *mut $t,
                cur_vals: *mut $t,
                cur_write_cnt: &mut usize,
                next_keys: *mut $t,
                next_vals: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::aarch64::*;
                    use std::mem::transmute;

                    let small =
                        <Self as SimdElem<$t>>::small_mask_kv(keys, vals, threshold, threshold_val)
                            as u8;

                    let large: u8 = small ^ 0x3;
                    let k: uint8x16_t = transmute(keys);
                    let v: uint8x16_t = transmute(vals);

                    let key = vld1q_u8(NEON_SHUF64[large as usize].as_ptr());
                    vst1q_u8(cur_keys.add(*cur_write_cnt) as *mut u8, vqtbl1q_u8(k, key));
                    vst1q_u8(cur_vals.add(*cur_write_cnt) as *mut u8, vqtbl1q_u8(v, key));
                    *cur_write_cnt += large.count_ones() as usize;

                    let key = vld1q_u8(NEON_SHUF64[small as usize].as_ptr());
                    vst1q_u8(
                        next_keys.add(*next_write_cnt) as *mut u8,
                        vqtbl1q_u8(k, key),
                    );
                    vst1q_u8(
                        next_vals.add(*next_write_cnt) as *mut u8,
                        vqtbl1q_u8(v, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            #[inline(always)]
            unsafe fn partition_slow_kv(
                keys: $simd,
                vals: $simd,
                len: $simd,
                threshold: $simd,
                threshold_val: Self::Simd,
                _: usize,
                cur_keys: *mut $t,
                cur_vals: *mut $t,
                cur_write_cnt: &mut usize,
                next_keys: *mut $t,
                next_vals: *mut $t,
                next_write_cnt: &mut usize,
            ) {
                unsafe {
                    use core::arch::aarch64::*;
                    use std::mem::transmute;

                    let in_range: u8 = (len
                        .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                        .to_bitmask() as u8)
                        & 0x3;

                    let small =
                        <Self as SimdElem<$t>>::small_mask_kv(keys, vals, threshold, threshold_val)
                            as u8
                            & in_range;
                    let large = (small ^ 0x3) & in_range;
                    let k: uint8x16_t = transmute(keys);
                    let v: uint8x16_t = transmute(vals);

                    let key = vld1q_u8(NEON_SHUF64[large as usize].as_ptr());
                    vst1q_u8(cur_keys.add(*cur_write_cnt) as *mut u8, vqtbl1q_u8(k, key));
                    vst1q_u8(cur_vals.add(*cur_write_cnt) as *mut u8, vqtbl1q_u8(v, key));
                    *cur_write_cnt += large.count_ones() as usize;

                    let key = vld1q_u8(NEON_SHUF64[small as usize].as_ptr());
                    vst1q_u8(
                        next_keys.add(*next_write_cnt) as *mut u8,
                        vqtbl1q_u8(k, key),
                    );
                    vst1q_u8(
                        next_vals.add(*next_write_cnt) as *mut u8,
                        vqtbl1q_u8(v, key),
                    );
                    *next_write_cnt += small.count_ones() as usize;
                }
            }

            neon_partition_multi!($t, NEON_SHUF64, 0x3u8);
            neon_partition_3way!($t, NEON_SHUF64, 0x3u8, 0xFFFF_FFFF);
        }
    };
}

#[cfg(target_feature = "avx2")]
macro_rules! avx2_partition_3way {
    ($t:ty, $shuf:ident, $full:expr, $mt:ty, $low:expr) => {
        #[inline(always)]
        unsafe fn partition_3way_fast<const MASK: bool>(
            vals: Self::Simd,
            pivot: Self::Simd,
            lt_write: *mut $t,
            lt_cnt: &mut usize,
            eq_write: *mut $t,
            eq_cnt: &mut usize,
            gt_write: *mut $t,
            gt_cnt: &mut usize,
        ) {
            const { assert!(!MASK || $low as u64 != 0) };

            unsafe {
                use core::arch::x86_64::*;
                use std::mem::transmute;

                let cv = if MASK {
                    vals | <Self as SimdElem<$t>>::splat($low as $t)
                } else {
                    vals
                };
                let lt = (pivot.simd_gt(cv).to_bitmask() as $mt) & $full;
                let eq = (pivot.simd_eq(cv).to_bitmask() as $mt) & $full;
                let gt = !(lt | eq) & $full;
                let v: __m256i = transmute(vals);
                let put = |m: $mt, w: *mut $t, c: &mut usize| {
                    // table index = lanes to drop
                    let key: __m256i = transmute($shuf[((!m) & $full) as usize]);
                    _mm256_storeu_si256(
                        w.add(*c) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(v, key),
                    );
                    *c += m.count_ones() as usize;
                };
                put(lt, lt_write, lt_cnt);
                put(eq, eq_write, eq_cnt);
                put(gt, gt_write, gt_cnt);
            }
        }

        #[inline(always)]
        unsafe fn partition_3way_slow<const MASK: bool>(
            vals: Self::Simd,
            len: Self::Simd,
            pivot: Self::Simd,
            lt_write: *mut $t,
            lt_cnt: &mut usize,
            eq_write: *mut $t,
            eq_cnt: &mut usize,
            gt_write: *mut $t,
            gt_cnt: &mut usize,
        ) {
            const { assert!(!MASK || $low as u64 != 0) };

            unsafe {
                use core::arch::x86_64::*;
                use std::mem::transmute;

                let in_range = (len
                    .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                    .to_bitmask() as $mt)
                    & $full;

                let cv = if MASK {
                    vals | <Self as SimdElem<$t>>::splat($low as $t)
                } else {
                    vals
                };
                let lt = (pivot.simd_gt(cv).to_bitmask() as $mt) & in_range;
                let eq = (pivot.simd_eq(cv).to_bitmask() as $mt) & in_range;
                let gt = !(lt | eq) & in_range;
                let v: __m256i = transmute(vals);
                let put = |m: $mt, w: *mut $t, c: &mut usize| {
                    let key: __m256i = transmute($shuf[((!m) & $full) as usize]);
                    _mm256_storeu_si256(
                        w.add(*c) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(v, key),
                    );
                    *c += m.count_ones() as usize;
                };
                put(lt, lt_write, lt_cnt);
                put(eq, eq_write, eq_cnt);
                put(gt, gt_write, gt_cnt);
            }
        }
    };
}

#[cfg(target_feature = "avx512f")]
macro_rules! avx512_partition_3way {
    ($t:ty, $full:expr, $mt:ty, $cz:ident, $cs:ident, $ct:ty, $low:expr) => {
        #[inline(always)]
        unsafe fn partition_3way_fast<const MASK: bool>(
            vals: Self::Simd,
            pivot: Self::Simd,
            lt_write: *mut $t,
            lt_cnt: &mut usize,
            eq_write: *mut $t,
            eq_cnt: &mut usize,
            gt_write: *mut $t,
            gt_cnt: &mut usize,
        ) {
            const { assert!(!MASK || $low as u64 != 0) };
            unsafe {
                use core::arch::x86_64::*;
                use std::mem::transmute;

                let cv = if MASK {
                    vals | <Self as SimdElem<$t>>::splat($low as $t)
                } else {
                    vals
                };
                let lt = (pivot.simd_gt(cv).to_bitmask() as $mt) & $full;
                let eq = (pivot.simd_eq(cv).to_bitmask() as $mt) & $full;

                let gt = !(lt | eq) & $full;
                let v: __m512i = transmute(vals);
                let put = |m: $mt, w: *mut $t, c: &mut usize| {
                    let dst = w.add(*c);
                    if CS {
                        _mm512_storeu_si512(dst as *mut __m512i, $cz(m, v));
                    } else {
                        $cs(dst as *mut $ct, m, v);
                    }
                    *c += m.count_ones() as usize;
                };
                put(lt, lt_write, lt_cnt);
                put(eq, eq_write, eq_cnt);
                put(gt, gt_write, gt_cnt);
            }
        }

        #[inline(always)]
        unsafe fn partition_3way_slow<const MASK: bool>(
            vals: Self::Simd,
            len: Self::Simd,
            pivot: Self::Simd,
            lt_write: *mut $t,
            lt_cnt: &mut usize,
            eq_write: *mut $t,
            eq_cnt: &mut usize,
            gt_write: *mut $t,
            gt_cnt: &mut usize,
        ) {
            const { assert!(!MASK || $low as u64 != 0) };

            unsafe {
                use core::arch::x86_64::*;
                use std::mem::transmute;

                let in_range = (len
                    .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                    .to_bitmask() as $mt)
                    & $full;

                let cv = if MASK {
                    vals | <Self as SimdElem<$t>>::splat($low as $t)
                } else {
                    vals
                };
                let lt = (pivot.simd_gt(cv).to_bitmask() as $mt) & in_range;
                let eq = (pivot.simd_eq(cv).to_bitmask() as $mt) & in_range;
                let gt = !(lt | eq) & in_range;
                let v: __m512i = transmute(vals);
                let put = |m: $mt, w: *mut $t, c: &mut usize| {
                    let dst = w.add(*c);
                    if CS {
                        _mm512_storeu_si512(dst as *mut __m512i, $cz(m, v));
                    } else {
                        $cs(dst as *mut $ct, m, v);
                    }
                    *c += m.count_ones() as usize;
                };
                put(lt, lt_write, lt_cnt);
                put(eq, eq_write, eq_cnt);
                put(gt, gt_write, gt_cnt);
            }
        }
    };
}

#[cfg(target_arch = "aarch64")]
macro_rules! neon_partition_3way {
    ($t:ty, $shuf:ident, $full:expr, $low:expr) => {
        #[inline(always)]
        unsafe fn partition_3way_fast<const MASK: bool>(
            vals: Self::Simd,
            pivot: Self::Simd,
            lt_write: *mut $t,
            lt_cnt: &mut usize,
            eq_write: *mut $t,
            eq_cnt: &mut usize,
            gt_write: *mut $t,
            gt_cnt: &mut usize,
        ) {
            const { assert!(!MASK || $low as u64 != 0) };

            unsafe {
                use core::arch::aarch64::*;
                use std::mem::transmute;

                let cv = if MASK {
                    vals | <Self as SimdElem<$t>>::splat($low as $t)
                } else {
                    vals
                };
                let lt = (pivot.simd_gt(cv).to_bitmask() as u8) & $full;
                let eq = (pivot.simd_eq(cv).to_bitmask() as u8) & $full;
                let gt = !(lt | eq) & $full;
                let v: uint8x16_t = transmute(vals);
                let put = |m: u8, w: *mut $t, c: &mut usize| {
                    // table index = lanes to keep
                    let key = vld1q_u8($shuf[m as usize].as_ptr());
                    vst1q_u8(w.add(*c) as *mut u8, vqtbl1q_u8(v, key));
                    *c += m.count_ones() as usize;
                };
                put(lt, lt_write, lt_cnt);
                put(eq, eq_write, eq_cnt);
                put(gt, gt_write, gt_cnt);
            }
        }

        #[inline(always)]
        unsafe fn partition_3way_slow<const MASK: bool>(
            vals: Self::Simd,
            len: Self::Simd,
            pivot: Self::Simd,
            lt_write: *mut $t,
            lt_cnt: &mut usize,
            eq_write: *mut $t,
            eq_cnt: &mut usize,
            gt_write: *mut $t,
            gt_cnt: &mut usize,
        ) {
            const { assert!(!MASK || $low as u64 != 0) };

            unsafe {
                use core::arch::aarch64::*;
                use std::mem::transmute;

                let in_range = (len
                    .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                    .to_bitmask() as u8)
                    & $full;

                let cv = if MASK {
                    vals | <Self as SimdElem<$t>>::splat($low as $t)
                } else {
                    vals
                };
                let lt = (pivot.simd_gt(cv).to_bitmask() as u8) & in_range;
                let eq = (pivot.simd_eq(cv).to_bitmask() as u8) & in_range;
                let gt = !(lt | eq) & in_range;
                let v: uint8x16_t = transmute(vals);
                let put = |m: u8, w: *mut $t, c: &mut usize| {
                    let key = vld1q_u8($shuf[m as usize].as_ptr());
                    vst1q_u8(w.add(*c) as *mut u8, vqtbl1q_u8(v, key));
                    *c += m.count_ones() as usize;
                };
                put(lt, lt_write, lt_cnt);
                put(eq, eq_write, eq_cnt);
                put(gt, gt_write, gt_cnt);
            }
        }
    };
}

/// Multiway partition for avx2, DESCENDING buckets:
/// bucket 0 holds the largest elements, bucket K-1 the smallest.
/// `pivots` must be sorted descending (pivots[0] is the largest), len K-1, splatted.
/// Bucket b = (x > pivots[b]) & !(x > pivots[b-1]); lanes equal to a pivot
/// are split between the two adjacent buckets by EQUAL_MASKS[rand % 16].
/// Each writes[b] needs >= L elements of slack (full 16-byte store).
#[cfg(target_feature = "avx2")]
macro_rules! avx2_partition_multi {
    ($t:ty, $shuf:ident, $full:expr, $mt:ty) => {
        #[inline(always)]
        unsafe fn partition_multi_fast<const K: usize, const MODE: usize>(
            vals: Self::Simd,
            pivots: &[Self::Simd],
            writes: &mut [*mut $t; K],
            cnts: &mut [usize; K],
        ) {
            unsafe {
                use core::arch::x86_64::*;
                use std::mem::transmute;

                debug_assert_eq!(pivots.len() + 1, K);

                let above = |p: Self::Simd| -> $mt {
                    if MODE == ABOVE_GT {
                        (vals.simd_gt(p).to_bitmask() as $mt) & $full
                    } else {
                        (vals.simd_ge(p).to_bitmask() as $mt) & $full
                    }
                };
                let v: __m256i = transmute(vals);

                let mut prev: $mt = 0;
                for b in 0..K {
                    let next: $mt = if b + 1 < K { above(pivots[b]) } else { $full };
                    let m = next & !prev;
                    let key: __m256i = transmute($shuf[((!m) & $full) as usize]);
                    _mm256_storeu_si256(
                        writes[b].add(cnts[b]) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(v, key),
                    );
                    cnts[b] += m.count_ones() as usize;
                    prev = next;
                }
            }
        }

        #[inline(always)]
        unsafe fn partition_multi_slow<const K: usize>(
            vals: Self::Simd,
            len: Self::Simd,
            pivots: &[Self::Simd],
            rand: usize,
            writes: &mut [*mut $t; K],
            cnts: &mut [usize; K],
        ) {
            unsafe {
                use core::arch::x86_64::*;
                use std::mem::transmute;

                debug_assert_eq!(pivots.len() + 1, K);
                let in_range: $mt = (len
                    .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                    .to_bitmask() as $mt)
                    & $full;
                let tie: $mt = (EQUAL_MASKS[rand % 16] as $mt) & $full;
                let above = |p: Self::Simd| -> $mt {
                    let gt = (vals.simd_gt(p).to_bitmask() as $mt) & $full;
                    let eq = (vals.simd_eq(p).to_bitmask() as $mt) & $full;
                    gt | (eq & tie)
                };
                let v: __m256i = transmute(vals);

                let mut prev: $mt = 0;
                for b in 0..K {
                    let next: $mt = if b + 1 < K { above(pivots[b]) } else { $full };
                    let m = next & !prev & in_range;
                    let key: __m256i = transmute($shuf[((!m) & $full) as usize]);
                    _mm256_storeu_si256(
                        writes[b].add(cnts[b]) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(v, key),
                    );
                    cnts[b] += m.count_ones() as usize;
                    prev = next;
                }
            }
        }

        #[inline(always)]
        unsafe fn partition_radix_fast<const B: usize>(
            flip: Self::Simd,
            shift: Self::Simd,
            mask: Self::Simd,
            vals: Self::Simd,
            writes: &mut [*mut $t],
            cnts: &mut [usize],
        ) {
            unsafe {
                use core::arch::x86_64::*;
                use std::mem::transmute;

                let indices = ((vals ^ flip) >> shift) & mask;
                let v: __m256i = transmute(vals);

                for b in 0..(1usize << B) {
                    let m = (indices.simd_eq(Self::splat(b as $t)).to_bitmask() as $mt) & $full;
                    // table index = lanes to drop
                    let key: __m256i = transmute($shuf[((!m) & $full) as usize]);
                    _mm256_storeu_si256(
                        writes[b].add(cnts[b]) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(v, key),
                    );
                    cnts[b] += m.count_ones() as usize;
                }
            }
        }

        #[inline(always)]
        unsafe fn partition_radix_slow<const B: usize>(
            flip: Self::Simd,
            shift: Self::Simd,
            mask: Self::Simd,
            vals: Self::Simd,
            len: Self::Simd,
            writes: &mut [*mut $t],
            cnts: &mut [usize],
        ) {
            unsafe {
                use core::arch::x86_64::*;
                use std::mem::transmute;

                let in_range = (len
                    .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                    .to_bitmask() as $mt)
                    & $full;
                let indices = ((vals ^ flip) >> shift) & mask;
                let v: __m256i = transmute(vals);

                for b in 0..(1usize << B) {
                    let m = (indices.simd_eq(Self::splat(b as $t)).to_bitmask() as $mt) & in_range;
                    let key: __m256i = transmute($shuf[((!m) & $full) as usize]);
                    _mm256_storeu_si256(
                        writes[b].add(cnts[b]) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(v, key),
                    );
                    cnts[b] += m.count_ones() as usize;
                }
            }
        }
    };
}

/// Multiway partition for avx512, DESCENDING buckets:
/// bucket 0 holds the largest elements, bucket K-1 the smallest.
/// `pivots` must be sorted descending (pivots[0] is the largest), len K-1, splatted.
/// Bucket b = (x > pivots[b]) & !(x > pivots[b-1]); lanes equal to a pivot
/// are split between the two adjacent buckets by EQUAL_MASKS[rand % 16].
/// Each writes[b] needs >= L elements of slack (full 16-byte store).
#[cfg(target_feature = "avx512f")]
macro_rules! avx512_partition_multi {
    // $mt: u16 (32-bit) or u8 (64-bit); $cz/$cs: compress intrinsics; $ct: i32/i64
    ($t:ty, $full:expr, $mt:ty, $cz:ident, $cs:ident, $ct:ty) => {
        #[inline(always)]
        unsafe fn partition_multi_fast<const K: usize, const MODE: usize>(
            vals: Self::Simd,
            pivots: &[Self::Simd],
            writes: &mut [*mut $t; K],
            cnts: &mut [usize; K],
        ) {
            unsafe {
                use core::arch::x86_64::*;
                use std::mem::transmute;

                debug_assert_eq!(pivots.len() + 1, K);

                let above = |p: Self::Simd| -> $mt {
                    if MODE == ABOVE_GT {
                        (vals.simd_gt(p).to_bitmask() as $mt) & $full
                    } else {
                        (vals.simd_ge(p).to_bitmask() as $mt) & $full
                    }
                };
                let v: __m512i = transmute(vals);

                let mut prev: $mt = 0;
                for b in 0..K {
                    let next: $mt = if b + 1 < K { above(pivots[b]) } else { $full };
                    let m = next & !prev;
                    let dst = writes[b].add(cnts[b]);
                    if CS {
                        _mm512_storeu_si512(dst as *mut __m512i, $cz(m, v));
                    } else {
                        $cs(dst as *mut $ct, m, v);
                    }
                    cnts[b] += m.count_ones() as usize;
                    prev = next;
                }
            }
        }

        #[inline(always)]
        unsafe fn partition_multi_slow<const K: usize>(
            vals: Self::Simd,
            len: Self::Simd,
            pivots: &[Self::Simd],
            rand: usize,
            writes: &mut [*mut $t; K],
            cnts: &mut [usize; K],
        ) {
            unsafe {
                use core::arch::x86_64::*;
                use std::mem::transmute;

                debug_assert_eq!(pivots.len() + 1, K);
                let in_range: $mt = (len
                    .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                    .to_bitmask() as $mt)
                    & $full;
                let tie: $mt = (EQUAL_MASKS[rand % 16] as $mt) & $full;
                let above = |p: Self::Simd| -> $mt {
                    let gt = (vals.simd_gt(p).to_bitmask() as $mt) & $full;
                    let eq = (vals.simd_eq(p).to_bitmask() as $mt) & $full;
                    gt | (eq & tie)
                };
                let v: __m512i = transmute(vals);

                let mut prev: $mt = 0;
                for b in 0..K {
                    let next: $mt = if b + 1 < K { above(pivots[b]) } else { $full };
                    let m = next & !prev & in_range;
                    let dst = writes[b].add(cnts[b]);
                    if CS {
                        _mm512_storeu_si512(dst as *mut __m512i, $cz(m, v));
                    } else {
                        $cs(dst as *mut $ct, m, v);
                    }
                    cnts[b] += m.count_ones() as usize;
                    prev = next;
                }
            }
        }

        #[inline(always)]
        unsafe fn partition_radix_fast<const B: usize>(
            flip: Self::Simd,
            shift: Self::Simd,
            mask: Self::Simd,
            vals: Self::Simd,
            writes: &mut [*mut $t],
            cnts: &mut [usize],
        ) {
            unsafe {
                use core::arch::x86_64::*;
                use std::mem::transmute;

                let indices = ((vals ^ flip) >> shift) & mask;
                let v: __m512i = transmute(vals);

                for b in 0..(1usize << B) {
                    let m = (indices.simd_eq(Self::splat(b as $t)).to_bitmask() as $mt) & $full;
                    let dst = writes[b].add(cnts[b]);
                    if CS {
                        _mm512_storeu_si512(dst as *mut __m512i, $cz(m, v));
                    } else {
                        $cs(dst as *mut $ct, m, v);
                    }
                    cnts[b] += m.count_ones() as usize;
                }
            }
        }

        #[inline(always)]
        unsafe fn partition_radix_slow<const B: usize>(
            flip: Self::Simd,
            shift: Self::Simd,
            mask: Self::Simd,
            vals: Self::Simd,
            len: Self::Simd,
            writes: &mut [*mut $t],
            cnts: &mut [usize],
        ) {
            unsafe {
                use core::arch::x86_64::*;
                use std::mem::transmute;

                let in_range = (len
                    .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                    .to_bitmask() as $mt)
                    & $full;
                let indices = ((vals ^ flip) >> shift) & mask;
                let v: __m512i = transmute(vals);

                for b in 0..(1usize << B) {
                    let m = (indices.simd_eq(Self::splat(b as $t)).to_bitmask() as $mt) & in_range;
                    let dst = writes[b].add(cnts[b]);
                    if CS {
                        _mm512_storeu_si512(dst as *mut __m512i, $cz(m, v));
                    } else {
                        $cs(dst as *mut $ct, m, v);
                    }
                    cnts[b] += m.count_ones() as usize;
                }
            }
        }
    };
}

/// Multiway partition for NEON, DESCENDING buckets:
/// bucket 0 holds the largest elements, bucket K-1 the smallest.
/// `pivots` must be sorted descending (pivots[0] is the largest), len K-1, splatted.
/// Bucket b = (x > pivots[b]) & !(x > pivots[b-1]); lanes equal to a pivot
/// are split between the two adjacent buckets by EQUAL_MASKS[rand % 16].
/// Each writes[b] needs >= L elements of slack (full 16-byte store).
#[cfg(target_arch = "aarch64")]
macro_rules! neon_partition_multi {
    ($t:ty, $shuf:ident, $full:expr) => {
        #[inline(always)]
        unsafe fn partition_multi_fast<const K: usize, const MODE: usize>(
            vals: Self::Simd,
            pivots: &[Self::Simd],
            writes: &mut [*mut $t; K],
            cnts: &mut [usize; K],
        ) {
            unsafe {
                use core::arch::aarch64::*;
                use std::mem::transmute;

                debug_assert_eq!(pivots.len() + 1, K);

                // Bit i = lane i is above pivot p (greater, or equal and picked by tie).
                let above = |p: Self::Simd| -> u8 {
                    if MODE == ABOVE_GT {
                        (vals.simd_gt(p).to_bitmask() as u8) & $full
                    } else {
                        (vals.simd_ge(p).to_bitmask() as u8) & $full
                    }
                };
                let v: uint8x16_t = transmute(vals);

                let mut prev: u8 = 0;
                for b in 0..K {
                    let next: u8 = if b + 1 < K { above(pivots[b]) } else { $full };
                    let m = next & !prev;
                    let key = vld1q_u8($shuf[m as usize].as_ptr());
                    vst1q_u8(writes[b].add(cnts[b]) as *mut u8, vqtbl1q_u8(v, key));
                    cnts[b] += m.count_ones() as usize;
                    prev = next;
                }
            }
        }

        #[inline(always)]
        unsafe fn partition_multi_slow<const K: usize>(
            vals: Self::Simd,
            len: Self::Simd,
            pivots: &[Self::Simd],
            rand: usize,
            writes: &mut [*mut $t; K],
            cnts: &mut [usize; K],
        ) {
            unsafe {
                use core::arch::aarch64::*;
                use std::mem::transmute;

                debug_assert_eq!(pivots.len() + 1, K);
                let in_range: u8 = (len
                    .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                    .to_bitmask() as u8)
                    & $full;
                let tie: u8 = (EQUAL_MASKS[rand % 16] as u8) & $full;
                let above = |p: Self::Simd| -> u8 {
                    let gt = (vals.simd_gt(p).to_bitmask() as u8) & $full;
                    let eq = (vals.simd_eq(p).to_bitmask() as u8) & $full;
                    gt | (eq & tie)
                };
                let v: uint8x16_t = transmute(vals);

                let mut prev: u8 = 0;
                for b in 0..K {
                    let next: u8 = if b + 1 < K { above(pivots[b]) } else { $full };
                    let m = next & !prev & in_range;
                    let key = vld1q_u8($shuf[m as usize].as_ptr());
                    vst1q_u8(writes[b].add(cnts[b]) as *mut u8, vqtbl1q_u8(v, key));
                    cnts[b] += m.count_ones() as usize;
                    prev = next;
                }
            }
        }

        #[inline(always)]
        unsafe fn partition_radix_fast<const B: usize>(
            flip: Self::Simd,
            shift: Self::Simd,
            mask: Self::Simd,
            vals: Self::Simd,
            writes: &mut [*mut $t],
            cnts: &mut [usize],
        ) {
            unsafe {
                use core::arch::aarch64::*;
                use std::mem::transmute;

                // Contains the bucket index for each buckets destination
                let indices = ((vals ^ flip) >> shift) & mask;

                let num_buckets = 2usize.pow(B as u32);

                let v: uint8x16_t = transmute(vals);
                for b in 0..num_buckets {
                    let b_mask = Self::splat(b as $t);
                    let bucket_mask = indices.simd_eq(b_mask).to_bitmask() as u8;
                    let key = vld1q_u8($shuf[bucket_mask as usize].as_ptr());
                    vst1q_u8(writes[b].add(cnts[b]) as *mut u8, vqtbl1q_u8(v, key));
                    cnts[b] += bucket_mask.count_ones() as usize;
                }
            }
        }

        #[inline(always)]
        unsafe fn partition_radix_slow<const B: usize>(
            flip: Self::Simd,
            shift: Self::Simd,
            mask: Self::Simd,
            vals: Self::Simd,
            len: Self::Simd,
            writes: &mut [*mut $t],
            cnts: &mut [usize],
        ) {
            unsafe {
                use core::arch::aarch64::*;
                use std::mem::transmute;

                let in_range: u8 = (len
                    .simd_gt(<Self as SimdElem<$t>>::lane_indices())
                    .to_bitmask() as u8)
                    & $full;

                // Contains the bucket index for each buckets destination
                let indices = ((vals ^ flip) >> shift) & mask;

                let num_buckets = 2usize.pow(B as u32);

                let v: uint8x16_t = transmute(vals);
                for b in 0..num_buckets {
                    let b_mask = Self::splat(b as $t);
                    let bucket_mask = indices.simd_eq(b_mask).to_bitmask() as u8 & in_range;
                    let key = vld1q_u8($shuf[bucket_mask as usize].as_ptr());
                    vst1q_u8(writes[b].add(cnts[b]) as *mut u8, vqtbl1q_u8(v, key));
                    cnts[b] += bucket_mask.count_ones() as usize;
                }
            }
        }
    };
}

#[cfg(target_feature = "avx2")]
impl_simd_elem_32!(i32, wide::i32x8);
#[cfg(target_feature = "avx2")]
impl_simd_elem_32!(u32, wide::u32x8);
#[cfg(target_feature = "avx2")]
impl_simd_elem_64!(i64, wide::i64x4);
#[cfg(target_feature = "avx2")]
impl_simd_elem_64!(u64, wide::u64x4);

#[cfg(target_feature = "avx512f")]
impl_simd_elem_32_avx512!(i32, wide::i32x16);
#[cfg(target_feature = "avx512f")]
impl_simd_elem_32_avx512!(u32, wide::u32x16);
// #[cfg(target_feature = "avx512f")]
// impl_simd_elem_64_avx512!(i64, wide::i64x8);
// #[cfg(target_feature = "avx512f")]
// impl_simd_elem_64_avx512!(u64, wide::u64x8);

#[cfg(target_feature = "avx512f")]
impl_simd_elem_64_avx512!(i64, wide::i64x8, _mm512_min_epi64);
#[cfg(target_feature = "avx512f")]
impl_simd_elem_64_avx512!(u64, wide::u64x8, _mm512_min_epu64);

#[cfg(target_arch = "aarch64")]
impl_simd_elem_32_neon!(i32, wide::i32x4);
#[cfg(target_arch = "aarch64")]
impl_simd_elem_32_neon!(u32, wide::u32x4);
#[cfg(target_arch = "aarch64")]
impl_simd_elem_64_neon!(i64, wide::i64x2);
#[cfg(target_arch = "aarch64")]
impl_simd_elem_64_neon!(u64, wide::u64x2);

const fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Mask with one selected lane in every adjacent pair.
const fn balanced(x: u64) -> u64 {
    let even = x & 0x5555_5555_5555_5555;
    even | ((!even & 0x5555_5555_5555_5555) << 1)
}

const fn build<const N: usize>() -> [u64; N] {
    let mut t = [0u64; N];
    let mut s = 0x1234_5678_9ABC_DEF0u64;
    let mut i = 0;
    while i < N {
        s = mix(s);
        t[i] = balanced(s);
        i += 1;
    }
    t
}

static EQUAL_MASKS: [u64; 16] = build::<16>();

/// For each of 256 masks of which elements are different than their predecessor,
/// a shuffle that sends those new elements to the beginning.
#[rustfmt::skip]
#[cfg(target_feature = "avx2")]
pub(crate) const UNIQSHUF32: [[i32; 8]; 256] = unsafe {transmute([
0,1,2,3,4,5,6,7,
1,2,3,4,5,6,7,0,
0,2,3,4,5,6,7,0,
2,3,4,5,6,7,0,0,
0,1,3,4,5,6,7,0,
1,3,4,5,6,7,0,0,
0,3,4,5,6,7,0,0,
3,4,5,6,7,0,0,0,
0,1,2,4,5,6,7,0,
1,2,4,5,6,7,0,0,
0,2,4,5,6,7,0,0,
2,4,5,6,7,0,0,0,
0,1,4,5,6,7,0,0,
1,4,5,6,7,0,0,0,
0,4,5,6,7,0,0,0,
4,5,6,7,0,0,0,0,
0,1,2,3,5,6,7,0,
1,2,3,5,6,7,0,0,
0,2,3,5,6,7,0,0,
2,3,5,6,7,0,0,0,
0,1,3,5,6,7,0,0,
1,3,5,6,7,0,0,0,
0,3,5,6,7,0,0,0,
3,5,6,7,0,0,0,0,
0,1,2,5,6,7,0,0,
1,2,5,6,7,0,0,0,
0,2,5,6,7,0,0,0,
2,5,6,7,0,0,0,0,
0,1,5,6,7,0,0,0,
1,5,6,7,0,0,0,0,
0,5,6,7,0,0,0,0,
5,6,7,0,0,0,0,0,
0,1,2,3,4,6,7,0,
1,2,3,4,6,7,0,0,
0,2,3,4,6,7,0,0,
2,3,4,6,7,0,0,0,
0,1,3,4,6,7,0,0,
1,3,4,6,7,0,0,0,
0,3,4,6,7,0,0,0,
3,4,6,7,0,0,0,0,
0,1,2,4,6,7,0,0,
1,2,4,6,7,0,0,0,
0,2,4,6,7,0,0,0,
2,4,6,7,0,0,0,0,
0,1,4,6,7,0,0,0,
1,4,6,7,0,0,0,0,
0,4,6,7,0,0,0,0,
4,6,7,0,0,0,0,0,
0,1,2,3,6,7,0,0,
1,2,3,6,7,0,0,0,
0,2,3,6,7,0,0,0,
2,3,6,7,0,0,0,0,
0,1,3,6,7,0,0,0,
1,3,6,7,0,0,0,0,
0,3,6,7,0,0,0,0,
3,6,7,0,0,0,0,0,
0,1,2,6,7,0,0,0,
1,2,6,7,0,0,0,0,
0,2,6,7,0,0,0,0,
2,6,7,0,0,0,0,0,
0,1,6,7,0,0,0,0,
1,6,7,0,0,0,0,0,
0,6,7,0,0,0,0,0,
6,7,0,0,0,0,0,0,
0,1,2,3,4,5,7,0,
1,2,3,4,5,7,0,0,
0,2,3,4,5,7,0,0,
2,3,4,5,7,0,0,0,
0,1,3,4,5,7,0,0,
1,3,4,5,7,0,0,0,
0,3,4,5,7,0,0,0,
3,4,5,7,0,0,0,0,
0,1,2,4,5,7,0,0,
1,2,4,5,7,0,0,0,
0,2,4,5,7,0,0,0,
2,4,5,7,0,0,0,0,
0,1,4,5,7,0,0,0,
1,4,5,7,0,0,0,0,
0,4,5,7,0,0,0,0,
4,5,7,0,0,0,0,0,
0,1,2,3,5,7,0,0,
1,2,3,5,7,0,0,0,
0,2,3,5,7,0,0,0,
2,3,5,7,0,0,0,0,
0,1,3,5,7,0,0,0,
1,3,5,7,0,0,0,0,
0,3,5,7,0,0,0,0,
3,5,7,0,0,0,0,0,
0,1,2,5,7,0,0,0,
1,2,5,7,0,0,0,0,
0,2,5,7,0,0,0,0,
2,5,7,0,0,0,0,0,
0,1,5,7,0,0,0,0,
1,5,7,0,0,0,0,0,
0,5,7,0,0,0,0,0,
5,7,0,0,0,0,0,0,
0,1,2,3,4,7,0,0,
1,2,3,4,7,0,0,0,
0,2,3,4,7,0,0,0,
2,3,4,7,0,0,0,0,
0,1,3,4,7,0,0,0,
1,3,4,7,0,0,0,0,
0,3,4,7,0,0,0,0,
3,4,7,0,0,0,0,0,
0,1,2,4,7,0,0,0,
1,2,4,7,0,0,0,0,
0,2,4,7,0,0,0,0,
2,4,7,0,0,0,0,0,
0,1,4,7,0,0,0,0,
1,4,7,0,0,0,0,0,
0,4,7,0,0,0,0,0,
4,7,0,0,0,0,0,0,
0,1,2,3,7,0,0,0,
1,2,3,7,0,0,0,0,
0,2,3,7,0,0,0,0,
2,3,7,0,0,0,0,0,
0,1,3,7,0,0,0,0,
1,3,7,0,0,0,0,0,
0,3,7,0,0,0,0,0,
3,7,0,0,0,0,0,0,
0,1,2,7,0,0,0,0,
1,2,7,0,0,0,0,0,
0,2,7,0,0,0,0,0,
2,7,0,0,0,0,0,0,
0,1,7,0,0,0,0,0,
1,7,0,0,0,0,0,0,
0,7,0,0,0,0,0,0,
7,0,0,0,0,0,0,0,
0,1,2,3,4,5,6,0,
1,2,3,4,5,6,0,0,
0,2,3,4,5,6,0,0,
2,3,4,5,6,0,0,0,
0,1,3,4,5,6,0,0,
1,3,4,5,6,0,0,0,
0,3,4,5,6,0,0,0,
3,4,5,6,0,0,0,0,
0,1,2,4,5,6,0,0,
1,2,4,5,6,0,0,0,
0,2,4,5,6,0,0,0,
2,4,5,6,0,0,0,0,
0,1,4,5,6,0,0,0,
1,4,5,6,0,0,0,0,
0,4,5,6,0,0,0,0,
4,5,6,0,0,0,0,0,
0,1,2,3,5,6,0,0,
1,2,3,5,6,0,0,0,
0,2,3,5,6,0,0,0,
2,3,5,6,0,0,0,0,
0,1,3,5,6,0,0,0,
1,3,5,6,0,0,0,0,
0,3,5,6,0,0,0,0,
3,5,6,0,0,0,0,0,
0,1,2,5,6,0,0,0,
1,2,5,6,0,0,0,0,
0,2,5,6,0,0,0,0,
2,5,6,0,0,0,0,0,
0,1,5,6,0,0,0,0,
1,5,6,0,0,0,0,0,
0,5,6,0,0,0,0,0,
5,6,0,0,0,0,0,0,
0,1,2,3,4,6,0,0,
1,2,3,4,6,0,0,0,
0,2,3,4,6,0,0,0,
2,3,4,6,0,0,0,0,
0,1,3,4,6,0,0,0,
1,3,4,6,0,0,0,0,
0,3,4,6,0,0,0,0,
3,4,6,0,0,0,0,0,
0,1,2,4,6,0,0,0,
1,2,4,6,0,0,0,0,
0,2,4,6,0,0,0,0,
2,4,6,0,0,0,0,0,
0,1,4,6,0,0,0,0,
1,4,6,0,0,0,0,0,
0,4,6,0,0,0,0,0,
4,6,0,0,0,0,0,0,
0,1,2,3,6,0,0,0,
1,2,3,6,0,0,0,0,
0,2,3,6,0,0,0,0,
2,3,6,0,0,0,0,0,
0,1,3,6,0,0,0,0,
1,3,6,0,0,0,0,0,
0,3,6,0,0,0,0,0,
3,6,0,0,0,0,0,0,
0,1,2,6,0,0,0,0,
1,2,6,0,0,0,0,0,
0,2,6,0,0,0,0,0,
2,6,0,0,0,0,0,0,
0,1,6,0,0,0,0,0,
1,6,0,0,0,0,0,0,
0,6,0,0,0,0,0,0,
6,0,0,0,0,0,0,0,
0,1,2,3,4,5,0,0,
1,2,3,4,5,0,0,0,
0,2,3,4,5,0,0,0,
2,3,4,5,0,0,0,0,
0,1,3,4,5,0,0,0,
1,3,4,5,0,0,0,0,
0,3,4,5,0,0,0,0,
3,4,5,0,0,0,0,0,
0,1,2,4,5,0,0,0,
1,2,4,5,0,0,0,0,
0,2,4,5,0,0,0,0,
2,4,5,0,0,0,0,0,
0,1,4,5,0,0,0,0,
1,4,5,0,0,0,0,0,
0,4,5,0,0,0,0,0,
4,5,0,0,0,0,0,0,
0,1,2,3,5,0,0,0,
1,2,3,5,0,0,0,0,
0,2,3,5,0,0,0,0,
2,3,5,0,0,0,0,0,
0,1,3,5,0,0,0,0,
1,3,5,0,0,0,0,0,
0,3,5,0,0,0,0,0,
3,5,0,0,0,0,0,0,
0,1,2,5,0,0,0,0,
1,2,5,0,0,0,0,0,
0,2,5,0,0,0,0,0,
2,5,0,0,0,0,0,0,
0,1,5,0,0,0,0,0,
1,5,0,0,0,0,0,0,
0,5,0,0,0,0,0,0,
5,0,0,0,0,0,0,0,
0,1,2,3,4,0,0,0,
1,2,3,4,0,0,0,0,
0,2,3,4,0,0,0,0,
2,3,4,0,0,0,0,0,
0,1,3,4,0,0,0,0,
1,3,4,0,0,0,0,0,
0,3,4,0,0,0,0,0,
3,4,0,0,0,0,0,0,
0,1,2,4,0,0,0,0,
1,2,4,0,0,0,0,0,
0,2,4,0,0,0,0,0,
2,4,0,0,0,0,0,0,
0,1,4,0,0,0,0,0,
1,4,0,0,0,0,0,0,
0,4,0,0,0,0,0,0,
4,0,0,0,0,0,0,0,
0,1,2,3,0,0,0,0,
1,2,3,0,0,0,0,0,
0,2,3,0,0,0,0,0,
2,3,0,0,0,0,0,0,
0,1,3,0,0,0,0,0,
1,3,0,0,0,0,0,0,
0,3,0,0,0,0,0,0,
3,0,0,0,0,0,0,0,
0,1,2,0,0,0,0,0,
1,2,0,0,0,0,0,0,
0,2,0,0,0,0,0,0,
2,0,0,0,0,0,0,0,
0,1,0,0,0,0,0,0,
1,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0,
])};

/// Masks for 32-bit shuffle instructions on 64-bit data.
#[rustfmt::skip]
#[cfg(target_feature = "avx2")]
pub(crate) const UNIQSHUF64: [[i32; 8]; 16] = unsafe {
transmute([
0, 1, 2, 3, 4, 5, 6, 7, //0000
2, 3, 4, 5, 6, 7, 0, 0, //1000
0, 1, 4, 5, 6, 7, 0, 0, //0100
4, 5, 6, 7, 0, 0, 0, 0, //1100
0, 1, 2, 3, 6, 7, 0, 0, //0010
2, 3, 6, 7, 0, 0, 0, 0, //1010
0, 1, 6, 7, 0, 0, 0, 0, //0110
6, 7, 0, 0, 0, 0, 0, 0, //1110
0, 1, 2, 3, 4, 5, 0, 0, //0001
2, 3, 4, 5, 0, 0, 0, 0, //1001
0, 1, 4, 5, 0, 0, 0, 0, //0101
4, 5, 0, 0, 0, 0, 0, 0, //1101
0, 1, 2, 3, 0, 0, 0, 0, //0011
2, 3, 0, 0, 0, 0, 0, 0, //1011
0, 1, 0, 0, 0, 0, 0, 0, //0111
0, 0, 0, 0, 0, 0, 0, 0, //1111
])
};
