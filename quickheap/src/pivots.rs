use fastrand;
use std::mem::MaybeUninit;

pub trait VecPivotStrategy<T: Copy + Ord> {
    fn pick(layer: &[T]) -> (T, usize);
}

pub struct MedianOfM<const M: usize>;

impl<T: Copy + Ord, const M: usize> VecPivotStrategy<T> for MedianOfM<M> {
    #[inline(always)]
    fn pick(layer: &[T]) -> (T, usize) {
        let n = layer.len();
        let mut rng = fastrand::Rng::new();
        let mut pivots: [(T, usize); M] = std::array::from_fn(|_| {
            let pos = rng.usize(..n);
            (layer[pos], pos)
        });
        let (_, med, _) = pivots.select_nth_unstable(M / 2);
        *med
    }
}

pub struct BranchlessMedianOf3;
impl<T: Copy + Ord> VecPivotStrategy<T> for BranchlessMedianOf3 {
    #[inline(always)]
    fn pick(layer: &[T]) -> (T, usize) {
        let n = layer.len();
        let mut rng = fastrand::Rng::new();
        let p = [rng.usize(..n), rng.usize(..n), rng.usize(..n)];
        let v = [layer[p[0]], layer[p[1]], layer[p[2]]];

        let ab = v[0] <= v[1];
        let bc = v[1] <= v[2];
        let ac = v[0] <= v[2];

        // If ab == bc, v[1] lies between the other two.
        // Otherwise v[1] is an extreme, and ac decides between v[0] and v[2]:
        //   ab == ac -> v[2], else v[0].
        let mid = (ab == bc) as usize;
        let idx = mid + (1 - mid) * 2 * ((ab == ac) as usize);

        (v[idx], p[idx])
    }
}

pub struct BranchlessMedianOf7;
impl<T: Copy + Ord> VecPivotStrategy<T> for BranchlessMedianOf7 {
    #[inline(always)]
    fn pick(layer: &[T]) -> (T, usize) {
        let n = layer.len();
        let mut rng = fastrand::Rng::new();

        let positions = [
            rng.usize(..n),
            rng.usize(..n),
            rng.usize(..n),
            rng.usize(..n),
            rng.usize(..n),
            rng.usize(..n),
            rng.usize(..n),
        ];
        median_of_7([
            (layer[positions[0]], positions[0]),
            (layer[positions[1]], positions[1]),
            (layer[positions[2]], positions[2]),
            (layer[positions[3]], positions[3]),
            (layer[positions[4]], positions[4]),
            (layer[positions[5]], positions[5]),
            (layer[positions[6]], positions[6]),
        ])
    }
}

/// The median of 7 samples, selected by a 13-comparator network.
#[inline(always)]
fn median_of_7<T: Copy + Ord>(mut samples: [(T, usize); 7]) -> (T, usize) {
    // Hardcoded comparator list
    for (i, j) in [
        (0, 5),
        (0, 3),
        (1, 6),
        (2, 4),
        (0, 1),
        (3, 5),
        (2, 6),
        (2, 3),
        (3, 6),
        (4, 5),
        (1, 4),
        (1, 3),
        (3, 4),
    ] {
        let a = samples[i];
        let b = samples[j];

        samples[i] = a.min(b);
        samples[j] = a.max(b);
    }

    samples[3]
}

pub struct LayerSizeDependentPivot;

impl LayerSizeDependentPivot {
    const S_MAX: usize = 512;

    #[inline(always)]
    fn sample_size(n: usize) -> usize {
        match n {
            ..=256 => 3,
            ..=1024 => 7,
            ..=4096 => 9,
            _ => (((n as f64).cbrt() * 0.75) as usize | 1).clamp(13, Self::S_MAX),
        }
    }

    #[inline(always)]
    fn pick_large<T: Copy + Ord>(layer: &[T], s: usize) -> (T, usize) {
        let n = layer.len();
        let mut rng = fastrand::Rng::new();
        let mut buf = [const { MaybeUninit::<(T, usize)>::uninit() }; Self::S_MAX];
        for slot in &mut buf[..s] {
            let pos = rng.usize(..n);
            slot.write((layer[pos], pos));
        }
        // SAFETY: the first `s` slots were initialised above.
        let sample =
            unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<(T, usize)>(), s) };
        let (_, med, _) = sample.select_nth_unstable(s / 2);
        *med
    }
}

impl<T: Copy + Ord> VecPivotStrategy<T> for LayerSizeDependentPivot {
    #[inline(always)]
    fn pick(layer: &[T]) -> (T, usize) {
        match Self::sample_size(layer.len()) {
            3 => BranchlessMedianOf3::pick(layer),
            7 => BranchlessMedianOf7::pick(layer),
            s => Self::pick_large(layer, s),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::median_of_7;

    fn check(keys: [u8; 7]) {
        let samples = std::array::from_fn(|i| (keys[i], i));
        let (key, pos) = median_of_7(samples);
        let mut sorted = keys;
        sorted.sort_unstable();
        assert_eq!(key, sorted[3], "keys {keys:?}");
        assert_eq!(keys[pos], key, "keys {keys:?}");
    }

    /// Every ordering of 7 distinct keys, and every input over 3 values for duplicates.
    #[test]
    fn median_of_7_is_exact() {
        let mut keys = [0, 1, 2, 3, 4, 5, 6];
        loop {
            check(keys);
            // Next lexicographic permutation.
            let Some(i) = (0..6).rev().find(|&i| keys[i] < keys[i + 1]) else {
                break;
            };
            let j = (i + 1..7).rev().find(|&j| keys[j] > keys[i]).unwrap();
            keys.swap(i, j);
            keys[i + 1..].reverse();
        }
        for code in 0..3u32.pow(7) {
            check(std::array::from_fn(|i| {
                (code / 3u32.pow(i as u32) % 3) as u8
            }));
        }
    }
}
