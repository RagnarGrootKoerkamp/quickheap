use crate::{Elem, ElemConstraint, buckets};

pub trait PivotStrategy {
    fn pick_bucket<T: Elem, B: buckets::Bucket<T, K, CAP>, const K: usize, const CAP: usize>(
        layer: &B,
    ) -> (T, usize);
}

#[inline(always)]
fn get_m_median_bucket<T: Elem, B: buckets::Bucket<T, K, CAP>, const K: usize, const CAP: usize>(
    layer: &B,
    m: usize,
) -> (T, usize) {
    debug_assert!(m % 2 == 1);
    let n = layer.len();
    let k: usize = m / 2;

    let mut pivots: Vec<(T, usize)> = (0..m)
        .map(|_| {
            let pos = rand::random_range(0..n);
            (layer.get(pos), pos)
        })
        .collect();

    pivots.select_nth_unstable(k);
    let pivot_pos = pivots[k].1;
    let pivot = pivots[k].0;

    (pivot, pivot_pos)
}

#[inline(always)]
fn get_m_median_bucket_const<
    T: Elem,
    B: buckets::Bucket<T, K, CAP>,
    const M: usize,
    const K: usize,
    const CAP: usize,
>(
    layer: &B,
) -> (T, usize) {
    let n = layer.len();
    let k = M / 2;
    let mut pivots: [(T, usize); M] = std::array::from_fn(|_| {
        let pos = rand::random_range(0..n);
        (layer.get(pos), pos)
    });
    pivots.select_nth_unstable(k);
    (pivots[k].0, pivots[k].1)
}

#[inline(always)]
fn get_bucket<T: Elem, B: buckets::Bucket<T, K, CAP>, const K: usize, const CAP: usize>(
    layer: &B,
) -> (T, usize) {
    let n = layer.len();
    let pos = rand::random_range(0..n);
    (layer.get(pos), pos)
}

#[inline(always)]
fn get_vec<T: Elem>(layer: &Vec<T>) -> (T, usize) {
    let n = layer.len();
    let pos = rand::random_range(0..n);
    (layer[pos], pos)
}

#[inline(always)]
fn get_m_median_const<T: Elem, const M: usize>(layer: &Vec<T>) -> T {
    let n = layer.len();
    let k = M / 2;
    let mut pivots: [T; M] = std::array::from_fn(|_| {
        let pos = rand::random_range(0..n);
        layer[pos]
    });
    pivots.select_nth_unstable(k);
    pivots[k]
}

#[inline(always)]
fn get_median<T: Elem, const M: usize>(layer: &Vec<T>) -> (T, usize) {
    debug_assert!(M % 2 == 1, "M must be odd");
    let n = layer.len();
    let k: usize = M / 2;

    let mut pivots: [(T, usize); M] = std::array::from_fn(|_| {
        let pos = rand::random_range(0..n);
        (layer[pos], pos)
    });

    pivots.select_nth_unstable(k);
    let pivot_pos = pivots[k].1;
    let pivot = pivots[k].0;

    (pivot, pivot_pos)
}

pub struct MedianOfM<const M: usize>;
impl<const M: usize> PivotStrategy for MedianOfM<M> {
    #[inline(always)]
    fn pick_bucket<T: Elem, B: buckets::Bucket<T, K, CAP>, const K: usize, const CAP: usize>(
        layer: &B,
    ) -> (T, usize) {
        get_m_median_bucket_const::<T, B, M, K, CAP>(layer)
    }
}

pub struct RandomPivot;
impl PivotStrategy for RandomPivot {
    #[inline(always)]
    fn pick_bucket<T: Elem, B: buckets::Bucket<T, K, CAP>, const K: usize, const CAP: usize>(
        layer: &B,
    ) -> (T, usize) {
        let n = layer.len();
        let pivot_pos = rand::random_range(0..n);
        let pivot = layer.get(pivot_pos);
        (pivot, pivot_pos)
    }
}

pub struct CbrtPivot<const A: usize, const B: usize>;

impl<const A: usize, const B: usize> CbrtPivot<A, B> {
    const CBRT_LOOKUP: [usize; 32] = [
        1, 1, 1, 2, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80, 101, 128, 161, 203,
        256, 322, 406, 512, 645, 812, 1024, 1290,
    ];
}

impl<const A: usize, const O: usize> PivotStrategy for CbrtPivot<A, O> {
    #[inline(always)]
    fn pick_bucket<T: Elem, B: buckets::Bucket<T, K, CAP>, const K: usize, const CAP: usize>(
        layer: &B,
    ) -> (T, usize) {
        let n = layer.len();
        let idx = size_of::<T>() * 8 - n.leading_zeros() as usize;

        let cbrt = CbrtPivot::<A, O>::CBRT_LOOKUP[idx];
        let fac: f64 = 1 as f64 / A as f64;

        let m = (fac * cbrt as f64) as usize + O;

        get_m_median_bucket(layer, m)
    }
}

pub struct Log2Pivot<const A: usize, const O: usize>;
impl<const A: usize, const O: usize> PivotStrategy for Log2Pivot<A, O> {
    #[inline(always)]
    fn pick_bucket<T: Elem, B: buckets::Bucket<T, K, CAP>, const K: usize, const CAP: usize>(
        layer: &B,
    ) -> (T, usize) {
        let n = layer.len();
        let idx = size_of::<T>() * 8 - n.leading_zeros() as usize;
        let m = A * idx + O;

        get_m_median_bucket(layer, m)
    }
}

pub struct TablePivot;
impl TablePivot {
    const LOOKUP: [usize; 32] = [
        1, 1, 1, 3, 3, 3, 5, 5, 5, 7, 7, 9, 9, 11, 13, 15, 15, 17, 17, 21, 21, 23, 23, 23, 27, 31,
        37, 37, 41, 41, 45, 45,
    ];
}

impl PivotStrategy for TablePivot {
    #[inline(always)]
    fn pick_bucket<T: Elem, B: buckets::Bucket<T, K, CAP>, const K: usize, const CAP: usize>(
        layer: &B,
    ) -> (T, usize) {
        let i = size_of::<T>() * 8 - layer.len().leading_zeros() as usize;
        if i > 31 {
            return get_m_median_bucket(layer, 47);
        }
        get_m_median_bucket(layer, TablePivot::LOOKUP[i])
    }
}

const MAX_SAMPLES: usize = 128;

pub trait MultiPivotStrategy<const P: usize> {
    const NUM_PIVOTS: usize;
    const NUM_SAMPLES: usize;
    const MAX_SAMPLES: usize = 1;

    fn pick_bucket<
        T: Elem + ElemConstraint,
        B: buckets::Bucket<T, K, CAP>,
        const K: usize,
        const CAP: usize,
    >(
        layer: &B,
    ) -> ([T; P], [usize; P]);

    fn pick<T: Elem + ElemConstraint>(layer: &Vec<T>) -> ([T; P], [usize; P]);
}

pub struct GeoMultiMedianOfM<const M: usize>;
impl<const P: usize, const M: usize> MultiPivotStrategy<P> for GeoMultiMedianOfM<M> {
    const NUM_PIVOTS: usize = 2usize.pow(P as u32 - 1) - 1;
    const NUM_SAMPLES: usize = M * 2usize.pow(P as u32 - 1) - 1;

    fn pick_bucket<
        T: Elem + ElemConstraint,
        B: buckets::Bucket<T, K, CAP>,
        const K: usize,
        const CAP: usize,
    >(
        layer: &B,
    ) -> ([T; P], [usize; P]) {
        let num_pivots: usize = <Self as MultiPivotStrategy<P>>::NUM_PIVOTS;
        let num_samples: usize = <Self as MultiPivotStrategy<P>>::NUM_SAMPLES;

        const {
            assert!(P > 1);
            assert!(<Self as MultiPivotStrategy<P>>::NUM_SAMPLES <= MAX_SAMPLES);
        }

        let mut pivots: [T; P] = [T::minimum(); P];
        let mut pivot_pos: [usize; P] = [0; P];

        let mut pivot_samples: [(T, usize); MAX_SAMPLES] = [(T::minimum(), 0); MAX_SAMPLES];

        for i in 0..num_samples {
            pivot_samples[i] = get_bucket(layer);
        }

        pivot_samples[0..num_samples].sort_unstable_by_key(|&p| p.0);

        for i in 0..(P - 1) {
            let idx = ((num_pivots + 1) / 2usize.pow(i as u32 + 1)) - 1;
            let piv = pivot_samples[M * idx];
            pivots[i] = piv.0;
            pivot_pos[i] = piv.1;
        }

        (pivots, pivot_pos)
    }

    fn pick<T: Elem + ElemConstraint>(layer: &Vec<T>) -> ([T; P], [usize; P]) {
        let num_pivots: usize = <Self as MultiPivotStrategy<P>>::NUM_PIVOTS;
        let num_samples: usize = <Self as MultiPivotStrategy<P>>::NUM_SAMPLES;

        const {
            assert!(P > 1);
            assert!(<Self as MultiPivotStrategy<P>>::NUM_SAMPLES <= MAX_SAMPLES);
        }

        let mut pivots: [T; P] = [T::minimum(); P];
        let mut pivot_pos: [usize; P] = [0; P];

        let mut pivot_samples: [(T, usize); MAX_SAMPLES] = [(T::minimum(), 0); MAX_SAMPLES];

        for i in 0..num_samples {
            pivot_samples[i] = get_vec(layer);
        }

        pivot_samples[0..num_samples].sort_unstable_by_key(|&p| p.0);

        for i in 0..(P - 1) {
            let idx = ((num_pivots + 1) / 2usize.pow(i as u32 + 1)) - 1;
            let piv = pivot_samples[M * idx];
            pivots[i] = piv.0;
            pivot_pos[i] = piv.1;
        }

        (pivots, pivot_pos)
    }
}

pub struct EqualMultiMedianOfM<const M: usize>;
impl<const P: usize, const M: usize> MultiPivotStrategy<P> for EqualMultiMedianOfM<M> {
    const NUM_PIVOTS: usize = P - 1;
    const NUM_SAMPLES: usize = P * (M + 1) - 1;

    fn pick_bucket<
        T: Elem + ElemConstraint,
        B: buckets::Bucket<T, K, CAP>,
        const K: usize,
        const CAP: usize,
    >(
        layer: &B,
    ) -> ([T; P], [usize; P]) {
        let num_pivots: usize = <Self as MultiPivotStrategy<P>>::NUM_PIVOTS;
        let num_samples: usize = <Self as MultiPivotStrategy<P>>::NUM_SAMPLES;

        const {
            assert!(P > 1);
            assert!(<Self as MultiPivotStrategy<P>>::NUM_SAMPLES <= MAX_SAMPLES);
        }

        let mut pivots: [T; P] = [T::minimum(); P];
        let mut pivot_pos: [usize; P] = [0; P];

        let mut pivot_samples: [(T, usize); MAX_SAMPLES] = [(T::minimum(), 0); MAX_SAMPLES];

        for i in 0..num_samples {
            pivot_samples[i] = get_bucket(layer);
        }

        pivot_samples[0..num_samples].sort_unstable_by_key(|&p| std::cmp::Reverse(p.0));

        for i in 0..(P - 1) {
            let piv = pivot_samples[M + i * (M + 1)];
            pivots[i] = piv.0;
            pivot_pos[i] = piv.1;
        }

        (pivots, pivot_pos)
    }

    fn pick<T: Elem + ElemConstraint>(layer: &Vec<T>) -> ([T; P], [usize; P]) {
        let num_pivots: usize = <Self as MultiPivotStrategy<P>>::NUM_PIVOTS;
        let num_samples: usize = <Self as MultiPivotStrategy<P>>::NUM_SAMPLES;

        const {
            assert!(P > 1);
            assert!(<Self as MultiPivotStrategy<P>>::NUM_SAMPLES <= MAX_SAMPLES);
        }

        let mut pivots: [T; P] = [T::minimum(); P];
        let mut pivot_pos: [usize; P] = [0; P];

        let mut pivot_samples: [(T, usize); MAX_SAMPLES] = [(T::minimum(), 0); MAX_SAMPLES];

        for i in 0..num_samples {
            pivot_samples[i] = get_vec(layer);
        }

        pivot_samples[0..num_samples].sort_unstable_by_key(|&p| std::cmp::Reverse(p.0));

        for i in 0..(P - 1) {
            let piv = pivot_samples[M * i];
            pivots[i] = piv.0;
            pivot_pos[i] = piv.1;
        }

        (pivots, pivot_pos)
    }
}
