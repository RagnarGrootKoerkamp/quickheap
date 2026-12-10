use crate::workloads::{COMPARISONS, CountComparisons, CountingHeap, Elem};

use super::Heap;
use std::array::from_fn;

/// Layers of at most this size are not split further, but sorted.
const LOWEST_LAYER_SIZE: usize = 16;

#[derive(PartialEq, Eq, std::marker::ConstParamTy)]
pub enum Search {
    LinearScan,
    BinarySearch,
    Hybrid,
}

/// Index of the first pivot `< t` in the decreasing `pivots`,
/// i.e. the number of pivots `>= t`. Returns `pivots.len()` if there is none.
#[inline(always)]
pub fn push_position<T: Ord>(pivots: &[T], t: &T) -> usize {
    if pivots.len() <= 64 {
        // Branchless: visit every pivot, no early exit.
        // The pivots are decreasing, so the pivots >= t form a prefix
        // and their count is exactly the target layer.
        let mut target_layer = 0usize;
        for p in pivots {
            target_layer += (*p >= *t) as usize;
        }
        target_layer
    } else {
        pivots.partition_point(|p| *p >= *t)
    }
}

pub struct ScalarQuickHeap<
    T: Ord,
    const M: usize,
    const PERFECT: bool,
    const S: Search = { Search::BinarySearch },
    const BRANCHLESS: bool = false,
> {
    /// Decreasing pivots. buckets[i] >= pivots[i] >= buckets[i+1].
    /// The effective number of layers is always `pivots.len() + 1`.
    pub pivots: Vec<T>,
    /// Values per layer. Can be longer than the number of active layers
    /// (empty buckets are kept to reuse their allocations).
    /// The top layer is sorted decreasing whenever it has <= LOWEST_LAYER_SIZE elements.
    pub buckets: Vec<Vec<T>>,
    pub size: usize,
}

impl<T: Elem, const M: usize, const PERFECT: bool, const S: Search, const BRANCHLESS: bool> Heap<T>
    for ScalarQuickHeap<T, M, PERFECT, S, BRANCHLESS>
{
    type CountedHeap = CountingHeap<T, ScalarQuickHeap<CountComparisons<T>, M, PERFECT, S, false>>;

    fn default() -> Self {
        Self {
            pivots: Vec::with_capacity(128),
            buckets: (0..128).map(|_| vec![]).collect(),
            size: 0,
        }
    }

    fn push(&mut self, t: T) {
        // Push on the last layer with a pivot >= t,
        // i.e. the index of first pivot < t.
        let target_layer = match S {
            Search::BinarySearch => self
                .pivots
                .binary_search_by(|p| {
                    if *p < t {
                        std::cmp::Ordering::Greater
                    } else {
                        std::cmp::Ordering::Less
                    }
                })
                .unwrap_err(),
            Search::LinearScan => self
                .pivots
                .iter()
                .position(|p| *p < t)
                .unwrap_or(self.pivots.len()),
            Search::Hybrid => push_position(&self.pivots, &t),
        };

        let is_top = target_layer == self.pivots.len();
        let layer = &mut self.buckets[target_layer];

        if is_top && layer.len() < LOWEST_LAYER_SIZE {
            // Keep the small top layer sorted decreasing:
            // insert after all elements that are larger than t.
            let pos = layer.partition_point(|x| *x > t);
            layer.insert(pos, t);
        } else {
            layer.push(t);
        }

        self.size += 1;
    }

    fn pop(&mut self) -> Option<T> {
        if self.size == 0 {
            return None;
        }

        // Split the top layer as long as it is too large, then sort it.
        if self.buckets[self.pivots.len()].len() > LOWEST_LAYER_SIZE {
            while self.buckets[self.pivots.len()].len() > LOWEST_LAYER_SIZE {
                self.partition();
            }
            let layer = &mut self.buckets[self.pivots.len()];
            layer.sort_unstable_by(|a, b| b.cmp(a));
        }

        // Extract the minimum (last element of the decreasing layer).
        let top = self.pivots.len();
        let layer = &mut self.buckets[top];
        let min = layer.pop().unwrap();

        // If the top layer is now empty, drop its pivot (the empty bucket stays allocated).
        if layer.is_empty() && !self.pivots.is_empty() {
            self.pivots.pop();

            // The new top layer is only guaranteed sorted if it was small
            // when it was filled, so sort it if it is small now.
            let top = self.pivots.len();
            if self.buckets[top].len() <= LOWEST_LAYER_SIZE {
                self.buckets[top].sort_unstable_by(|a, b| b.cmp(a));
            }
        }

        self.size -= 1;
        Some(min)
    }
}

impl<T: Ord + Copy, const M: usize, const PERFECT: bool, const S: Search, const BRANCHLESS: bool>
    ScalarQuickHeap<T, M, PERFECT, S, BRANCHLESS>
{
    #[inline(never)]
    fn partition(&mut self) {
        let top = self.pivots.len();

        // Make sure the next bucket exists.
        if top + 1 == self.buckets.len() {
            self.buckets.push(vec![]);
        }

        // Alias the current layer (to be split) and the next layer.
        let [cur_layer, next_layer] = &mut self.buckets[top..=top + 1] else {
            unreachable!()
        };
        next_layer.clear();
        let n = cur_layer.len();

        let pivot;
        let pivot_pos;
        if PERFECT {
            let old_comparison_count = COMPARISONS.with(|c| c.get());
            cur_layer.sort();
            pivot_pos = (n - 1) / 2;
            pivot = cur_layer[pivot_pos];
            COMPARISONS.with(|c| c.set(old_comparison_count));
        } else {
            // Select M random pivots, and compute their median.
            let mut pivots: [(T, usize); M] = from_fn(|_| {
                let pos = rand::random_range(0..n);
                (cur_layer[pos], pos)
            });
            pivots.sort();
            // Pivots are inclusive.
            pivot = pivots[M / 2].0;
            pivot_pos = pivots[M / 2].1;
        }

        if !BRANCHLESS {
            let buf = std::mem::take(cur_layer);
            let (first_half, second_half) = buf.split_at(pivot_pos + 1);

            for &x in first_half {
                if x <= pivot {
                    next_layer.push(x);
                } else {
                    cur_layer.push(x);
                }
            }
            for &x in second_half {
                if x < pivot {
                    next_layer.push(x);
                } else {
                    cur_layer.push(x);
                }
            }
        } else {
            next_layer.resize(n, pivot); // T: Copy; initializes all n slots
            let mut wc = 0usize;
            let mut wn = 0usize;

            for i in 0..=pivot_pos {
                let val = cur_layer[i];
                let to_next = (val <= pivot) as usize;
                cur_layer[wc] = val;
                next_layer[wn] = val;
                wn += to_next;
                wc += 1 - to_next;
            }
            for i in pivot_pos + 1..n {
                let val = cur_layer[i];
                let to_next = (val < pivot) as usize;
                cur_layer[wc] = val;
                next_layer[wn] = val;
                wn += to_next;
                wc += 1 - to_next;
            }
            cur_layer.truncate(wc);
            next_layer.truncate(wn);
        }

        // If we extracted all elements to the next layer
        // because the pivot was the largest one,
        // undo and try again (without registering the pivot).
        if cur_layer.is_empty() {
            std::mem::swap(cur_layer, next_layer);
            return;
        }

        self.pivots.push(pivot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    // Adjust Elem if the workloads module needs a different element type.
    // u32 is assumed to implement `Elem`.
    type Qh<const BRANCHLESS: bool> =
        ScalarQuickHeap<u32, 3, false, { Search::BinarySearch }, BRANCHLESS>;
    type QhLinear = ScalarQuickHeap<u32, 3, false, { Search::LinearScan }, false>;
    type QhPerfect = ScalarQuickHeap<u32, 1, true, { Search::BinarySearch }, false>;
    type QhHybrid = ScalarQuickHeap<u32, 3, false, { Search::Hybrid }, false>;
    type QhHybridBranchless = ScalarQuickHeap<u32, 3, false, { Search::Hybrid }, true>;

    #[test]
    fn hybrid() {
        all_checks::<QhHybrid>();
        all_checks::<QhHybridBranchless>();
        push_new_minimum::<QhHybrid>();
    }

    /// Checks push_position directly, including the >64 binary search path.
    #[test]
    fn push_position_matches_linear_scan() {
        for len in [0, 1, 2, 15, 16, 17, 63, 64, 65, 66, 100, 200] {
            // Decreasing pivots with duplicates.
            let mut pivots: Vec<u32> = (0..len).map(|_| rand::random_range(0..50)).collect();
            pivots.sort_by(|a, b| b.cmp(a));

            for t in 0..55u32 {
                let expected = pivots.iter().position(|p| *p < t).unwrap_or(pivots.len());
                assert_eq!(push_position(&pivots, &t), expected, "len={len}, t={t}");
            }
        }
    }

    fn heapsort<H: Heap<u32>>(input: &[u32]) {
        let mut h = H::default();
        for &x in input {
            h.push(x);
        }
        let mut expected = input.to_vec();
        expected.sort();
        let got: Vec<u32> = std::iter::from_fn(|| h.pop()).collect();
        assert_eq!(got, expected);
        assert_eq!(h.pop(), None);
    }

    /// Random interleaved pushes and pops, checked against BinaryHeap.
    fn vs_binary_heap<H: Heap<u32>>(ops: usize, max_val: u32) {
        let mut h = H::default();
        let mut reference = BinaryHeap::new();
        for _ in 0..ops {
            // Push slightly more often than pop so the heap grows.
            if rand::random_range(0..100) < 55 {
                let x = rand::random_range(0..max_val);
                h.push(x);
                reference.push(Reverse(x));
            } else {
                assert_eq!(h.pop(), reference.pop().map(|Reverse(x)| x));
            }
        }
        while let Some(Reverse(x)) = reference.pop() {
            assert_eq!(h.pop(), Some(x));
        }
        assert_eq!(h.pop(), None);
    }

    fn all_checks<H: Heap<u32>>() {
        // Empty heap.
        let mut h = H::default();
        assert_eq!(h.pop(), None);

        // Small sizes around the LOWEST_LAYER_SIZE threshold.
        for n in [1, 2, 15, 16, 17, 18, 32, 33, 100] {
            let v: Vec<u32> = (0..n).map(|_| rand::random_range(0..1000)).collect();
            heapsort::<H>(&v);
        }

        // Larger random input.
        let v: Vec<u32> = (0..100_000).map(|_| rand::random()).collect();
        heapsort::<H>(&v);

        // Already sorted, reverse sorted.
        let asc: Vec<u32> = (0..10_000).collect();
        heapsort::<H>(&asc);
        let desc: Vec<u32> = (0..10_000).rev().collect();
        heapsort::<H>(&desc);

        // Many duplicates, and all equal (exercises the retry path in partition).
        let dup: Vec<u32> = (0..50_000).map(|_| rand::random_range(0..5)).collect();
        heapsort::<H>(&dup);
        heapsort::<H>(&vec![7; 5_000]);

        // Interleaved operations.
        vs_binary_heap::<H>(200_000, u32::MAX);
        vs_binary_heap::<H>(200_000, 10); // heavy duplicates
        vs_binary_heap::<H>(200_000, 1_000);
    }

    /// Pushing values smaller than everything already popped must work (non-monotone use).
    fn push_new_minimum<H: Heap<u32>>() {
        let mut h = H::default();
        for x in 100..200 {
            h.push(x);
        }
        assert_eq!(h.pop(), Some(100));
        h.push(1);
        h.push(50);
        assert_eq!(h.pop(), Some(1));
        assert_eq!(h.pop(), Some(50));
        assert_eq!(h.pop(), Some(101));
    }

    #[test]
    fn branchy() {
        all_checks::<Qh<false>>();
        push_new_minimum::<Qh<false>>();
    }

    #[test]
    fn branchless() {
        all_checks::<Qh<true>>();
        push_new_minimum::<Qh<true>>();
    }

    #[test]
    fn linear_scan() {
        all_checks::<QhLinear>();
    }

    #[test]
    fn perfect_pivot() {
        all_checks::<QhPerfect>();
    }

    #[test]
    fn size_tracking() {
        let mut h = Qh::<false>::default();
        for i in 0..1000 {
            h.push(i);
            assert_eq!(h.size, i as usize + 1);
        }
        for i in (0..1000).rev() {
            h.pop().unwrap();
            assert_eq!(h.size, i);
        }
    }
}
