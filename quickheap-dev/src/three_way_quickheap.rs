//! # EqualSimdQuickHeap: A fast SIMD-based priority queue with equal buckets
//!
//! Implementation of the `EqualSimdQuickHeap`.
//!

use quickheap::ElemT;

use std::fmt::Debug;
use std::marker::PhantomData;

use quickheap::pivots::{MedianOfM, VecPivotStrategy};
use quickheap::simd;

use simd::Avx2;
use simd::Avx512;
use simd::Neon;
use simd::SimdElem;

use crate::stats;

use crate::ElemConstraint;

/* Constants for development testing */
const SIMD_INSERT: bool = false;
const LOWEST_LAYER_SIZE: usize = 16;

use quickheap::partitioning::VecPartitioning;

struct Bucket<T> {
    equal: bool,
    data: Vec<T>,
}

fn pick_pivot<T: ElemT, const M: usize, const MASK: bool>(layer: &[T]) -> (T, usize, bool) {
    let n = layer.len();
    let mut rng = fastrand::Rng::new();
    let mut pivots: [(T, usize); M] = std::array::from_fn(|_| {
        let pos = rng.usize(..n);
        (layer[pos], pos)
    });

    let (left, med, right) = pivots.select_nth_unstable(M / 2);
    // Pick the heuristic you want:
    let equal = left
        .iter()
        .chain(right.iter())
        .all(|p| p.0.key::<{ MASK }>() == med.0.key::<{ MASK }>()); // all samples equal

    (med.0, med.1, equal)
}

/// The EqualThreeWaySimdQuickHeap implementation
///
/// - `T`: the element type: `u32`, `i32`, `u64`, or `i64`.
/// - `S`: an optional tag to select the SIMD backend: [`Avx2`], [`Avx512`], or [`Neon`].
pub struct EqualThreeWaySimdQuickHeap<T: ElemT, S: simd::SimdElem<T>, const MASK: bool = false> {
    /// A decreasing array of the pivots for all layers.
    /// buckets[i] >= pivots[i] >= buckets[i+1]
    /// Values equal to pivots[i] can be in layer i or i+1.
    /// The first layer does not have a pivot in this array.
    ///
    /// The effective number of layers is always 1 longer than `pivots`.
    ///
    /// This will have enough underlying capacity for out-of-bounds SIMD reads.
    pivots: Vec<T>,
    /// The values in each layer.
    /// pivots[i-1] >= elements of buckets[i] >= pivots[i]
    /// Values equal to pivots[i] can be in layer i or i-1.
    ///
    /// This can be longer than `layer` to reuse allocations.
    buckets: Vec<Bucket<T>>,
    /// Cached copy of `buckets[pivots.len()].equal`, the flag of the top layer.
    /// Invariant: `equal_top == buckets[pivots.len()].equal`.
    /// Buckets above the top layer always have `equal == false`.
    equal_top: bool,
    size: usize,
    _backend: PhantomData<S>,
}

/// Return a default instance with plenty (128) layers of empty buckets.
impl<T: ElemT + Default, S: simd::SimdElem<T>, const MASK: bool> Default
    for EqualThreeWaySimdQuickHeap<T, S, MASK>
{
    fn default() -> Self {
        Self {
            pivots: simd::pivot_buffer::<T, S>(),
            buckets: (0..128)
                .map(|_| Bucket {
                    equal: false,
                    data: vec![],
                })
                .collect(),
            equal_top: false,
            size: 0,
            _backend: PhantomData,
        }
    }
}

impl<T: ElemConstraint + ElemT + Default + Debug, S: simd::SimdElem<T>, const MASK: bool>
    EqualThreeWaySimdQuickHeap<T, S, MASK>
{
    const N: usize = LOWEST_LAYER_SIZE;

    /// Return the total capacity over all buckets.
    pub fn capacity(&self) -> usize {
        self.buckets.iter().map(|b| b.data.capacity()).sum()
    }

    /// Return the number of elements currently in the priority queue.
    pub fn len(&self) -> usize {
        self.size
    }

    /// Return whether the priority queue contains no elements.
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Push `t` onto the priority queue.
    pub fn push(&mut self, t: T) {
        #[cfg(feature = "layer_stats")]
        stats::layer_stats::record(self.pivots.len() + 1);

        debug_assert_eq!(self.equal_top, self.buckets[self.pivots.len()].equal);

        let mut target_layer = unsafe { simd::push_position::<T, S>(&self.pivots, t) };

        // CHANGED: for the top layer use the cached flag, otherwise read it from the bucket.
        let target_equal = if target_layer == self.pivots.len() {
            self.equal_top
        } else {
            self.buckets[target_layer].equal
        };

        if target_layer > 0
            && target_equal
            && t.key::<MASK>() < self.pivots[target_layer - 1].key::<MASK>()
        {
            // The equal layer only holds values equal to pivots[target_layer - 1].
            if target_layer < self.pivots.len() {
                // Not the top layer: t == pivots[target_layer], so it may go one layer down.
                target_layer += 1;
            } else {
                // Equal layer is the top layer: open a new layer below it.
                if self.buckets.len() == self.pivots.len() + 1 {
                    self.buckets.push(Bucket {
                        equal: false,
                        data: vec![],
                    });
                }
                let new_pivot = self.pivots[target_layer - 1].below_key::<MASK>();
                self.pivots.push(new_pivot);

                let new_layer = &mut self.buckets[self.pivots.len()];
                new_layer.equal = false; // reused buckets may be stale
                new_layer.data.clear();
                new_layer.data.push(t);
                self.equal_top = false; // the new top layer is never equal

                self.size += 1;
                return;
            }
        }

        let layer = &mut self.buckets[target_layer];

        if target_layer == self.pivots.len() && !self.equal_top && layer.data.len() < Self::N {
            // Count the number of larger elements in the prefix and insert the new element after them.
            let pos;
            if SIMD_INSERT {
                pos = simd::insert_pos::<T, S>(&layer.data, t);
                debug_assert!(pos == layer.data.partition_point(|x| *x > t));
            } else {
                pos = layer.data.partition_point(|x| *x > t);
            }
            layer.data.insert(pos, t);
        } else {
            layer.data.push(t);
        }

        self.size += 1;
    }

    /// Pop the smallest element from the priority queue.
    pub fn pop(&mut self) -> Option<T> {
        #[cfg(feature = "layer_stats")]
        stats::layer_stats::record(self.pivots.len() + 1);

        debug_assert_eq!(self.equal_top, self.buckets[self.pivots.len()].equal); // CHANGED

        // If the total size is 0, return none
        if self.size == 0 {
            return None;
        }

        // Split the current layer as long as it is too large.
        if self.buckets[self.pivots.len()].data.len() > Self::N {
            // use the cached flag; partition() keeps it up to date.
            while !self.equal_top && self.buckets[self.pivots.len()].data.len() > Self::N {
                self.partition();
            }

            // Sort final layer decreasing.
            if !self.equal_top {
                let layer = &mut self.buckets[self.pivots.len()];
                layer.data.sort_unstable_by_key(|&x| std::cmp::Reverse(x));
            }
        }

        // Find and extract the minimum.
        let layer = &mut self.buckets[self.pivots.len()];
        debug_assert!(!layer.data.is_empty());

        let min = layer.data.pop().unwrap();

        // Update the active layer.
        if layer.data.is_empty() && !self.pivots.is_empty() {
            layer.equal = false;
            self.pivots.pop();

            // Skip layers left empty by equal splits.
            while self.buckets[self.pivots.len()].data.is_empty() && !self.pivots.is_empty() {
                self.buckets[self.pivots.len()].equal = false;
                self.pivots.pop();
            }
            self.equal_top = self.buckets[self.pivots.len()].equal;

            // Sort the new final layer decreasing if it's already small.
            if !self.equal_top && self.buckets[self.pivots.len()].data.len() <= Self::N {
                let layer = &mut self.buckets[self.pivots.len()];
                layer.data.sort_unstable_by_key(|&x| std::cmp::Reverse(x));
            }
        }

        self.size -= 1;

        Some(min)
    }

    #[inline(never)]
    fn partition(&mut self) {
        let layer = self.pivots.len();
        let total_layers = layer + 1;

        #[cfg(feature = "partition_stats")]
        stats::partition_stats::partition(self.buckets[layer].data.len());

        // Reserve space for an additional L layers when needed.
        if total_layers + 2 * S::L >= self.pivots.capacity() {
            self.pivots.reserve(S::L);
        }

        if total_layers == self.buckets.len() {
            self.buckets.push(Bucket {
                equal: false,
                data: vec![],
            });
        }

        if total_layers + 1 == self.buckets.len() {
            self.buckets.push(Bucket {
                equal: false,
                data: vec![],
            });
        }

        // Alias the current layer (to be split) and the next layer.
        let [cur_layer_buck, next_layer_buck, next_layer_2_buck] =
            &mut self.buckets[self.pivots.len()..=self.pivots.len() + 2]
        else {
            unreachable!()
        };

        let [cur_layer, next_layer, next_layer_2] = [
            &mut cur_layer_buck.data,
            &mut next_layer_buck.data,
            &mut next_layer_2_buck.data,
        ];

        // Clear the next layer(s)
        next_layer.clear();
        next_layer_2.clear();

        let n = cur_layer.len();

        let (pivot, pivot_pos, equal) = pick_pivot::<T, 3, MASK>(cur_layer);

        self.pivots
            .push(if equal { pivot.key::<MASK>() } else { pivot });

        if equal {
            // cur: > pivot, next: == pivot (equal layer), next_2: < pivot
            VecPartitioning::<T, S>::partition_3way::<MASK>(
                cur_layer,
                next_layer,
                next_layer_2,
                pivot,
            );

            #[cfg(feature = "partition_stats")]
            stats::partition_stats::equal_bucket();
        } else {
            VecPartitioning::<T, S>::partition::<{ simd::SPLIT_PIVOTS_CUR_AND_NEXT }>(
                cur_layer, next_layer, pivot, pivot_pos,
            );
        }

        debug_assert!(next_layer_2.len() + next_layer.len() + cur_layer.len() == n);

        if equal {
            // The pivot was sampled from the layer, so `next_layer` is never empty.
            debug_assert!(!next_layer.is_empty());
            next_layer_buck.equal = true;
            next_layer_2_buck.equal = false; // reused buckets may be stale

            // Only open the "< pivot" layer if it has elements. Otherwise the equal
            // layer stays on top (push() opens a new layer below it when needed).
            // This also avoids `dec()` on T::MIN.
            if !next_layer_2.is_empty() {
                self.pivots.push(pivot.below_key::<MASK>());
            }
            // `cur_layer` may be empty. That is fine, pop() skips empty layers.
        } else {
            // If all elements ended up in the current layer
            if next_layer.is_empty() {
                self.pivots.pop();

                #[cfg(feature = "partition_stats")]
                stats::partition_stats::redo_layer();
            }

            // If we extracted all elements to the next layer
            // because the pivot was the largest one,
            // undo and try again.
            if cur_layer.is_empty() {
                std::mem::swap(cur_layer, next_layer);

                self.pivots.pop();

                #[cfg(feature = "partition_stats")]
                stats::partition_stats::redo_layer();
            }
        }

        // single refresh covering the normal split (new top is not equal),
        // the equal split, and both redo paths.
        self.equal_top = self.buckets[self.pivots.len()].equal;
    }
}
