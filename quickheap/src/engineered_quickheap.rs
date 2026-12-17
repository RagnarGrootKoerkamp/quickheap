//! # EngineeredSimdQuickHeap: A fast SIMD-based priority queue
//! based on the SimdQuickHeap incorporating results from the thesis 'Engineering Quickheaps'
//!

use crate::ElemT;
use crate::pivots::VecPivotStrategy;
use crate::simd;

use crate::merge_sort_network;

use std::marker::PhantomData;

/* Constants for development testing */
const SIMD_INSERT: bool = false;
const LOWEST_LAYER_SIZE: usize = 16;

/// The default Simd backend, decided at compile time based on the target architecture.
#[cfg(all(target_feature = "avx2", not(target_feature = "avx512f")))]
type Simd = simd::Avx2;
/// The default Simd backend, decided at compile time based on the target architecture.
#[cfg(target_feature = "avx512f")]
type Simd = simd::Avx512;
/// The default Simd backend, decided at compile time based on the target architecture.
#[cfg(target_arch = "aarch64")]
type Simd = simd::Neon;

use crate::{partitioning::VecPartitioning, pivots::LayerSizeDependentPivot};

/// The EngineeredSimdQuickHeap implementation
///
/// - `T`: the element type: `u32`, `i32`, `u64`, or `i64`.
/// - `S`: an optional tag to select the SIMD backend: [`Avx2`], [`Avx512`], or [`Neon`].
pub struct EngineeredSimdQuickHeap<T: crate::ElemT, S: simd::SimdElem<T> = Simd> {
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
    buckets: Vec<Vec<T>>,
    size: usize,
    rebal_it: usize,
    _backend: PhantomData<S>,
}

/// Return a default instance with plenty (128) layers of empty buckets.
impl<T: crate::ElemT + Default, S: simd::SimdElem<T>> Default for EngineeredSimdQuickHeap<T, S> {
    fn default() -> Self {
        Self {
            pivots: Vec::with_capacity(128),
            buckets: (0..128).map(|_| vec![]).collect(),
            size: 0,
            rebal_it: 0,
            _backend: PhantomData,
        }
    }
}

impl<T: crate::ElemT + Default, S: simd::SimdElem<T>> EngineeredSimdQuickHeap<T, S> {
    const N: usize = 16;

    /// Return the total capacity over all buckets.
    pub fn capacity(&self) -> usize {
        self.buckets.iter().map(|b| b.capacity()).sum()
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
    #[inline(never)]
    pub fn push(&mut self, t: T) {
        let target_layer = simd::push_position::<T, S>(&self.pivots, t);

        let layer = &mut self.buckets[target_layer];

        if target_layer == self.pivots.len() && layer.len() < Self::N {
            // Count the number of larger elements in the prefix and insert the new element after them.

            let pos: usize;
            if SIMD_INSERT {
                pos = simd::insert_pos::<T, S>(layer, t);
                debug_assert!(pos == layer.partition_point(|x| *x > t));
            } else {
                pos = layer.partition_point(|x| *x > t);
            }

            layer.insert(pos, t);
        } else {
            layer.push(t);
        }

        self.size += 1;
    }

    /// Pop the smallest element from the priority queue.
    pub fn pop(&mut self) -> Option<T> {
        // If the total size is 0, return none
        if self.size == 0 {
            return None;
        }

        // Split the current layer as long as it is too large.
        if self.buckets[self.pivots.len()].len() > Self::N {
            while self.buckets[self.pivots.len()].len() > Self::N {
                self.partition();
            }

            // Sort final layer decreasing.
            let layer = &mut self.buckets[self.pivots.len()];
            merge_sort_network::sort_small(layer);
        }

        // Find and extract the minimum.
        let layer = &mut self.buckets[self.pivots.len()];
        debug_assert!(!layer.is_empty());

        let min = layer.pop().unwrap();

        // Update the active layer.
        if layer.is_empty() && !self.pivots.is_empty() {
            self.pivots.pop();

            // Sort the new final layer decreasing if it's already small.
            if self.buckets[self.pivots.len()].len() <= Self::N {
                let layer = &mut self.buckets[self.pivots.len()];
                merge_sort_network::sort_small(layer);
            }
        }

        self.size -= 1;

        if self.rebal_it < 1024 {
            self.rebal_it += 1;
        } else {
            self.rebal_it = 0;
            pivot_forgetting(&mut self.pivots, &mut self.buckets);
        }

        Some(min)
    }

    #[inline(never)]
    fn partition(&mut self) {
        let total_layers = self.pivots.len() + 1;

        // Reserve space for an additional L layers when needed.
        if total_layers + 2 * S::L >= self.pivots.capacity() {
            self.pivots.reserve(S::L);
        }

        if total_layers == self.buckets.len() {
            self.buckets.push(vec![]);
        }

        // Alias the current layer (to be split) and the next layer.
        let [cur_layer, next_layer] = &mut self.buckets[self.pivots.len()..=self.pivots.len() + 1]
        else {
            unreachable!()
        };

        let n = cur_layer.len();

        // Sample a pivot using the pivot strategy
        let (pivot, pivot_pos) = LayerSizeDependentPivot::pick(cur_layer);
        self.pivots.push(pivot);

        // Clear the next layer
        next_layer.clear();

        VecPartitioning::<T, S>::partition::<{ simd::SPLIT_PIVOTS_CUR_AND_NEXT }>(
            cur_layer, next_layer, pivot, pivot_pos,
        );

        debug_assert!(next_layer.len() + cur_layer.len() == n);

        // If all elements ended up in the current layer
        if next_layer.is_empty() {
            self.pivots.pop();
        }

        // If we extracted all elements to the next layer
        // because the pivot was the largest one,
        // undo and try again.
        if cur_layer.is_empty() {
            std::mem::swap(cur_layer, next_layer);
            self.pivots.pop();
        }
    }
}

#[inline(always)]
fn pivot_forgetting<T: ElemT>(pivots: &mut Vec<T>, buckets: &mut Vec<Vec<T>>) {
    let mut total: usize = 0;
    let mut layer: usize = pivots.len();
    loop {
        if layer > 0 && buckets[layer].len() + buckets[layer - 1].len() < 2 * total {
            // Merge bucket with next one, forget the pivot of the layer
            if buckets[layer].len() > buckets[layer - 1].len() {
                let (a, b) = buckets.split_at_mut(layer);
                b[0].extend(a[layer - 1].drain(..));
                buckets[layer - 1..].rotate_left(1);
            } else {
                let (a, b) = buckets.split_at_mut(layer);
                a[layer - 1].extend(b[0].drain(..));
                buckets[layer..].rotate_left(1);
            }
            pivots.remove(layer - 1);
        } else if layer == 0 {
            break;
        } else {
            total += buckets[layer].len();
        }
        layer -= 1;
    }
}
