use crate::Heap;
use crate::impls::NoHeap;
use crate::workloads::CountingHeapT;
use sequence_heap_sys::{
    SeqHeapI32, SeqHeapI64, SeqHeapU32, SeqHeapU64, seq_heap_i32_empty, seq_heap_i32_free,
    seq_heap_i32_new, seq_heap_i32_pop, seq_heap_i32_push, seq_heap_i64_empty, seq_heap_i64_free,
    seq_heap_i64_new, seq_heap_i64_pop, seq_heap_i64_push, seq_heap_u32_empty, seq_heap_u32_free,
    seq_heap_u32_new, seq_heap_u32_pop, seq_heap_u32_push, seq_heap_u64_empty, seq_heap_u64_free,
    seq_heap_u64_new, seq_heap_u64_pop, seq_heap_u64_push,
};

macro_rules! impl_sequence_heap {
    ($heap:ident, $t:ty, $pq:ty, $new:ident, $free:ident, $push:ident, $pop:ident, $empty:ident, $counting:ty) => {
        pub struct $heap(*mut $pq);

        impl Drop for $heap {
            fn drop(&mut self) {
                unsafe { $free(self.0) }
            }
        }

        impl Heap<$t> for $heap {
            type CountedHeap = $counting;

            #[inline(always)]
            fn default() -> Self {
                let pq = unsafe { $new() };
                assert!(
                    !pq.is_null(),
                    concat!(stringify!($new), ": allocation failed")
                );
                $heap(pq)
            }

            #[inline(always)]
            fn push(&mut self, t: $t) {
                // The heap reserves the type's lowest and highest values as
                // sentinels. The shift keeps an unsigned 0 off the lower one;
                // the cap keeps MAX - 1 (the clamped workload maximum) off the
                // upper one, so that key pops as MAX - 2.
                unsafe { $push(self.0, t.min(<$t>::MAX - 2) + 1) }
            }

            #[inline(always)]
            fn pop(&mut self) -> Option<$t> {
                unsafe {
                    if $empty(self.0) {
                        None
                    } else {
                        Some($pop(self.0) - 1)
                    }
                }
            }
        }
    };
    (counting: $heap:ident, $t:ty, $pq:ty, $new:ident, $free:ident, $push:ident, $pop:ident, $empty:ident, $reset:ident, $push_cmp:ident, $pop_cmp:ident) => {
        impl_sequence_heap!($heap, $t, $pq, $new, $free, $push, $pop, $empty, NoHeap);

        impl CountingHeapT<$t> for $heap {
            fn reset_comparisons() {
                unsafe { $reset() }
            }
            fn get_comparisons() -> (u64, u64) {
                unsafe { ($push_cmp(), $pop_cmp()) }
            }
        }
    };
}

impl_sequence_heap!(
    SequenceHeapI32,
    i32,
    SeqHeapI32,
    seq_heap_i32_new,
    seq_heap_i32_free,
    seq_heap_i32_push,
    seq_heap_i32_pop,
    seq_heap_i32_empty,
    NoHeap
);
impl_sequence_heap!(
    SequenceHeapI64,
    i64,
    SeqHeapI64,
    seq_heap_i64_new,
    seq_heap_i64_free,
    seq_heap_i64_push,
    seq_heap_i64_pop,
    seq_heap_i64_empty,
    SequenceHeapI64Counting
);
impl_sequence_heap!(
    SequenceHeapU32,
    u32,
    SeqHeapU32,
    seq_heap_u32_new,
    seq_heap_u32_free,
    seq_heap_u32_push,
    seq_heap_u32_pop,
    seq_heap_u32_empty,
    NoHeap
);
impl_sequence_heap!(
    SequenceHeapU64,
    u64,
    SeqHeapU64,
    seq_heap_u64_new,
    seq_heap_u64_free,
    seq_heap_u64_push,
    seq_heap_u64_pop,
    seq_heap_u64_empty,
    NoHeap
);

use sequence_heap_sys::{
    SeqHeapI64Counting, seq_heap_i64_counting_empty, seq_heap_i64_counting_free,
    seq_heap_i64_counting_new, seq_heap_i64_counting_pop, seq_heap_i64_counting_pop_comparisons,
    seq_heap_i64_counting_push, seq_heap_i64_counting_push_comparisons,
    seq_heap_i64_counting_reset_comparisons,
};

impl_sequence_heap!(
    counting:
    SequenceHeapI64Counting, i64, SeqHeapI64Counting,
    seq_heap_i64_counting_new, seq_heap_i64_counting_free,
    seq_heap_i64_counting_push, seq_heap_i64_counting_pop, seq_heap_i64_counting_empty,
    seq_heap_i64_counting_reset_comparisons,
    seq_heap_i64_counting_push_comparisons, seq_heap_i64_counting_pop_comparisons
);

#[cfg(test)]
mod tests {
    use super::*;

    // Workload keys are clamped to [MIN + 1, MAX - 1]; none may hit a sentinel.
    #[test]
    fn extreme_workload_keys_pop_in_order() {
        let mut h = <SequenceHeapI32 as Heap<i32>>::default();
        for k in [i32::MAX - 1, i32::MIN + 1, 0] {
            h.push(k);
        }
        assert_eq!(h.pop(), Some(i32::MIN + 1));
        assert_eq!(h.pop(), Some(0));
        assert_eq!(h.pop(), Some(i32::MAX - 2));
        assert_eq!(h.pop(), None);

        let mut h = <SequenceHeapU32 as Heap<u32>>::default();
        for k in [u32::MAX - 1, 0] {
            h.push(k);
        }
        assert_eq!(h.pop(), Some(0));
        assert_eq!(h.pop(), Some(u32::MAX - 2));
    }
}
