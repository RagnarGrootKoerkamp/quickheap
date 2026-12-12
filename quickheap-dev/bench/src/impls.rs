use crate::{
    KvHeap,
    workloads::{CountComparisons, CountingHeap, CountingHeapT, Elem},
};
use orx_priority_queue::{DaryHeapOfIndices, HasIndex, PriorityQueue, PriorityQueueDecKey};
use std::ops::{Sub, SubAssign};

use super::Heap;
use std::cmp::Reverse;

pub type BinaryHeap<T> = std::collections::BinaryHeap<Reverse<T>>;
pub type DaryHeap<T, const N: usize> = dary_heap::DaryHeap<Reverse<T>, N>;
pub type OrxDaryHeap<T, const N: usize> = orx_priority_queue::DaryHeap<(), T, N>;
pub type PairingHeap<T> = pheap::PairingHeap<(), T>;
pub type RadixHeap<T> = radix_heap::RadixHeapMap<Reverse<T>, ()>;
pub type WeakHeap<T> = weakheap::WeakHeap<Reverse<T>>;
pub type FibonacciHeap<T> = fibonacci_heap::GenericFibonacciHeap<T>;

/// set-based, so do not support duplicate elements.
pub type BTreeSet<T> = std::collections::BTreeSet<T>;
pub type RevBTreeSet<T> = std::collections::BTreeSet<Reverse<T>>;
pub type IndexSetBTreeSet<T> = indexset::BTreeSet<T>;
pub type IndexSetRevBTreeSet<T> = indexset::BTreeSet<Reverse<T>>;

impl<T: Elem> Heap<T> for BinaryHeap<T> {
    type CountedHeap = CountingHeap<T, BinaryHeap<CountComparisons<T>>>;
    fn default() -> Self {
        BinaryHeap::with_capacity(1 << 20)
    }
    #[inline(always)]
    fn push(&mut self, t: T) {
        self.push(Reverse(t));
    }
    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        Some(self.pop()?.0)
    }
    fn capacity(&self) -> usize {
        self.capacity()
    }
}

impl<T: Elem> Heap<T> for BTreeSet<T> {
    type CountedHeap = CountingHeap<T, BTreeSet<CountComparisons<T>>>;
    fn default() -> Self {
        Default::default()
    }
    #[inline(always)]
    fn push(&mut self, t: T) {
        self.insert(t);
    }
    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        self.pop_first()
    }
}

impl<T: Elem> Heap<T> for RevBTreeSet<T> {
    type CountedHeap = CountingHeap<T, RevBTreeSet<CountComparisons<T>>>;
    fn default() -> Self {
        Default::default()
    }
    #[inline(always)]
    fn push(&mut self, t: T) {
        self.insert(Reverse(t));
    }
    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        Some(self.pop_last()?.0)
    }
}

impl<T: Elem, const N: usize> Heap<T> for OrxDaryHeap<T, N> {
    type CountedHeap = CountingHeap<T, OrxDaryHeap<CountComparisons<T>, N>>;
    #[inline(always)]
    fn default() -> Self {
        Default::default()
    }

    #[inline(always)]
    fn push(&mut self, t: T) {
        orx_priority_queue::PriorityQueue::push(self, (), t);
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        orx_priority_queue::PriorityQueue::pop(self).map(|((), y)| y)
    }
}

impl<T: Elem> Heap<T> for FibonacciHeap<T> {
    type CountedHeap = CountingHeap<T, FibonacciHeap<CountComparisons<T>>>;
    #[inline(always)]
    fn default() -> Self {
        Default::default()
    }

    #[inline(always)]
    fn push(&mut self, t: T) {
        let _ = self.insert(t);
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        self.extract_min()
    }
}

pub struct NoHeap;
impl<T: Elem> Heap<T> for NoHeap {
    type CountedHeap = NoHeap;
    fn default() -> Self {
        unimplemented!()
    }
    fn push(&mut self, _t: T) {
        unimplemented!()
    }
    fn pop(&mut self) -> Option<T> {
        unimplemented!()
    }
}
impl<T: Elem> CountingHeapT<T> for NoHeap {
    fn reset_comparisons() {
        unimplemented!()
    }
    fn get_comparisons() -> (u64, u64) {
        unimplemented!()
    }
}

impl<T: Elem> Heap<T> for PairingHeap<T> {
    type CountedHeap = CountingHeap<T, PairingHeap<CountComparisons<T>>>;
    #[inline(always)]
    fn default() -> Self {
        Default::default()
    }

    #[inline(always)]
    fn push(&mut self, t: T) {
        self.insert((), t);
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        self.delete_min().map(|(_x, y)| y)
    }
}

impl<T: Elem> Heap<T> for RadixHeap<T> {
    type CountedHeap = CountingHeap<T, RadixHeap<CountComparisons<T>>>;
    const MONOTONE: bool = true;

    #[inline(always)]
    fn default() -> Self {
        Default::default()
    }

    #[inline(always)]
    fn push(&mut self, t: T) {
        self.push(Reverse(t), ());
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        self.pop().map(|(k, _v)| k.0)
    }
}

impl<T: Elem, const N: usize> Heap<T> for DaryHeap<T, N> {
    type CountedHeap = CountingHeap<T, DaryHeap<CountComparisons<T>, N>>;
    #[inline(always)]
    fn default() -> Self {
        Default::default()
    }

    #[inline(always)]
    fn push(&mut self, t: T) {
        self.push(Reverse(t))
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        self.pop().map(|x| x.0)
    }
}

impl<T: Elem> Heap<T> for IndexSetBTreeSet<T> {
    type CountedHeap = CountingHeap<T, IndexSetBTreeSet<CountComparisons<T>>>;
    #[inline(always)]
    fn default() -> Self {
        Default::default()
    }

    #[inline(always)]
    fn push(&mut self, t: T) {
        self.insert(t);
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        self.pop_first()
    }
}

impl<T: Elem> Heap<T> for IndexSetRevBTreeSet<T> {
    type CountedHeap = CountingHeap<T, IndexSetRevBTreeSet<CountComparisons<T>>>;
    #[inline(always)]
    fn default() -> Self {
        Default::default()
    }

    #[inline(always)]
    fn push(&mut self, t: T) {
        self.insert(Reverse(t));
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        Some(self.pop_last()?.0)
    }
}

impl<T: Elem> Heap<T> for WeakHeap<T> {
    type CountedHeap = CountingHeap<T, WeakHeap<CountComparisons<T>>>;
    #[inline(always)]
    fn default() -> Self {
        Default::default()
    }

    #[inline(always)]
    fn push(&mut self, t: T) {
        self.push(Reverse(t));
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        Some(self.pop()?.0)
    }
}

// ---------- pheap ----------
impl<T> KvHeap<T> for pheap::PairingHeap<T, T>
where
    T: Elem + PartialEq + Sub<Output = T> + SubAssign,
{
    fn capacity(&self) -> usize {
        0
    }

    fn default() -> Self {
        pheap::PairingHeap::new()
    }

    fn set_max_val(&mut self, _val: usize) {}

    #[inline(always)]
    fn push(&mut self, k: T, v: T) {
        // pheap order: (item, prio)
        self.insert(v, k);
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<(T, T)> {
        // pheap returns (item, prio); KvHeap wants (key, val)
        self.delete_min().map(|(item, prio)| (prio, item))
    }

    #[inline(always)]
    fn decrease_key(&mut self, old_key: T, new_key: T, val: T) {
        // pheap subtracts a delta from the current priority
        self.decrease_prio(&val, old_key - new_key);
    }
}

// ---------- orx: DaryHeapOfIndices (val is the dense index) ----------
impl<T> KvHeap<T> for DaryHeapOfIndices<T, T, 8>
where
    T: Elem + HasIndex,
{
    fn capacity(&self) -> usize {
        0
    }

    fn default() -> Self {
        DaryHeapOfIndices::<T, T, 8>::with_index_bound(1 << 20)
    }

    fn set_max_val(&mut self, val: usize) {
        // positions table must cover every possible val
        *self = DaryHeapOfIndices::<T, T, 8>::with_index_bound(val + 1);
    }

    #[inline(always)]
    fn push(&mut self, k: T, v: T) {
        // fully qualified: PriorityQueue::push, not KvHeap::push (ambiguous otherwise)
        PriorityQueue::push(self, v, k); // orx order: (node, key)
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<(T, T)> {
        PriorityQueue::pop(self).map(|(node, key)| (key, node))
    }

    #[inline(always)]
    fn decrease_key(&mut self, _old_key: T, new_key: T, val: T) {
        PriorityQueueDecKey::decrease_key(self, &val, new_key);
    }
}
