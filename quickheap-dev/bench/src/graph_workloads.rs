use std::hint::black_box;

use crate::dijkstra::{DijkstraQuery, KvDijkstraQuery};
use crate::graph::Graph;
use crate::prim::{KvPrimMST, PrimMST};
use crate::{Heap, KvHeap};

pub trait GraphWorkload {
    fn setup<H: Heap<u64>>(graph: &Graph<u32>) -> impl FnOnce() -> (H, usize, usize);
}

pub trait KvGraphWorkload {
    fn setup_kv<H: KvHeap<u32>>(graph: &Graph<u32>) -> impl FnOnce() -> (H, usize, usize);
}

// One-to-all dijkstra query from a random starting vertex
pub struct DijkstraWorkload;

// Construct mst using the prim algorithm from a random starting vertex
pub struct PrimWorkload;

impl GraphWorkload for DijkstraWorkload {
    fn setup<H: Heap<u64>>(graph: &Graph<u32>) -> impl FnOnce() -> (H, usize, usize) {
        let mut dijkstra = DijkstraQuery::<H>::new(graph);
        move || {
            let (push, pop) = dijkstra.run_all(0);
            (black_box(dijkstra.get_heap()), push, pop)
        }
    }
}

impl KvGraphWorkload for DijkstraWorkload {
    fn setup_kv<H: KvHeap<u32>>(graph: &Graph<u32>) -> impl FnOnce() -> (H, usize, usize) {
        let mut dijkstra = KvDijkstraQuery::<H>::new(graph);
        move || {
            let (push, pop) = dijkstra.run_all(0);
            (black_box(dijkstra.get_heap()), push, pop)
        }
    }
}

impl GraphWorkload for PrimWorkload {
    fn setup<H: Heap<u64>>(graph: &Graph<u32>) -> impl FnOnce() -> (H, usize, usize) {
        let mut prim = PrimMST::<H>::new(graph);
        move || {
            let (push, pop) = prim.compute_mst_from_vertex(0);
            (black_box(prim.get_heap()), push, pop)
        }
    }
}

impl KvGraphWorkload for PrimWorkload {
    fn setup_kv<H: KvHeap<u32>>(graph: &Graph<u32>) -> impl FnOnce() -> (H, usize, usize) {
        let mut prim = KvPrimMST::<H>::new(graph);
        move || {
            let (push, pop) = prim.compute_mst_from_vertex(0);
            (black_box(prim.get_heap()), push, pop)
        }
    }
}
