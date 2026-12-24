#[cfg(feature = "perf")]
use perfcnt::{
    AbstractPerfCounter, PerfCounter,
    linux::{CacheId, CacheOpId, CacheOpResultId, HardwareEventType, PerfCounterBuilderLinux},
};

use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time;
use std::{
    any::{TypeId, type_name},
    fs::File,
};

use bench::impls;

use bench::scalar_quickheap::{self, Search};

use orx_priority_queue::DaryHeapOfIndices;

#[cfg(feature = "ffi")]
use bench::{original_quickheap, radix_heap, s3q, sequence_heap};

use quickheap::SimdElem;
use quickheap::pivots::{BranchlessMedianOf3, LayerSizeDependentPivot};
use quickheap_dev::rebal_quickheap::{
    RebalSimdQuickHeap, VecPivotForgetting, VecRandomizedRebalancing,
};

#[cfg(feature = "layer_stats")]
use quickheap_dev::stats::layer_stats;

#[cfg(feature = "partition_stats")]
use quickheap_dev::stats::partition_stats;

use quickheap::simd;
use quickheap::{
    KvSimdQuickHeap, SimdQuickHeap,
    decrease_key::{
        DelTokenCountingBloom, DelTokenHash, DelTokenSort, NoDecreaseKey, SimpleDK, SimpleDKVec,
    },
    engineered_quickheap::EngineeredSimdQuickHeap,
};
use quickheap_dev::ConfigurableSimdQuickHeap;
use quickheap_dev::EqualSimdQuickHeap;
use quickheap_dev::EqualThreeWaySimdQuickHeap;
use quickheap_dev::LazySimdQuickHeap;
use quickheap_dev::MultiSimdQuickHeap;
use quickheap_dev::RadixSimdQuickHeap;
use quickheap_dev::SmallSortSimdQuickHeap;

use quickheap::pivots;

use quickheap_dev::{
    buckets::{
        block_partitioning::{BlockedPartitioning, FlatPartitioning},
        list_block_bucket::ListBlockBucket,
        vec_block_bucket::VecBlockBucket,
        vec_bucket::VecBucket,
    },
    pivot_strategies::{EqualMultiMedianOfM, GeoMultiMedianOfM, MedianOfM},
};

use quickheap_dev::rebalancing_strategies::NoRebalancing;

#[cfg(feature = "rebalancing")]
use quickheap_dev::rebalancing_strategies::{
    ExponentialUpperBoundRebalancing, PivotForgetting, RandomizedRebalancing,
};

#[cfg(feature = "graph_features")]
use bench::{
    dijkstra::DijkstraQuery,
    graph::Graph,
    graph_workloads::{DijkstraWorkload, GraphWorkload, PrimWorkload},
};

#[cfg(any(feature = "decrease_key", feature = "kv_qh"))]
use bench::{KvHeap, graph_workloads::KvGraphWorkload};

use bench::{
    Heap,
    workloads::{self, Elem, Workload},
};

use crate::Pivots::EqualMedianOf2;
use crate::Pivots::MedianOf3;

const REPEATS: usize = 5;

pub struct HeapStats {
    pub capacity: usize,
}

pub trait MetricMeasurement<T> {
    fn new() -> Self
    where
        Self: Sized;
    fn start(&mut self);
    fn reset(&mut self);
    fn stop(&mut self, stats: &HeapStats);
    fn get(&self) -> T;
    fn get_name(&self) -> String;
    fn norm_by_ops(&mut self, ops: usize);
    fn okay(&self) -> bool {
        true
    }
}

struct NanoTimer {
    last_start: time::Instant,
    last_stop: time::Instant,
    measurements: Vec<u128>,
    result: f64,
}
impl MetricMeasurement<f64> for NanoTimer {
    fn new() -> Self
    where
        Self: Sized,
    {
        Self {
            last_start: time::Instant::now(),
            last_stop: time::Instant::now(),
            result: 0f64,
            measurements: vec![],
        }
    }

    fn reset(&mut self) {
        self.measurements.clear();
        self.result = 0f64;
    }

    fn okay(&self) -> bool {
        self.result < 200f64
    }

    fn start(&mut self) {
        self.last_start = time::Instant::now();
        self.last_stop = time::Instant::now();
    }

    fn stop(&mut self, _: &HeapStats) {
        self.last_stop = time::Instant::now();
        self.measurements
            .push((self.last_stop - self.last_start).as_nanos());
    }

    fn norm_by_ops(&mut self, ops: usize) {
        self.measurements.sort();
        let num_measures = self.measurements.len();
        let median = self.measurements[num_measures / 2];
        self.result = median as f64 / ops as f64;
    }

    fn get(&self) -> f64 {
        self.result
    }

    fn get_name(&self) -> String {
        "nano_seconds".to_string()
    }
}

struct MemoryConsumption {
    measurements: Vec<usize>,
    result: f64,
}
impl MetricMeasurement<f64> for MemoryConsumption {
    fn new() -> Self
    where
        Self: Sized,
    {
        Self {
            result: 0f64,
            measurements: vec![],
        }
    }

    fn reset(&mut self) {
        self.measurements.clear();
        self.result = 0f64;
    }

    fn start(&mut self) {}

    fn stop(&mut self, stats: &HeapStats) {
        self.measurements.push(stats.capacity);
    }

    fn norm_by_ops(&mut self, ops: usize) {
        self.measurements.sort();
        let num_measures = self.measurements.len();
        let median = self.measurements[num_measures / 2];
        self.result = median as f64 / ops as f64;
    }

    fn get(&self) -> f64 {
        self.result
    }

    fn get_name(&self) -> String {
        "bytes_per_elem".to_string()
    }
}

struct MeasureLayerStats {
    measurements: Vec<usize>,
    result: usize,
}
impl MetricMeasurement<usize> for MeasureLayerStats {
    fn new() -> Self
    where
        Self: Sized,
    {
        Self {
            result: 0,
            measurements: vec![],
        }
    }

    fn reset(&mut self) {
        #[cfg(feature = "layer_stats")]
        layer_stats::reset();

        self.measurements.clear();
        self.result = 0;
    }

    fn start(&mut self) {
        #[cfg(feature = "layer_stats")]
        quickheap_dev::stats::layer_stats::reset();
    }

    fn stop(&mut self, _: &HeapStats) {
        #[cfg(feature = "layer_stats")]
        {
            self.measurements
                .push(quickheap_dev::stats::layer_stats::median());
        }
    }

    fn norm_by_ops(&mut self, _: usize) {
        self.measurements.sort();
        let num_measures = self.measurements.len();
        let median = self.measurements[num_measures / 2];
        self.result = median;
    }

    fn get(&self) -> usize {
        self.result
    }

    fn get_name(&self) -> String {
        "median_layers".to_string()
    }
}

#[cfg(feature = "perf")]
struct MeasurePerfStats {
    cache_l2: PerfCounter,
    instructions: PerfCounter,
    cycles: PerfCounter,

    branches: PerfCounter,
    branch_misses: PerfCounter,

    cache_l2_measures: Vec<f64>,
    ipc_measures: Vec<f64>,
    instruction_measures: Vec<f64>,
    total_instructions: f64,

    branch_measures: Vec<f64>,
    branch_miss_measures: Vec<f64>,

    cache_miss_l2_result: f64,
    branch_miss_result: f64,
    branches_result: f64,

    ipc: f64,
}
#[cfg(feature = "perf")]
impl MetricMeasurement<String> for MeasurePerfStats {
    fn new() -> Self
    where
        Self: Sized,
    {
        Self {
            cache_l2: PerfCounterBuilderLinux::from_hardware_event(HardwareEventType::CacheMisses)
                .exclude_kernel()
                .finish()
                .expect("Could not create the cache counter."),
            instructions: PerfCounterBuilderLinux::from_hardware_event(
                HardwareEventType::Instructions,
            )
            .exclude_kernel()
            .finish()
            .expect("Could not create the instruction counter."),
            cycles: PerfCounterBuilderLinux::from_hardware_event(HardwareEventType::CPUCycles)
                .exclude_kernel()
                .finish()
                .expect("Could not create the cycle counter."),
            branches: PerfCounterBuilderLinux::from_hardware_event(
                HardwareEventType::BranchInstructions,
            )
            .exclude_kernel()
            .finish()
            .expect("Could not create the branches counter."),
            branch_misses: PerfCounterBuilderLinux::from_hardware_event(
                HardwareEventType::BranchMisses,
            )
            .exclude_kernel()
            .finish()
            .expect("Could not create the branch miss counter."),
            cache_l2_measures: vec![],
            ipc_measures: vec![],
            branch_measures: vec![],
            instruction_measures: vec![],
            branch_miss_measures: vec![],
            cache_miss_l2_result: 0f64,
            branch_miss_result: 0f64,
            branches_result: 0f64,
            ipc: 0f64,
            total_instructions: 0f64,
        }
    }

    fn start(&mut self) {
        self.cache_l2
            .reset()
            .expect("Could not start cache miss counter");
        self.instructions
            .reset()
            .expect("Could not start instructions counter");
        self.cycles.reset().expect("Could not start cycle counter");
        self.branches
            .reset()
            .expect("Could not start branches counter");
        self.branch_misses
            .reset()
            .expect("Could not start branch miss counter");

        self.cache_l2
            .start()
            .expect("Could not start cache miss counter");
        self.instructions
            .start()
            .expect("Could not start instructions counter");
        self.cycles.start().expect("Could not start cycle counter");
        self.branches
            .start()
            .expect("Could not start branches counter");
        self.branch_misses
            .start()
            .expect("Could not start branch miss counter");
    }

    fn reset(&mut self) {
        self.cache_l2_measures.clear();
        self.ipc_measures.clear();
        self.branch_measures.clear();
        self.branch_miss_measures.clear();
        self.instruction_measures.clear();

        self.cache_l2
            .reset()
            .expect("Could not reset cache miss counter");
        self.instructions
            .reset()
            .expect("Could not reset instructions counter");
        self.cycles.reset().expect("Could not reset cycle counter");
        self.branches
            .reset()
            .expect("Could not reset branches counter");
        self.branch_misses
            .reset()
            .expect("Could not reset branch miss counter");
    }

    fn stop(&mut self, _: &HeapStats) {
        self.cache_l2
            .stop()
            .expect("Could not stop cache miss counter");
        self.instructions
            .stop()
            .expect("Could not stop instructions counter");
        self.cycles.stop().expect("Could not stop cycle counter");
        self.branches.stop().expect("Could not stop counter");
        self.branch_misses.stop().expect("Could not stop counter");

        let cache_misses_l2 = self
            .cache_l2
            .read()
            .expect("Could not read cache miss counter") as f64;
        let instructions = self
            .instructions
            .read()
            .expect("Could not read instructions counter") as f64;
        let cycles = self.cycles.read().expect("Could not read cycle counter") as f64;

        let branch_misses = self.branch_misses.read().expect("Could not read counter") as f64;
        let branches = self.branches.read().expect("Could not read counter") as f64;

        self.branch_miss_measures.push(branch_misses);
        self.instruction_measures.push(instructions);
        self.branch_measures.push(branches);
        self.cache_l2_measures.push(cache_misses_l2);
        self.ipc_measures.push(instructions / cycles);
    }

    fn get(&self) -> String {
        format!(
            "{:.2},{:.1},{:.2},{:.2},{:.2}",
            self.cache_miss_l2_result,
            self.ipc,
            self.branches_result,
            self.branch_miss_result,
            self.total_instructions
        )
    }

    fn get_name(&self) -> String {
        "cache_misses_l2,ipc,branches,branch_misses,inst_per_op".to_string()
    }

    fn norm_by_ops(&mut self, ops: usize) {
        let num_measures = self.cache_l2_measures.len();
        self.cache_l2_measures.sort_by(|a, b| a.total_cmp(b));
        self.ipc_measures.sort_by(|a, b| a.total_cmp(b));
        self.branch_measures.sort_by(|a, b| a.total_cmp(b));
        self.branch_miss_measures.sort_by(|a, b| a.total_cmp(b));
        self.instruction_measures.sort_by(|a, b| a.total_cmp(b));

        self.ipc = self.ipc_measures[num_measures / 2];
        self.total_instructions = self.instruction_measures[num_measures / 2] / ops as f64;
        self.cache_miss_l2_result = self.cache_l2_measures[num_measures / 2] / ops as f64;

        self.branches_result = self.branch_measures[num_measures / 2] / ops as f64;
        self.branch_miss_result = self.branch_miss_measures[num_measures / 2] / ops as f64;
    }
}

#[cfg(feature = "partition_stats")]
struct MeasurePartitionStats {
    num_partitions: Vec<usize>,
    partitioned_elems: Vec<usize>,
    total_partitioned_elems: Vec<usize>,
    equal_buckets: Vec<usize>,
    redos: Vec<usize>,

    result: String,
}
#[cfg(feature = "partition_stats")]
impl MetricMeasurement<String> for MeasurePartitionStats {
    fn new() -> Self
    where
        Self: Sized,
    {
        Self {
            result: String::new(),
            num_partitions: vec![],
            partitioned_elems: vec![],
            total_partitioned_elems: vec![],
            equal_buckets: vec![],
            redos: vec![],
        }
    }

    fn reset(&mut self) {
        partition_stats::reset();

        self.num_partitions.clear();
        self.total_partitioned_elems.clear();
        self.partitioned_elems.clear();
        self.equal_buckets.clear();
        self.redos.clear();
    }

    fn start(&mut self) {
        partition_stats::reset();
    }

    fn stop(&mut self, _: &HeapStats) {
        let r = partition_stats::result();
        self.num_partitions.push(r.partitions);
        self.partitioned_elems.push(r.avg_num_elem_partitioned);
        self.total_partitioned_elems
            .push(r.partitions * r.avg_num_elem_partitioned);
        self.redos.push(r.redos);
        self.equal_buckets.push(r.equal_buckets_found);
    }

    fn norm_by_ops(&mut self, _: usize) {
        self.num_partitions.sort();
        self.partitioned_elems.sort();
        self.total_partitioned_elems.sort();
        self.redos.sort();
        self.equal_buckets.sort();

        let num_measures = self.num_partitions.len();
        let median_partitions = self.num_partitions[num_measures / 2];
        let median_elems = self.partitioned_elems[num_measures / 2];
        let median_total = self.total_partitioned_elems[num_measures / 2];
        let median_redos = self.redos[num_measures / 2];
        let median_equals = self.equal_buckets[num_measures / 2];

        self.result = format! {"{},{},{},{},{}", median_partitions, median_elems, median_total, median_redos, median_equals};
    }

    fn get(&self) -> String {
        self.result.clone()
    }

    fn get_name(&self) -> String {
        "num_partitions,avg_partitioned_elems,total_partitioned_elems,redos,equal_buckets"
            .to_string()
    }
}

/*
 * Possible Configuration Parameters
 */
#[derive(Clone, Copy)]
pub enum Type {
    I32,
    I64,
    // U32,
    // U64,
}

#[derive(Clone, Copy)]
pub enum HeapFamily {
    // Baseline SimdQH
    SimdQH,
    // Dev SimdQH
    ConfigSimdQH,
    // Baseline Scalar
    ScalarQHFast,
    // Engineered SQH
    EngineeredSimdQH,

    // Pure SimdQH variants
    RadixSimdQH,
    MultiSimdQH,
    EqualSimdQH,
    ThreeWayEqualSimdQH,
    RebalSimdQHPF,
    RebalSimdQHRR,
    LazySimdQH,
    SmallSortQH,

    // Competitors
    ScalarQH,
    OriginalQH,
    SequenceHeap,
    S3qHeap,
    RadixHeap,
    BinaryHeap,
    Orx8aryHeap,
    WeakHeap,
}

#[derive(Clone, Copy)]
pub enum Work {
    MonotoneCS,
    #[cfg(feature = "wl_many_equal")]
    RandomManyEqual,
    #[cfg(feature = "wl_heapsort")]
    HeapSort,
    #[cfg(feature = "wl_mostly_push_decreasing")]
    MostlyPushDecreasing,
    #[cfg(feature = "wl_random_cs")]
    RandomCS,
    #[cfg(feature = "wl_monotone_wig")]
    MonotoneW,
    #[cfg(feature = "wl_random_wig")]
    RandomW,
}

// Config Parameters for the ConfigSimdQH
#[derive(Clone, Copy)]
pub struct ConfigSimdQH {
    bucket: Buckets,
    pivot: Pivots,
    multi_pivot: Pivots,
    rebal: Rebalancing,
    n: usize,
    sort: bool,
    equal: bool,
    p: usize,
    multi_thresh: usize,
}

impl ConfigSimdQH {
    fn empty() -> Self {
        Self {
            bucket: Buckets::InvalBucket,
            pivot: Pivots::InvalPivot,
            multi_pivot: Pivots::InvalPivot,
            rebal: Rebalancing::InvalRebal,
            n: 0,
            sort: false,
            equal: false,
            p: 0,
            multi_thresh: 0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct ConfigMulti {
    b: usize,
    thresh: usize,
}
impl ConfigMulti {
    fn empty() -> Self {
        Self { b: 0, thresh: 0 }
    }
}

#[derive(Clone, Copy)]
pub struct HeapConfig {
    family: HeapFamily,
    config_simd: ConfigSimdQH,
    config_radix: ConfigMulti,
    config_multi: ConfigMulti,
}

#[derive(Clone, Copy)]
pub enum Buckets {
    InvalBucket,
    Vec,
    VecBucket,
    VecBlock,
    ListBlock,
}

#[derive(Clone, Copy)]
pub enum Pivots {
    InvalPivot,
    Random,
    MedianOf3,
    MedianOf5,
    EqualMedianOf2,
}

#[derive(Clone, Copy)]
pub enum Rebalancing {
    InvalRebal,
    NoRebal,
    #[cfg(feature = "rebalancing")]
    PivotForgetting,
    #[cfg(feature = "rebalancing")]
    RandomizedRebalancing,
    #[cfg(feature = "rebalancing")]
    ExponentialUpperBound,
}

pub enum AnyMeasurement {
    Usize(Box<dyn MetricMeasurement<usize>>),
    U128(Box<dyn MetricMeasurement<u128>>),
    F64(Box<dyn MetricMeasurement<f64>>),
    String(Box<dyn MetricMeasurement<String>>),
}

impl AnyMeasurement {
    fn reset(&mut self) {
        match self {
            Self::Usize(b) => b.reset(),
            Self::U128(b) => b.reset(),
            Self::F64(b) => b.reset(),
            Self::String(b) => b.reset(),
        }
    }

    fn start(&mut self) {
        match self {
            Self::Usize(b) => b.start(),
            Self::U128(b) => b.start(),
            Self::F64(b) => b.start(),
            Self::String(b) => b.start(),
        }
    }

    fn stop(&mut self, stats: &HeapStats) {
        match self {
            Self::Usize(b) => b.stop(stats),
            Self::U128(b) => b.stop(stats),
            Self::F64(b) => b.stop(stats),
            Self::String(b) => b.stop(stats),
        }
    }

    fn norm_by_ops(&mut self, n: usize) {
        match self {
            Self::Usize(b) => b.norm_by_ops(n),
            Self::U128(b) => b.norm_by_ops(n),
            Self::F64(b) => b.norm_by_ops(n),
            Self::String(b) => b.norm_by_ops(n),
        }
    }

    fn get(&mut self) -> String {
        match self {
            Self::Usize(b) => {
                let r = b.get();
                r.to_string()
            }
            Self::U128(b) => {
                let r = b.get();
                r.to_string()
            }
            Self::F64(b) => {
                let r = b.get();
                format!("{:.2}", r)
            }
            Self::String(b) => {
                let r = b.get();
                format!("{}", r)
            }
        }
    }

    fn get_name(&self) -> String {
        match self {
            Self::Usize(b) => b.get_name(),
            Self::U128(b) => b.get_name(),
            Self::F64(b) => b.get_name(),
            Self::String(b) => b.get_name(),
        }
    }

    fn okay(&self) -> bool {
        match self {
            Self::F64(b) => b.okay(),
            _ => true,
        }
    }
}

pub struct Experiment {
    name: String,
    output_name: String,
    ns: Vec<usize>,
    heaps: Vec<HeapConfig>,
    types: Vec<Type>,
    workloads: Vec<Work>,
    metrics: Vec<AnyMeasurement>,
}

#[cfg(feature = "scalar_qh")]
fn scalar_qh() {
    let heap_config = vec![HeapConfig {
        family: HeapFamily::ScalarQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti::empty(),
        config_multi: ConfigMulti::empty(),
    }];

    let nano_timer = AnyMeasurement::F64(Box::new(NanoTimer::new()));

    let mut e = Experiment {
        name: "ScalarQuickHeap".to_string(),
        output_name: "scalar_qh".to_string(),
        ns: (10..=24).step_by(2).map(|i| (2usize).pow(i)).collect(),
        heaps: heap_config,
        workloads: vec![Work::MonotoneCS],
        types: vec![Type::I64],
        metrics: vec![nano_timer],
    };

    run(&mut e);
}

#[cfg(feature = "simd_qh")]
fn simd_qh() {
    let heap_config = vec![
        HeapConfig {
            family: HeapFamily::SimdQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        HeapConfig {
            family: HeapFamily::ScalarQHFast,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        HeapConfig {
            family: HeapFamily::EngineeredSimdQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
    ];

    let nano_timer = AnyMeasurement::F64(Box::new(NanoTimer::new()));

    let mut e = Experiment {
        name: "SimdQuickHeaps".to_string(),
        output_name: "simd_qh".to_string(),
        ns: (10..=24).step_by(2).map(|i| (2usize).pow(i)).collect(),
        heaps: heap_config,
        workloads: vec![Work::MonotoneCS],
        types: vec![Type::I64],
        metrics: vec![nano_timer],
    };

    run(&mut e);
}

#[cfg(feature = "eng_qh")]
fn eng_qh() {
    let heap_config = vec![
        HeapConfig {
            family: HeapFamily::SimdQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        HeapConfig {
            family: HeapFamily::EngineeredSimdQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
    ];

    let nano_timer = AnyMeasurement::F64(Box::new(NanoTimer::new()));

    let mut e = Experiment {
        name: "EngineeredSimdQuickHeap".to_string(),
        output_name: "eng_qh".to_string(),
        ns: (10..=25).step_by(1).map(|i| (2usize).pow(i)).collect(),
        heaps: heap_config,
        workloads: vec![
            Work::MonotoneCS,
            Work::HeapSort,
            Work::MostlyPushDecreasing,
            Work::RandomW,
        ],
        types: vec![Type::I32],
        metrics: vec![nano_timer],
    };

    run(&mut e);
}

#[cfg(feature = "lazy_qh")]
fn lazy_qh() {
    let mut heap_config = vec![];
    #[cfg(feature = "stats")]
    {
        heap_config.push(HeapConfig {
            family: HeapFamily::ConfigSimdQH,
            config_simd: ConfigSimdQH {
                bucket: Buckets::Vec,
                pivot: MedianOf3,
                multi_pivot: EqualMedianOf2,
                rebal: Rebalancing::NoRebal,
                n: 16,
                sort: true,
                equal: false,
                p: 2,
                multi_thresh: 0,
            },
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        })
    }

    #[cfg(not(feature = "stats"))]
    {
        heap_config.push(HeapConfig {
            family: HeapFamily::SimdQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        })
    }

    let mut metrics;
    #[cfg(feature = "stats")]
    {
        let layer_measurement = AnyMeasurement::Usize(Box::new(MeasureLayerStats::new()));
        metrics = vec![layer_measurement];
    }

    heap_config.push(HeapConfig {
        family: HeapFamily::LazySimdQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti::empty(),
        config_multi: ConfigMulti::empty(),
    });

    #[cfg(not(feature = "stats"))]
    {
        let nano_timer = AnyMeasurement::F64(Box::new(NanoTimer::new()));
        metrics = vec![nano_timer];
    }

    let mut e = Experiment {
        name: "LazySimdQuickHeap".to_string(),
        output_name: "lazy_qh".to_string(),
        ns: (10..=24).step_by(2).map(|i| (2usize).pow(i)).collect(),
        heaps: heap_config,
        workloads: vec![Work::MonotoneCS],
        types: vec![Type::I64],
        metrics,
    };

    run(&mut e);
}

#[cfg(feature = "small_sort_qh")]
fn small_sort_qh() {
    let heap_config = vec![
        HeapConfig {
            family: HeapFamily::SimdQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        HeapConfig {
            family: HeapFamily::SmallSortQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
    ];

    let nano_timer = AnyMeasurement::F64(Box::new(NanoTimer::new()));
    let mut metrics = vec![nano_timer];

    #[cfg(feature = "perf")]
    {
        let perf_measure = AnyMeasurement::String(Box::new(MeasurePerfStats::new()));
        metrics.push(perf_measure);
    }

    let mut e = Experiment {
        name: "SmallSortQuickHeap".to_string(),
        output_name: "small_sort_qh".to_string(),
        ns: (10..=24).step_by(2).map(|i| (2usize).pow(i)).collect(),
        heaps: heap_config,
        workloads: vec![Work::MonotoneCS],
        types: vec![Type::I64, Type::I32],
        metrics,
    };

    run(&mut e);
}

#[cfg(feature = "pivots")]
fn pivots() {
    let heap_config = vec![HeapConfig {
        family: HeapFamily::SimdQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti::empty(),
        config_multi: ConfigMulti::empty(),
    }];

    let nano_timer = AnyMeasurement::F64(Box::new(NanoTimer::new()));
    let mut metrics = vec![nano_timer];

    #[cfg(feature = "perf")]
    {
        let perf_measure = AnyMeasurement::String(Box::new(MeasurePerfStats::new()));
        metrics.push(perf_measure);
    }

    let mut e = Experiment {
        name: "Pivots".to_string(),
        output_name: "pivots".to_string(),
        ns: (10..=24).step_by(2).map(|i| (2usize).pow(i)).collect(),
        heaps: heap_config,
        workloads: vec![Work::MonotoneCS],
        types: vec![Type::I64],
        metrics,
    };

    run(&mut e);
}

#[cfg(feature = "buckets")]
fn buckets() {
    let heap_config = vec![
        HeapConfig {
            family: HeapFamily::ConfigSimdQH,
            config_simd: ConfigSimdQH {
                bucket: Buckets::ListBlock,
                pivot: MedianOf3,
                multi_pivot: EqualMedianOf2,
                rebal: Rebalancing::NoRebal,
                n: 16,
                sort: true,
                equal: false,
                p: 2,
                multi_thresh: 0,
            },
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        /*
        HeapConfig {
            family: HeapFamily::SimdQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        HeapConfig {
            family: HeapFamily::ConfigSimdQH,
            config_simd: ConfigSimdQH {
                bucket: Buckets::Vec,
                pivot: MedianOf3,
                multi_pivot: EqualMedianOf2,
                rebal: Rebalancing::NoRebal,
                n: 16,
                sort: true,
                equal: false,
                p: 2,
                multi_thresh: 0,
            },
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        HeapConfig {
            family: HeapFamily::ConfigSimdQH,
            config_simd: ConfigSimdQH {
                bucket: Buckets::VecBlock,
                pivot: MedianOf3,
                multi_pivot: EqualMedianOf2,
                rebal: Rebalancing::NoRebal,
                n: 16,
                sort: true,
                equal: false,
                p: 2,
                multi_thresh: 0,
            },
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        }, */
    ];

    let nano_timer = AnyMeasurement::F64(Box::new(NanoTimer::new()));
    let mut metrics = vec![nano_timer];
    #[cfg(feature = "perf")]
    {
        let perf_measure = AnyMeasurement::String(Box::new(MeasurePerfStats::new()));
        metrics.push(perf_measure);
    }

    let mut e = Experiment {
        name: "Buckets".to_string(),
        output_name: "buckets".to_string(),
        ns: (10..=24).step_by(2).map(|i| (2usize).pow(i)).collect(),
        heaps: heap_config,
        workloads: vec![Work::MonotoneCS],
        types: vec![Type::I32, Type::I64],
        metrics,
    };

    run(&mut e);
}

#[cfg(feature = "competitors")]
fn competitors() {
    let heap_config = vec![
        /* HeapConfig {
            family: HeapFamily::SimdQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        }, */
        HeapConfig {
            family: HeapFamily::ScalarQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        /* HeapConfig {
            family: HeapFamily::OriginalQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        HeapConfig {
            family: HeapFamily::SequenceHeap,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        HeapConfig {
            family: HeapFamily::S3qHeap,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        HeapConfig {
            family: HeapFamily::RadixHeap,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        HeapConfig {
            family: HeapFamily::BinaryHeap,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        HeapConfig {
            family: HeapFamily::Orx8aryHeap,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },
        HeapConfig {
            family: HeapFamily::WeakHeap,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        },*/
    ];

    let nano_timer = AnyMeasurement::F64(Box::new(NanoTimer::new()));

    let mut metrics = vec![nano_timer];

    #[cfg(feature = "perf")]
    {
        let perf_measure = AnyMeasurement::String(Box::new(MeasurePerfStats::new()));
        metrics.push(perf_measure);
    }

    let mut e = Experiment {
        name: "Competitors".to_string(),
        output_name: "competitors".to_string(),
        ns: (10..=22).step_by(2).map(|i| (2usize).pow(i)).collect(),
        heaps: heap_config,
        workloads: vec![Work::MonotoneCS],
        types: vec![Type::I32, Type::I64],
        metrics,
    };

    run(&mut e);
}

#[cfg(feature = "equal_buckets")]
fn equal_buckets() {
    let heap_config;
    #[cfg(not(feature = "stats"))]
    {
        heap_config = vec![
            HeapConfig {
                family: HeapFamily::SimdQH,
                config_simd: ConfigSimdQH::empty(),
                config_radix: ConfigMulti::empty(),
                config_multi: ConfigMulti::empty(),
            },
            HeapConfig {
                family: HeapFamily::EqualSimdQH,
                config_simd: ConfigSimdQH::empty(),
                config_radix: ConfigMulti::empty(),
                config_multi: ConfigMulti::empty(),
            },
            HeapConfig {
                family: HeapFamily::ThreeWayEqualSimdQH,
                config_simd: ConfigSimdQH::empty(),
                config_radix: ConfigMulti::empty(),
                config_multi: ConfigMulti::empty(),
            },
        ];
    }

    #[cfg(feature = "stats")]
    {
        heap_config = vec![
            HeapConfig {
                family: HeapFamily::ConfigSimdQH,
                config_simd: ConfigSimdQH {
                    bucket: Buckets::Vec,
                    pivot: MedianOf3,
                    multi_pivot: EqualMedianOf2,
                    rebal: Rebalancing::NoRebal,
                    n: 16,
                    sort: true,
                    equal: false,
                    p: 2,
                    multi_thresh: 0,
                },
                config_radix: ConfigMulti::empty(),
                config_multi: ConfigMulti::empty(),
            },
            HeapConfig {
                family: HeapFamily::ConfigSimdQH,
                config_simd: ConfigSimdQH {
                    bucket: Buckets::Vec,
                    pivot: MedianOf3,
                    multi_pivot: EqualMedianOf2,
                    rebal: Rebalancing::NoRebal,
                    n: 16,
                    sort: true,
                    equal: true,
                    p: 2,
                    multi_thresh: 0,
                },
                config_radix: ConfigMulti::empty(),
                config_multi: ConfigMulti::empty(),
            },
            HeapConfig {
                family: HeapFamily::ThreeWayEqualSimdQH,
                config_simd: ConfigSimdQH::empty(),
                config_radix: ConfigMulti::empty(),
                config_multi: ConfigMulti::empty(),
            },
        ];
    }

    let mut metrics;
    #[cfg(not(feature = "stats"))]
    {
        let nano_timer = AnyMeasurement::F64(Box::new(NanoTimer::new()));
        metrics = vec![nano_timer];
    }

    #[cfg(feature = "stats")]
    {
        let partition_measure = AnyMeasurement::String(Box::new(MeasurePartitionStats::new()));
        let layer_measure = AnyMeasurement::Usize(Box::new(MeasureLayerStats::new()));
        metrics = vec![layer_measure, partition_measure];
    }

    #[cfg(feature = "perf")]
    {
        let perf_measure = AnyMeasurement::String(Box::new(MeasurePerfStats::new()));
        metrics.push(perf_measure);
    }

    let mut e = Experiment {
        name: "Equal Buckets".to_string(),
        output_name: "equal_buckets".to_string(),
        ns: (11..=25).step_by(2).map(|i| (2usize).pow(i)).collect(),
        heaps: heap_config,
        workloads: vec![Work::MonotoneCS, Work::RandomManyEqual],
        types: vec![Type::I64],
        metrics,
    };

    #[cfg(not(feature = "graph_features"))]
    {
        run(&mut e);
        return;
    }

    #[cfg(feature = "graph_features")]
    {
        println!("Read graphs.");
        let graphs = read_graphs_u32();

        let mut writer;
        let top_line = "simd_backend,workload,heap,instance,nano_seconds\n";
        #[cfg(target_feature = "avx512f")]
        {
            writer = build_writer("equal_buckets_graphs_avx");
            writer.write_all(top_line.as_bytes()).unwrap();
            writer.flush().expect("Flush the writer");

            run_graph::<simd::Avx2, SimdQuickHeap<u64, simd::Avx2>>(&graphs, &mut writer);
            // run_graph::<simd::Avx2, EqualSimdQuickHeap<u64, simd::Avx2>>(&graphs, &mut writer);
            run_graph::<simd::Avx2, EqualThreeWaySimdQuickHeap<u64, simd::Avx2, true>>(
                &graphs,
                &mut writer,
            );

            run_graph::<simd::Avx512, SimdQuickHeap<u64, simd::Avx512>>(&graphs, &mut writer);
            // run_graph::<simd::Avx512, EqualSimdQuickHeap<u64, simd::Avx512>>(&graphs, &mut writer);
            run_graph::<simd::Avx512, EqualThreeWaySimdQuickHeap<u64, simd::Avx512, true>>(
                &graphs,
                &mut writer,
            );
        }

        #[cfg(target_arch = "aarch64")]
        {
            writer = build_writer("equal_buckets_graphs_neon");
            writer.write_all(top_line.as_bytes()).unwrap();
            writer.flush().expect("Flush the writer");

            run_graph::<simd::Neon, SimdQuickHeap<u64, simd::Neon>>(&graphs, &mut writer);
            // run_graph::<simd::Neon, EqualSimdQuickHeap<u64, simd::Neon>>(&graphs, &mut writer);
            run_graph::<simd::Neon, EqualThreeWaySimdQuickHeap<u64, simd::Neon, true>>(
                &graphs,
                &mut writer,
            );
        }
    }
}

#[cfg(feature = "rebalancing")]
fn rebalancing() {
    let mut heap_config = vec![];

    /*
    #[cfg(feature = "stats")]
    {
        heap_config.push(HeapConfig {
            family: HeapFamily::ConfigSimdQH,
            config_simd: ConfigSimdQH {
                bucket: Buckets::Vec,
                pivot: MedianOf3,
                multi_pivot: EqualMedianOf2,
                rebal: Rebalancing::NoRebal,
                n: 16,
                sort: true,
                equal: false,
                p: 2,
                multi_thresh: 0,
            },
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        });
    }

    #[cfg(not(feature = "stats"))]
    {
        heap_config.push(HeapConfig {
            family: HeapFamily::SimdQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        });
    }

    heap_config.push(HeapConfig {
        family: HeapFamily::RebalSimdQHPF,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti::empty(),
        config_multi: ConfigMulti::empty(),
    });
     */

    heap_config.push(HeapConfig {
        family: HeapFamily::RebalSimdQHRR,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti::empty(),
        config_multi: ConfigMulti::empty(),
    });

    /*
    heap_config.push(HeapConfig {
        family: HeapFamily::ConfigSimdQH,
        config_simd: ConfigSimdQH {
            bucket: Buckets::Vec,
            pivot: MedianOf3,
            multi_pivot: EqualMedianOf2,
            rebal: Rebalancing::ExponentialUpperBound,
            n: 16,
            sort: true,
            equal: false,
            p: 2,
            multi_thresh: 0,
        },
        config_radix: ConfigMulti::empty(),
        config_multi: ConfigMulti::empty(),
    }); */

    let mut metrics;
    #[cfg(not(feature = "stats"))]
    {
        let nano_timer = AnyMeasurement::F64(Box::new(NanoTimer::new()));
        let memory_measure = AnyMeasurement::F64(Box::new(MemoryConsumption::new()));
        metrics = vec![nano_timer, memory_measure];
    }

    #[cfg(feature = "perf")]
    {
        let perf = AnyMeasurement::String(Box::new(MeasurePerfStats::new()));
        metrics.push(perf);
    }

    #[cfg(feature = "stats")]
    {
        let layer_measure = AnyMeasurement::Usize(Box::new(MeasureLayerStats::new()));
        let partition_measure = AnyMeasurement::String(Box::new(MeasurePartitionStats::new()));
        metrics = vec![layer_measure, partition_measure];
    }

    let mut e = Experiment {
        name: "Rebalancing".to_string(),
        output_name: "rebalancing".to_string(),
        ns: (10..=24).step_by(2).map(|i| (2usize).pow(i)).collect(),
        heaps: heap_config,
        workloads: vec![Work::MostlyPushDecreasing, Work::MonotoneCS],
        types: vec![Type::I64],
        metrics,
    };

    run(&mut e);
}

#[cfg(feature = "radix")]
fn radix() {
    let mut heap_config = vec![];

    #[cfg(feature = "stats")]
    {
        heap_config.push(HeapConfig {
            family: HeapFamily::ConfigSimdQH,
            config_simd: ConfigSimdQH {
                bucket: Buckets::Vec,
                pivot: MedianOf3,
                multi_pivot: EqualMedianOf2,
                rebal: Rebalancing::NoRebal,
                n: 16,
                sort: true,
                equal: false,
                p: 2,
                multi_thresh: 0,
            },
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        })
    }

    #[cfg(not(feature = "stats"))]
    {
        heap_config.push(HeapConfig {
            family: HeapFamily::SimdQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        })
    }

    heap_config.push(HeapConfig {
        family: HeapFamily::RadixSimdQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti { b: 1, thresh: 0 },
        config_multi: ConfigMulti::empty(),
    });

    heap_config.push(HeapConfig {
        family: HeapFamily::RadixSimdQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti { b: 2, thresh: 2048 },
        config_multi: ConfigMulti::empty(),
    });

    heap_config.push(HeapConfig {
        family: HeapFamily::RadixSimdQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti {
            b: 2,
            thresh: 524288,
        },
        config_multi: ConfigMulti::empty(),
    });

    heap_config.push(HeapConfig {
        family: HeapFamily::RadixSimdQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti {
            b: 3,
            thresh: 524288,
        },
        config_multi: ConfigMulti::empty(),
    });

    let mut metrics;
    #[cfg(feature = "stats")]
    {
        let layer_measurement = AnyMeasurement::Usize(Box::new(MeasureLayerStats::new()));
        metrics = vec![layer_measurement];
    }

    #[cfg(not(feature = "stats"))]
    {
        let nano_timer = AnyMeasurement::F64(Box::new(NanoTimer::new()));
        metrics = vec![nano_timer];
    }

    #[cfg(feature = "perf")]
    {
        let perf_measure = AnyMeasurement::String(Box::new(MeasurePerfStats::new()));
        metrics.push(perf_measure);
    }

    let mut e = Experiment {
        name: "Radix Partitioning".to_string(),
        output_name: "radix".to_string(),
        ns: (11..=25).step_by(2).map(|i| (2usize).pow(i)).collect(),
        heaps: heap_config,
        workloads: vec![Work::MonotoneCS],
        types: vec![Type::I32, Type::I64],
        metrics,
    };

    run(&mut e);
}

#[cfg(feature = "multiway")]
fn multiway() {
    let mut heap_config = vec![];

    #[cfg(feature = "stats")]
    {
        heap_config.push(HeapConfig {
            family: HeapFamily::ConfigSimdQH,
            config_simd: ConfigSimdQH {
                bucket: Buckets::Vec,
                pivot: MedianOf3,
                multi_pivot: EqualMedianOf2,
                rebal: Rebalancing::NoRebal,
                n: 16,
                sort: true,
                equal: false,
                p: 2,
                multi_thresh: 0,
            },
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        })
    }

    #[cfg(not(feature = "stats"))]
    {
        heap_config.push(HeapConfig {
            family: HeapFamily::SimdQH,
            config_simd: ConfigSimdQH::empty(),
            config_radix: ConfigMulti::empty(),
            config_multi: ConfigMulti::empty(),
        })
    }

    heap_config.push(HeapConfig {
        family: HeapFamily::MultiSimdQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti::empty(),
        config_multi: ConfigMulti { b: 4, thresh: 2048 },
    });

    heap_config.push(HeapConfig {
        family: HeapFamily::MultiSimdQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti::empty(),
        config_multi: ConfigMulti {
            b: 4,
            thresh: 262144,
        },
    });

    heap_config.push(HeapConfig {
        family: HeapFamily::MultiSimdQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti::empty(),
        config_multi: ConfigMulti {
            b: 4,
            thresh: 524288,
        },
    });

    heap_config.push(HeapConfig {
        family: HeapFamily::MultiSimdQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti::empty(),
        config_multi: ConfigMulti { b: 5, thresh: 2048 },
    });

    heap_config.push(HeapConfig {
        family: HeapFamily::MultiSimdQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti::empty(),
        config_multi: ConfigMulti {
            b: 5,
            thresh: 262144,
        },
    });

    heap_config.push(HeapConfig {
        family: HeapFamily::MultiSimdQH,
        config_simd: ConfigSimdQH::empty(),
        config_radix: ConfigMulti::empty(),
        config_multi: ConfigMulti {
            b: 5,
            thresh: 524288,
        },
    });

    let mut metrics;
    #[cfg(feature = "stats")]
    {
        let layer_measurement = AnyMeasurement::Usize(Box::new(MeasureLayerStats::new()));
        metrics = vec![layer_measurement]
    }

    #[cfg(not(feature = "stats"))]
    {
        let nano_timer = AnyMeasurement::F64(Box::new(NanoTimer::new()));
        metrics = vec![nano_timer];
    }

    #[cfg(feature = "perf")]
    {
        let perf_measure = AnyMeasurement::String(Box::new(MeasurePerfStats::new()));
        metrics.push(perf_measure);
    }

    let mut e = Experiment {
        name: "Multiway Partitioning".to_string(),
        output_name: "multiway".to_string(),
        ns: (11..=25).step_by(2).map(|i| (2usize).pow(i)).collect(),
        heaps: heap_config,
        workloads: vec![Work::MonotoneCS, Work::HeapSort],
        types: vec![Type::I64],
        metrics,
    };

    run(&mut e);
}

#[cfg(feature = "graph_features")]
fn read_paths() -> Vec<PathBuf> {
    // Scan `path` for all input files.
    let path = PathBuf::from("input/");
    let mut paths = vec![];
    let entries = std::fs::read_dir(&path).expect("Could not read input directory");
    for entry in entries {
        let entry = entry.expect("Could not read entry in input directory");
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("gr") {
            paths.push(path);
        }
    }
    paths
}

#[cfg(feature = "graph_features")]
fn read_graphs_u64() -> Vec<(String, Graph<u64>)> {
    let paths = read_paths();
    let mut graphs: Vec<(String, Graph<u64>)> = vec![];
    // Load all the graphs into memory
    for path in paths {
        let graph = Graph::<u64>::from_dimacs_instance(&path);
        eprintln!(
            "Loaded graph {} with {} vertices and {} edges",
            path.to_string_lossy(),
            graph.num_vertices(),
            graph.num_edges()
        );
        graphs.push((path.to_string_lossy().to_string(), graph));
    }

    graphs
}

#[cfg(feature = "graph_features")]
fn read_graphs_u32() -> Vec<(String, Graph<u32>)> {
    let paths = read_paths();
    let mut graphs: Vec<(String, Graph<u32>)> = vec![];
    // Load all the graphs into memory
    for path in paths {
        let graph = Graph::<u32>::from_dimacs_instance(&path);
        eprintln!(
            "Loaded graph {} with {} vertices and {} edges",
            path.to_string_lossy(),
            graph.num_vertices(),
            graph.num_edges()
        );
        graphs.push((path.to_string_lossy().to_string(), graph));
    }

    graphs
}

#[cfg(feature = "graph_features")]
fn run_graph<S: SimdElem<u64>, H: Heap<u64>>(
    graphs: &Vec<(String, Graph<u32>)>,
    writer: &mut BufWriter<File>,
) {
    println!("Run heap {}", sanitize(type_name::<H>().to_owned()));

    for (instance, graph) in graphs {
        println!("Run instance {}", instance);

        // Run once to warm up caches
        let f = DijkstraWorkload::setup::<H>(graph);
        f();

        #[cfg(feature = "perf")]
        let mut perf_measure = MeasurePerfStats::new();
        let mut nano_timer = NanoTimer::new();

        #[cfg(feature = "perf")]
        perf_measure.reset();
        nano_timer.reset();

        println!("Run Dijkstra");
        let mut total_push_cnt = 0;
        let mut total_pop_cnt = 0;
        for _ in 0..REPEATS {
            let f = DijkstraWorkload::setup::<H>(graph);

            #[cfg(feature = "perf")]
            perf_measure.start();

            nano_timer.start();

            let start = std::time::Instant::now();
            let (h, push_count, pop_count) = f();
            total_push_cnt += push_count;
            total_pop_cnt += pop_count;

            let nanos = start.elapsed().as_nanos() as f64;

            let stats = HeapStats {
                capacity: h.capacity(),
            };

            #[cfg(feature = "perf")]
            perf_measure.stop(&stats);

            nano_timer.stop(&stats);
        }

        // Generate the result line for this config
        let mut result: String = String::new();
        result.push_str(std::any::type_name::<S>());
        result.push_str(",");
        result.push_str("DijkstraWorkload,");
        result.push_str("\"");
        result.push_str(&sanitize_heap(sanitize(
            std::any::type_name::<H>().to_owned(),
        )));
        result.push_str("\",");
        result.push_str(instance);

        let ops = (total_push_cnt + total_pop_cnt) / (2 * REPEATS);

        nano_timer.norm_by_ops(ops);
        let s = format!("{:.2}", nano_timer.get());
        result.push_str(",");
        result.push_str(&s);
        nano_timer.reset();

        #[cfg(feature = "perf")]
        {
            perf_measure.norm_by_ops(ops);
            let s = perf_measure.get();
            result.push_str(",");
            result.push_str(&s);
            perf_measure.reset();
        }

        result.push_str("\n");

        writer.write_all(sanitize(result).as_bytes()).unwrap();
        writer.flush().unwrap();

        #[cfg(feature = "kv_graph")]
        {
            return;
        }

        if !H::MONOTONE {
            println!("Run Prim");
            let f = PrimWorkload::setup::<H>(graph);
            f();

            let mut total_push_cnt = 0;
            let mut total_pop_cnt = 0;
            for _ in 0..REPEATS {
                let f = PrimWorkload::setup::<H>(graph);

                #[cfg(feature = "perf")]
                perf_measure.start();
                nano_timer.start();

                let (h, push_count, pop_count) = f();

                let stats = HeapStats {
                    capacity: h.capacity(),
                };

                #[cfg(feature = "perf")]
                perf_measure.stop(&stats);
                nano_timer.stop(&stats);

                total_push_cnt += push_count;
                total_pop_cnt += pop_count;
            }

            // Generate the result line for this config
            let mut result: String = String::new();
            result.push_str(std::any::type_name::<S>());
            result.push_str(",");
            result.push_str("PrimWorkload,");
            result.push_str("\"");
            result.push_str(&sanitize_heap(sanitize(
                std::any::type_name::<H>().to_owned(),
            )));
            result.push_str("\",");
            result.push_str(instance);

            let ops = (total_push_cnt + total_pop_cnt) / (2 * REPEATS);

            nano_timer.norm_by_ops(ops);
            let s = format!("{:.2}", nano_timer.get());
            result.push_str(",");
            result.push_str(&s);
            nano_timer.reset();

            #[cfg(feature = "perf")]
            {
                perf_measure.norm_by_ops(ops);
                let s = perf_measure.get();
                result.push_str(",");
                result.push_str(&s);
                perf_measure.reset();
            }

            result.push_str("\n");

            writer.write_all(sanitize(result).as_bytes()).unwrap();
            writer.flush().unwrap();
        }
    }
}

#[cfg(any(feature = "decrease_key", feature = "kv_qh"))]
fn run_kv_graph<S: SimdElem<u32>, H: KvHeap<u32>, W: KvGraphWorkload>(
    graphs: &Vec<(String, Graph<u32>)>,
    writer: &mut BufWriter<File>,
) {
    println!(
        "Run heap {} on workload {}",
        sanitize(type_name::<H>().to_owned()),
        sanitize(type_name::<W>().to_owned())
    );

    #[cfg(feature = "perf")]
    let mut perf_measure = MeasurePerfStats::new();

    for (instance, graph) in graphs {
        println!("Run instance {}", instance);

        if sanitize(type_name::<H>().to_owned()) == "pheap::ph::PairingHeap<u32,u32>"
            && instance[0..9] == *"input/rhg"
        {
            println!("Filter rhg for pairing heap");
            continue;
        }

        // Run once to warm up caches
        let f = W::setup_kv::<H>(graph);
        f();

        let mut all_nanos = vec![];
        let mut all_mem = vec![];

        #[cfg(feature = "perf")]
        perf_measure.reset();

        let mut total_push_cnt = 0;
        let mut total_pop_cnt = 0;

        let vertices = graph.num_vertices();

        for _ in 0..REPEATS {
            let f = W::setup_kv::<H>(graph);

            #[cfg(feature = "perf")]
            perf_measure.start();
            let start = std::time::Instant::now();
            let (h, push_count, pop_count) = f();
            let nanos = start.elapsed().as_nanos() as f64;

            total_push_cnt += push_count;
            total_pop_cnt += pop_count;

            let capacity = h.capacity();
            let stats = HeapStats { capacity };

            #[cfg(feature = "perf")]
            perf_measure.stop(&stats);

            all_nanos.push((2f64 * nanos) / (push_count + pop_count) as f64);
            all_mem.push(capacity as f64 / vertices as f64);
        }

        #[cfg(feature = "perf")]
        perf_measure.norm_by_ops((total_push_cnt + total_pop_cnt) / (2 * REPEATS));

        all_nanos.sort_by(|a, b| a.partial_cmp(b).unwrap());
        all_mem.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let median_time = all_nanos[all_nanos.len() / 2];
        let median_mem = all_mem[all_mem.len() / 2];

        let mut line;
        #[cfg(feature = "kv_qh")]
        {
            line = format!(
                "{},{},{},{},{:.1}",
                type_name::<S>(),
                type_name::<W>(),
                type_name::<H>(),
                instance,
                median_time
            );
        }

        #[cfg(not(feature = "kv_qh"))]
        {
            line = format!(
                "{},{},{},{},{:.1},{:.2}",
                type_name::<S>(),
                type_name::<W>(),
                type_name::<H>(),
                instance,
                median_time,
                median_mem
            );
        }

        #[cfg(feature = "perf")]
        {
            line += ",";
            line += &perf_measure.get();
        }

        line += "\n";

        writer
            .write_all(sanitize_graph(sanitize(line)).as_bytes())
            .unwrap();
        writer.flush().unwrap();
    }
}

#[cfg(feature = "graphs")]
fn graphs() {
    println!("Run experiment graphs.");

    println!("Read graphs.");
    let graphs = read_graphs_u32();

    let mut writer;
    let top_line = "simd_backend,workload,heap,instance,nano_seconds,cache_misses_l2,ipc,branches,branch_misses\n";

    #[cfg(target_feature = "avx512f")]
    type PlaceholderSimd = simd::Avx2;

    #[cfg(target_arch = "aarch64")]
    type PlaceholderSimd = simd::Neon;

    #[cfg(target_feature = "avx512f")]
    {
        writer = build_writer("graphs_avx");
        writer.write_all(top_line.as_bytes()).unwrap();

        writer.flush().expect("Flush the writer");

        run_graph::<simd::Avx2, KvSimdQuickHeap<u64, simd::Avx2>>(&graphs, &mut writer);
        run_graph::<simd::Avx2, KvSimdQuickHeap<u64, simd::Avx512>>(&graphs, &mut writer);

        run_graph::<simd::Avx2, SimdQuickHeap<u64, simd::Avx2>>(&graphs, &mut writer);
        run_graph::<simd::Avx512, SimdQuickHeap<u64, simd::Avx512>>(&graphs, &mut writer);
    }

    #[cfg(target_arch = "aarch64")]
    {
        writer = build_writer("graphs_neon");
        writer.write_all(top_line.as_bytes()).unwrap();

        run_graph::<simd::Neon, SimdQuickHeap<u64, Neon>>(&graphs, &mut writer);
    }

    // Run the other competitors
    run_graph::<
        PlaceholderSimd,
        scalar_quickheap::ScalarQuickHeap<u64, 3, false, { Search::LinearScan }>,
    >(&graphs, &mut writer);

    run_graph::<
        PlaceholderSimd,
        scalar_quickheap::ScalarQuickHeap<u64, 3, false, { Search::Hybrid }, true>,
    >(&graphs, &mut writer);

    run_graph::<PlaceholderSimd, original_quickheap::OriginalQuickHeapU64>(&graphs, &mut writer);
    run_graph::<PlaceholderSimd, sequence_heap::SequenceHeapU64>(&graphs, &mut writer);
    run_graph::<PlaceholderSimd, s3q::S3qHeapU64>(&graphs, &mut writer);
    run_graph::<PlaceholderSimd, radix_heap::RadixHeapU64>(&graphs, &mut writer);

    run_graph::<PlaceholderSimd, impls::BinaryHeap<u64>>(&graphs, &mut writer);
    run_graph::<PlaceholderSimd, impls::OrxDaryHeap<u64, 8>>(&graphs, &mut writer);
    run_graph::<PlaceholderSimd, impls::WeakHeap<u64>>(&graphs, &mut writer);
}

#[cfg(feature = "decrease_key")]
fn decrease_key() {
    println!("Run experiment decrease_key.");

    println!("Read graphs.");
    let graphs = read_graphs_u32();

    let mut writer;
    let mut top_line =
        "simd_backend,workload,heap,instance,nano_seconds,bytes_per_elem".to_string();

    #[cfg(feature = "perf")]
    {
        top_line += ",cache_misses_l2,ipc,branches,branch_misses";
    }

    top_line += "\n";

    #[cfg(target_feature = "avx512f")]
    {
        use bench::graph_workloads::DijkstraWorkload;

        writer = build_writer("decrease_key_avx");
        writer.write_all(top_line.as_bytes()).unwrap();

        writer.flush().expect("Flush the writer");

        run_kv_graph::<simd::Avx512, pheap::PairingHeap<u32, u32>, DijkstraWorkload>(
            &graphs,
            &mut writer,
        );

        run_kv_graph::<simd::Avx512, DaryHeapOfIndices<u32, u32, 8>, DijkstraWorkload>(
            &graphs,
            &mut writer,
        );

        /*

        // Run all the competitors
        run_kv_graph::<simd::Avx2, KvSimdQuickHeap<u32, simd::Avx2, SimpleDK<u32>>, DijkstraWorkload>(
            &graphs,
            &mut writer,
        );
        run_kv_graph::<simd::Avx2, KvSimdQuickHeap<u32, simd::Avx2, SimpleDKVec>, DijkstraWorkload>(
            &graphs,
            &mut writer,
        );
        run_kv_graph::<
            simd::Avx2,
            KvSimdQuickHeap<u32, simd::Avx2, DelTokenSort<u32, simd::Avx2>>,
            DijkstraWorkload,
        >(&graphs, &mut writer);
        run_kv_graph::<
            simd::Avx2,
            KvSimdQuickHeap<u32, simd::Avx2, DelTokenHash<u32, simd::Avx2>>,
            DijkstraWorkload,
        >(&graphs, &mut writer);

        run_kv_graph::<
            simd::Avx512,
            KvSimdQuickHeap<u32, simd::Avx512, SimpleDK<u32>>,
            DijkstraWorkload,
        >(&graphs, &mut writer);
        run_kv_graph::<
            simd::Avx512,
            KvSimdQuickHeap<u32, simd::Avx512, SimpleDKVec>,
            DijkstraWorkload,
        >(&graphs, &mut writer);
        run_kv_graph::<
            simd::Avx512,
            KvSimdQuickHeap<u32, simd::Avx512, DelTokenSort<u32, simd::Avx512>>,
            DijkstraWorkload,
        >(&graphs, &mut writer);
        run_kv_graph::<
            simd::Avx512,
            KvSimdQuickHeap<u32, simd::Avx512, DelTokenHash<u32, simd::Avx512>>,
            DijkstraWorkload,
        >(&graphs, &mut writer); */
    }

    /*
    #[cfg(target_arch = "aarch64")]
    {
        writer = build_writer("decrease_key_neon");
        writer.write_all(top_line.as_bytes());

        run_kv_graph::<simd::Neon, KvSimdQuickHeap<u32, simd::Neon, SimpleDK<u64>>>(
            &graphs,
            &mut writer,
        );
        run_kv_graph::<simd::Neon, KvSimdQuickHeap<u64, simd::Neon, DelTokenSort<u64, simd::Neon>>>(
            &graphs,
            &mut writer,
        );
        run_kv_graph::<simd::Neon, KvSimdQuickHeap<u64, simd::Neon, DelTokenHash<u64, simd::Neon>>>(
            &graphs,
            &mut writer,
        );
    } */
}

#[cfg(feature = "kv_qh")]
fn kv_qh() {
    println!("Run experiment kv_qh.");

    println!("Read graphs.");
    let graphs = read_graphs_u32();

    let mut writer;
    let mut top_line = "simd_backend,workload,heap,instance,nano_seconds".to_string();

    #[cfg(feature = "perf")]
    {
        top_line += ",cache_misses_l2,ipc,branches,branch_misses,inst_per_op";
    }

    top_line += "\n";

    #[cfg(target_feature = "avx512f")]
    {
        writer = build_writer("kv_qh_avx");
        writer.write_all(top_line.as_bytes()).unwrap();

        writer.flush().expect("Flush the writer");

        run_kv_graph::<simd::Avx2, KvSimdQuickHeap<u32, simd::Avx2, SimpleDKVec>, DijkstraWorkload>(
            &graphs,
            &mut writer,
        );
        run_kv_graph::<simd::Avx2, KvSimdQuickHeap<u32, simd::Avx2, NoDecreaseKey>, PrimWorkload>(
            &graphs,
            &mut writer,
        );

        run_kv_graph::<
            simd::Avx512,
            KvSimdQuickHeap<u32, simd::Avx512, SimpleDKVec>,
            DijkstraWorkload,
        >(&graphs, &mut writer);
        run_kv_graph::<simd::Avx512, KvSimdQuickHeap<u32, simd::Avx512, NoDecreaseKey>, PrimWorkload>(
            &graphs,
            &mut writer,
        );

        run_graph::<simd::Avx2, SimdQuickHeap<u64, simd::Avx2>>(&graphs, &mut writer);
        run_graph::<simd::Avx512, SimdQuickHeap<u64, simd::Avx512>>(&graphs, &mut writer);
    }
}

fn sanitize_heap(s: String) -> String {
    s.replace(",Avx2", "")
        .replace(",Avx512", "")
        .replace(",Neon", "")
        .replace("Neon,", "")
        .replace("Avx2,", "")
        .replace("Avx512,", "")
}

fn sanitize(s: String) -> String {
    s.replace("simd::", "")
        .replace("alloc::vec::", "")
        .replace("vec_block_bucket::", "")
        .replace(" ", "")
        .replace("input/", "")
        .replace("_graph.gr", "")
        .replace("sort_network_quickheap::", "")
        .replace("sequence_heap::", "")
        .replace("lazy_quickheap::", "")
        .replace("three_way_quickheap::", "")
        .replace("equal_quickheap::", "")
        .replace("rebal_quickheap::", "")
        .replace("engineered_quickheap::", "")
        .replace("pivots::", "")
        .replace("multi_quickheap::", "")
        .replace("s3q::", "")
        .replace("radix_heap::", "")
        .replace("scalar_quickheap::", "")
        .replace("original_quickheap::", "")
        .replace("Search::", "")
        .replace("alloc::collections::binary_heap::", "")
        .replace("orx_priority_queue::dary::daryheap::", "")
        .replace("weakheap::", "")
        .replace("radix_quickheap::", "")
        .replace("quickheap_dev::", "")
        .replace("quickheap::", "")
        .replace("buckets::", "")
        .replace("<i32,", "<")
        .replace("<i64,", "<")
        .replace("<i32>", "")
        .replace("<i64>", "")
        .replace("<Neon>", "")
        .replace("<Avx2>", "")
        .replace("<Avx512>", "")
        .replace("<Avx2>", "")
        .replace("<Avx512>", "")
        .replace("vec_bucket::", "")
        .replace("decrease_key::", "")
        .replace("rebalancing_strategies::", "")
        .replace("pivot_strategies::", "")
        .replace("block_partitioning::", "")
        .replace("bench::", "")
        .replace("workloads::", "")
        .replace("list_block_bucket::", "")
        .replace("I32", "")
        .replace("I64", "")
        .replace("U32", "")
        .replace("U64", "")
        .replace("", "")
        .replace("", "")
        .replace("", "")
        .replace("", "")
        .replace("", "")
        .replace("", "")
}

#[cfg(feature = "graph_features")]
fn sanitize_graph(s: String) -> String {
    s.replace(",Avx2", "")
        .replace(",Avx512", "")
        .replace(",Neon", "")
        .replace("u64", "")
        .replace("<>", "")
        .replace("<,", "<")
}

#[cfg(not(feature = "graph_features"))]
fn run_config<T: Elem, S: SimdElem<T>, H: Heap<T>, W: Workload>(
    e: &mut Experiment,
    writer: &mut BufWriter<File>,
) {
    println!(
        "Run heap: {}",
        sanitize_heap(sanitize(std::any::type_name::<H>().to_owned()))
    );
    for &n in e.ns.iter() {
        // Warm up run
        let f = W::setup::<T, H>(n as u64);
        f();

        // Reset all metrics
        for metric in e.metrics.iter_mut() {
            metric.reset();
        }

        for _ in 0..REPEATS {
            // Perform the setup
            let f = W::setup::<T, H>(n as u64);

            // Start all metrics
            for metric in e.metrics.iter_mut() {
                metric.start();
            }

            let h = f();

            let stats = HeapStats {
                capacity: h.capacity(),
            };

            // Stop all metrics
            for metric in e.metrics.iter_mut() {
                metric.stop(&stats);
            }
        }

        // Generate the result line for this config
        let mut result: String = String::new();

        result.push_str(std::any::type_name::<T>());
        result.push_str(",");
        result.push_str(std::any::type_name::<S>());
        result.push_str(",");
        result.push_str(&n.to_string());
        result.push_str(",");
        result.push_str(std::any::type_name::<W>());
        result.push_str(",");
        result.push_str("\"");
        result.push_str(&sanitize_heap(sanitize(
            std::any::type_name::<H>().to_owned(),
        )));
        result.push_str("\"");

        let mut okay = true;
        for metric in e.metrics.iter_mut() {
            metric.norm_by_ops(n * W::NORMALIZATION as usize);
            let s = metric.get();
            result.push_str(",");
            result.push_str(&s);

            okay = okay && metric.okay();

            metric.reset();
        }

        result.push_str("\n");

        writer
            .write_all(sanitize(result).as_bytes())
            .expect("Something went wrong writing to the file.");
        writer
            .flush()
            .expect("Something went wrong writing to the file.");

        if !okay {
            println!("Exit config early.");
            return;
        }
    }
}

macro_rules! dispatch_multi_ll {
    ($e:expr, $t:ty, $w:ty, $simd:ty, $b:literal, $ll:expr, $writer: expr) => {
        match $ll {
            512 => run_config::<$t, $simd, MultiSimdQuickHeap<$t, $simd, $b, 512>, $w>($e, $writer),
            1024 => {
                run_config::<$t, $simd, MultiSimdQuickHeap<$t, $simd, $b, 1024>, $w>($e, $writer)
            }
            2048 => {
                run_config::<$t, $simd, MultiSimdQuickHeap<$t, $simd, $b, 2048>, $w>($e, $writer)
            }
            32768 => {
                run_config::<$t, $simd, MultiSimdQuickHeap<$t, $simd, $b, 32768>, $w>($e, $writer)
            }
            262144 => {
                run_config::<$t, $simd, MultiSimdQuickHeap<$t, $simd, $b, 262144>, $w>($e, $writer)
            }
            131072 => {
                run_config::<$t, $simd, MultiSimdQuickHeap<$t, $simd, $b, 131072>, $w>($e, $writer)
            }
            524288 => {
                run_config::<$t, $simd, MultiSimdQuickHeap<$t, $simd, $b, 524288>, $w>($e, $writer)
            }
            x => panic!("unsupported multi thresh: {}", x),
        }
    };
}

macro_rules! dispatch_multi {
    ($e:expr, $t:ty, $w:ty, $simd:ty, $b:expr, $ll:expr, $writer: expr) => {
        match $b {
            4 => dispatch_multi_ll!($e, $t, $w, $simd, 4, $ll, $writer),
            5 => dispatch_multi_ll!($e, $t, $w, $simd, 5, $ll, $writer),
            x => panic!("unsupported #partitions b: {}", x),
        }
    };
}

macro_rules! dispatch_radix_ll {
    ($e:expr, $t:ty, $w:ty, $simd:ty, $b:literal, $ll:expr, $writer: expr) => {
        match $ll {
            0 => run_config::<$t, $simd, RadixSimdQuickHeap<$t, $simd, $b, 0>, $w>($e, $writer),
            1024 => {
                run_config::<$t, $simd, RadixSimdQuickHeap<$t, $simd, $b, 1024>, $w>($e, $writer)
            }
            2048 => {
                run_config::<$t, $simd, RadixSimdQuickHeap<$t, $simd, $b, 2048>, $w>($e, $writer)
            }
            524288 => {
                run_config::<$t, $simd, RadixSimdQuickHeap<$t, $simd, $b, 524288>, $w>($e, $writer)
            }
            x => panic!("unsupported radix thresh: {}", x),
        }
    };
}

macro_rules! dispatch_radix {
    ($e:expr, $t:ty, $w:ty, $simd:ty, $b:expr, $ll:expr, $writer: expr) => {
        match $b {
            1 => dispatch_radix_ll!($e, $t, $w, $simd, 1, $ll, $writer),
            2 => dispatch_radix_ll!($e, $t, $w, $simd, 2, $ll, $writer),
            3 => dispatch_radix_ll!($e, $t, $w, $simd, 3, $ll, $writer),
            x => panic!("unsupported radix b: {}", x),
        }
    };
}

macro_rules! dispatch_config_simdqh {
    ($e: expr, $t: ty, $w: ty, $simd: ty, $c: expr, $writer: expr) => {
        match (
            $c.bucket,
            $c.pivot,
            $c.multi_pivot,
            $c.rebal,
            $c.n,
            $c.sort,
            $c.equal,
            $c.p,
            $c.multi_thresh,
        ) {
            /* Default Configs for ConfigurableSimdQH */
            (
                Buckets::Vec,
                Pivots::MedianOf3,
                Pivots::EqualMedianOf2,
                Rebalancing::NoRebal,
                16,
                true,
                false,
                2,
                0,
            ) => {
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        Vec<$t>,
                        FlatPartitioning<$simd>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        NoRebalancing,
                        16,
                        0,
                        0,
                        true,
                        false,
                        2,
                        0,
                    >,
                    $w,
                >($e, $writer);
            }
            (
                Buckets::VecBucket,
                Pivots::MedianOf3,
                Pivots::EqualMedianOf2,
                Rebalancing::NoRebal,
                16,
                true,
                false,
                2,
                0,
            ) => {
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        VecBucket<$t>,
                        FlatPartitioning<$simd>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        NoRebalancing,
                        16,
                        0,
                        0,
                        true,
                        false,
                        2,
                        0,
                    >,
                    $w,
                >($e, $writer);
            }
            (
                Buckets::VecBlock,
                Pivots::MedianOf3,
                Pivots::EqualMedianOf2,
                Rebalancing::NoRebal,
                16,
                true,
                false,
                2,
                0,
            ) => {
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        VecBlockBucket<$t, 240, 256>,
                        BlockedPartitioning<$simd, 240, 256>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        NoRebalancing,
                        16,
                        240,
                        256,
                        true,
                        false,
                        2,
                        0,
                    >,
                    $w,
                >($e, $writer);
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        VecBlockBucket<$t, 131056, 131072>,
                        BlockedPartitioning<$simd, 131056, 131072>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        NoRebalancing,
                        16,
                        131056,
                        131072,
                        true,
                        false,
                        2,
                        0,
                    >,
                    $w,
                >($e, $writer);
            }
            (
                Buckets::ListBlock,
                Pivots::MedianOf3,
                Pivots::EqualMedianOf2,
                Rebalancing::NoRebal,
                16,
                true,
                false,
                2,
                0,
            ) => {
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        ListBlockBucket<$t, 240, 256>,
                        BlockedPartitioning<$simd, 240, 256>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        NoRebalancing,
                        16,
                        240,
                        256,
                        true,
                        false,
                        2,
                        0,
                    >,
                    $w,
                >($e, $writer);
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        ListBlockBucket<$t, 131056, 131072>,
                        BlockedPartitioning<$simd, 131056, 131072>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        NoRebalancing,
                        16,
                        131056,
                        131072,
                        true,
                        false,
                        2,
                        0,
                    >,
                    $w,
                >($e, $writer);
            }
            /* Rebalancing */
            #[cfg(feature = "rebalancing")]
            (
                Buckets::Vec,
                Pivots::MedianOf3,
                Pivots::EqualMedianOf2,
                Rebalancing::PivotForgetting,
                16,
                true,
                false,
                2,
                0,
            ) => {
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        Vec<$t>,
                        FlatPartitioning<$simd>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        PivotForgetting<2, 256>,
                        16,
                        0,
                        0,
                        true,
                        false,
                        2,
                        0,
                    >,
                    $w,
                >($e, $writer);
            },
            #[cfg(feature = "rebalancing")]
            (
                Buckets::ListBlock,
                Pivots::MedianOf3,
                Pivots::EqualMedianOf2,
                Rebalancing::PivotForgetting,
                16,
                true,
                false,
                2,
                0,
            ) => {
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        ListBlockBucket<$t, 224, 256>,
                        BlockedPartitioning<$simd, 224 ,256>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        PivotForgetting<2, 256>,
                        16,
                        224,
                        256,
                        true,
                        false,
                        2,
                        0,
                    >,
                    $w,
                >($e, $writer);
            }
            #[cfg(feature = "rebalancing")]
            (
                Buckets::Vec,
                Pivots::MedianOf3,
                Pivots::EqualMedianOf2,
                Rebalancing::ExponentialUpperBound,
                16,
                true,
                false,
                2,
                0,
            ) => {
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        ListBlockBucket<$t, 240, 256>,
                        BlockedPartitioning<$simd, 240, 256>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        ExponentialUpperBoundRebalancing,
                        16,
                        240,
                        256,
                        true,
                        false,
                        2,
                        0,
                    >,
                    $w,
                >($e, $writer);
            }
            #[cfg(feature = "rebalancing")]
            (
                Buckets::Vec,
                Pivots::MedianOf3,
                Pivots::EqualMedianOf2,
                Rebalancing::RandomizedRebalancing,
                16,
                true,
                false,
                2,
                0,
            ) => {
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        Vec<$t>,
                        FlatPartitioning<$simd>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        RandomizedRebalancing<128>,
                        16,
                        0,
                        0,
                        true,
                        false,
                        2,
                        0,
                    >,
                    $w,
                >($e, $writer);
            },
            #[cfg(feature = "rebalancing")]
            (
                Buckets::ListBlock,
                Pivots::MedianOf3,
                Pivots::EqualMedianOf2,
                Rebalancing::RandomizedRebalancing,
                16,
                true,
                false,
                2,
                0,
            ) => {
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        ListBlockBucket<$t, 224, 256>,
                        BlockedPartitioning<$simd, 224, 256>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        RandomizedRebalancing<128>,
                        16,
                        224,
                        256,
                        true,
                        false,
                        2,
                        0,
                    >,
                    $w,
                >($e, $writer);
            }
            /* Equal Buckets ConfigurableSimdQH */
            #[cfg(feature = "equal_buckets")]
            (
                Buckets::Vec,
                Pivots::MedianOf3,
                Pivots::EqualMedianOf2,
                Rebalancing::NoRebal,
                16,
                true,
                true,
                2,
                0,
            ) => {
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        Vec<$t>,
                        FlatPartitioning<$simd>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        NoRebalancing,
                        16,
                        0,
                        0,
                        true,
                        true,
                        2,
                        0,
                    >,
                    $w,
                >($e, $writer);
            }
            /* Multiway Splits */
            #[cfg(any(feature = "equal_buckets", feature = "multiway"))]
            (
                Buckets::Vec,
                Pivots::MedianOf3,
                Pivots::EqualMedianOf2,
                Rebalancing::NoRebal,
                16,
                true,
                false,
                4,
                1024,
            ) => {
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        Vec<$t>,
                        FlatPartitioning<$simd>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        NoRebalancing,
                        16,
                        0,
                        0,
                        true,
                        false,
                        4,
                        1024,
                    >,
                    $w,
                >($e, $writer);
            }
            #[cfg(any(feature = "equal_buckets", feature = "multiway"))]
            (
                Buckets::Vec,
                Pivots::MedianOf3,
                Pivots::EqualMedianOf2,
                Rebalancing::NoRebal,
                16,
                true,
                false,
                4,
                2048,
            ) => {
                run_config::<
                    $t,
                    $simd,
                    ConfigurableSimdQuickHeap<
                        $t,
                        Vec<$t>,
                        FlatPartitioning<$simd>,
                        $simd,
                        MedianOfM<3>,
                        EqualMultiMedianOfM<2>,
                        NoRebalancing,
                        16,
                        128,
                        128,
                        true,
                        false,
                        4,
                        2048,
                    >,
                    $w,
                >($e, $writer);
            }
            _ => panic!("unsupported simd qh configuration."),
        }
    };
}

macro_rules! dispatch_heap {
    ($e: expr, $t: ty, $w: ty, $simd: ty, $writer: expr) => {
        println!("Run workload: {}", sanitize(std::any::type_name::<$w>().to_string()));
        for h in $e.heaps.clone() {
            match h.family {
                HeapFamily::SimdQH => {
                    run_config::<$t, $simd, SimdQuickHeap<$t, $simd>, $w>($e, $writer);
                    #[cfg(feature = "pivots")]
                    run_config::<$t, $simd, SimdQuickHeap<$t, $simd, BranchlessMedianOf3>, $w>($e, $writer);
                    #[cfg(feature = "pivots")]
                    run_config::<$t, $simd, SimdQuickHeap<$t, $simd, quickheap::pivots::MedianOfM<7>>, $w>($e, $writer);
                    #[cfg(feature = "pivots")]
                    run_config::<$t, $simd, SimdQuickHeap<$t, $simd, quickheap::pivots::BranchlessMedianOf7>, $w>($e, $writer);
                    #[cfg(feature = "pivots")]
                    run_config::<$t, $simd, SimdQuickHeap<$t, $simd, LayerSizeDependentPivot>, $w>($e, $writer);
                }
                HeapFamily::EngineeredSimdQH => {
                    run_config::<$t, $simd, EngineeredSimdQuickHeap<$t, $simd>, $w>($e, $writer);
                }
                HeapFamily::ConfigSimdQH => {
                    dispatch_config_simdqh!($e, $t, $w, $simd, h.config_simd, $writer)
                }
                HeapFamily::RadixSimdQH => {
                    dispatch_radix!($e, $t, $w, $simd, h.config_radix.b, h.config_radix.thresh, $writer);
                }
                HeapFamily::MultiSimdQH => {
                    dispatch_multi!($e, $t, $w, $simd, h.config_multi.b, h.config_multi.thresh, $writer);
                }
                HeapFamily::EqualSimdQH => {
                    run_config::<$t, $simd, EqualSimdQuickHeap<$t, $simd>, $w>($e, $writer);
                }
                HeapFamily::ThreeWayEqualSimdQH => {
                    run_config::<$t, $simd, EqualThreeWaySimdQuickHeap<$t, $simd>, $w>($e, $writer);
                }
                HeapFamily::RebalSimdQHRR => {
                    run_config::<$t, $simd, RebalSimdQuickHeap<$t, $simd, VecRandomizedRebalancing<256>>, $w>($e, $writer);
                }
                HeapFamily::RebalSimdQHPF => {
                    run_config::<$t, $simd, RebalSimdQuickHeap<$t, $simd, VecPivotForgetting<2, 128>>, $w>($e, $writer);
                }
                HeapFamily::LazySimdQH => {
                    run_config::<$t, $simd, LazySimdQuickHeap<$t, $simd>, $w>($e, $writer);
                }
                HeapFamily::SmallSortQH => {
                    run_config::<$t, $simd, SmallSortSimdQuickHeap<$t, $simd>, $w>($e, $writer);
                }

                HeapFamily::ScalarQH => {
                    #[cfg(feature = "ffi")]
                    run_config::<$t, $simd, scalar_quickheap::ScalarQuickHeap<$t, 3, false, { Search::LinearScan }>, $w>($e, $writer);
                    #[cfg(feature = "ffi")]
                    run_config::<$t, $simd, scalar_quickheap::ScalarQuickHeap<$t, 3, false, { Search::Hybrid }, true>, $w>($e, $writer);
                }
                HeapFamily::ScalarQHFast => {
                    run_config::<$t, $simd, scalar_quickheap::ScalarQuickHeap<$t, 3, false, { Search::Hybrid }, true>, $w>($e, $writer);
                }
                HeapFamily::OriginalQH => {
                    if TypeId::of::<$t>() == TypeId::of::<i32>() {
                        #[cfg(feature = "ffi")]
                        run_config::<i32, $simd, original_quickheap::OriginalQuickHeapI32, $w>($e, $writer);
                    }
                    if TypeId::of::<$t>() == TypeId::of::<i64>() {
                        #[cfg(feature = "ffi")]
                        run_config::<i64, $simd, original_quickheap::OriginalQuickHeapI64, $w>($e, $writer);
                    }
                }
                HeapFamily::SequenceHeap => {
                    if TypeId::of::<$t>() == TypeId::of::<i32>() {
                        #[cfg(feature = "ffi")]
                        run_config::<i32, $simd, sequence_heap::SequenceHeapI32, $w>($e, $writer);
                    }
                    if TypeId::of::<$t>() == TypeId::of::<i64>() {
                        #[cfg(feature = "ffi")]
                        run_config::<i64, $simd, sequence_heap::SequenceHeapI64, $w>($e, $writer);
                    }
                }
                HeapFamily::S3qHeap => {
                    if TypeId::of::<$t>() == TypeId::of::<i32>() {
                        #[cfg(feature = "ffi")]
                        run_config::<i32, $simd, s3q::S3qHeapI32, $w>($e, $writer);
                    }
                    if TypeId::of::<$t>() == TypeId::of::<i64>() {
                        #[cfg(feature = "ffi")]
                        run_config::<i64, $simd, s3q::S3qHeapI64, $w>($e, $writer);
                    }
                }
                HeapFamily::RadixHeap => {
                    if TypeId::of::<$t>() == TypeId::of::<i32>() {
                        #[cfg(feature = "ffi")]
                        run_config::<i32, $simd, radix_heap::RadixHeapI32, $w>($e, $writer);
                    }
                    if TypeId::of::<$t>() == TypeId::of::<i64>() {
                        #[cfg(feature = "ffi")]
                        run_config::<i64, $simd, radix_heap::RadixHeapI64, $w>($e, $writer);
                    }
                }
                HeapFamily::BinaryHeap => {
                    run_config::<$t, $simd, impls::BinaryHeap<$t>, $w>($e, $writer);
                }
                HeapFamily::Orx8aryHeap => {
                    run_config::<$t, $simd, impls::OrxDaryHeap<$t, 8>, $w>($e, $writer);
                }
                HeapFamily::WeakHeap => {
                    run_config::<$t, $simd, impls::WeakHeap<$t>, $w>($e, $writer);
                }
            }
        }
    };
}

macro_rules! dispatch_workload {
    ($e: expr, $t: ty, $simd: ty, $writer: expr) => {
        println!("Run for type {}", std::any::type_name::<$t>());
        for w in $e.workloads.clone() {
            match w {
                Work::MonotoneCS => {dispatch_heap!($e, $t, workloads::MonotoneConstantSize, $simd, $writer);},
                #[cfg(feature = "wl_heapsort")]
                Work::HeapSort => {dispatch_heap!($e, $t, workloads::HeapSort, $simd, $writer);},
                #[cfg(feature = "wl_random_cs")]
                Work::RandomCS => {dispatch_heap!($e, $t, workloads::RandomConstantSize, $simd, $writer);},
                #[cfg(feature = "wl_mostly_push_decreasing")]
                Work::MostlyPushDecreasing => {dispatch_heap!($e, $t, workloads::MostlyPushDecreasing, $simd, $writer);},
                #[cfg(feature = "wl_many_equal")]
                Work::RandomManyEqual => {dispatch_heap!($e, $t, workloads::RandomConstantSizeManyEqual, $simd, $writer);},
                #[cfg(feature = "wl_monotone_wig")]
                Work::MonotoneW => {dispatch_heap!($e, $t, workloads::MonotoneWiggle, $simd, $writer);},
                #[cfg(feature = "wl_random_wig")]
                Work::RandomW => {dispatch_heap!($e, $t, workloads::RandomWiggle, $simd, $writer);},
            }
        }
    };
}

macro_rules! dispatch_type {
    ($e: expr, $simd: ty, $writer: expr) => {
        println!("Run backend {}", sanitize(std::any::type_name::<$simd>().to_string()));
        for t in $e.types.clone() {
            match t {
                Type::I32 => {
                    dispatch_workload!($e, i32, $simd, $writer);
                }
                Type::I64 => {
                    dispatch_workload!($e, i64, $simd, $writer);
                }
            }
        }
    };
}

macro_rules! dispatch_backend {
    ($e: expr, $writer: expr) => {
        #[cfg(target_arch = "aarch64")]
        dispatch_type!($e, simd::Neon, $writer);

        #[cfg(all(target_feature = "avx2", not(feature = "stats")))]
        dispatch_type!($e, simd::Avx2, $writer);

        #[cfg(target_feature = "avx512f")]
        dispatch_type!($e, simd::Avx512<true>, $writer);
    };
}

fn main() {
    println!("\x1B[2J\x1B[1;1H");
    println!("| - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - |");
    println!("| - - - - - - ENGINEERING QUICK HEAPS EXPERIMENTS - - - - - - |");
    println!("| - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - |");

    // Benchmarks using different worklaods
    #[cfg(feature = "competitors")]
    competitors();

    #[cfg(feature = "simd_qh")]
    simd_qh();

    #[cfg(feature = "eng_qh")]
    eng_qh();

    #[cfg(feature = "eng_qh_graphs")]
    eng_qh_graphs();

    #[cfg(feature = "scalar_qh")]
    scalar_qh();

    #[cfg(feature = "lazy_qh")]
    lazy_qh();

    #[cfg(feature = "small_sort_qh")]
    small_sort_qh();

    #[cfg(feature = "kv_qh")]
    kv_qh();

    #[cfg(feature = "buckets")]
    buckets();

    #[cfg(feature = "equal_buckets")]
    equal_buckets();

    #[cfg(feature = "multiway")]
    multiway();

    #[cfg(feature = "radix")]
    radix();

    #[cfg(feature = "pivots")]
    pivots();

    #[cfg(feature = "rebalancing")]
    rebalancing();

    // Graph benchmarks
    #[cfg(feature = "graphs")]
    graphs();
    #[cfg(feature = "decrease_key")]
    decrease_key();
}

fn build_writer(name: &str) -> BufWriter<File> {
    let mut machine = "";

    #[cfg(feature = "hellman")]
    {
        machine = "hellman/";
    }

    #[cfg(feature = "floyd")]
    {
        machine = "floyd/";
    }

    #[cfg(feature = "macbook")]
    {
        machine = "macbook/";
    }

    #[cfg(feature = "iverson")]
    {
        machine = "iverson/";
    }

    let path = String::from(env!("CARGO_MANIFEST_DIR"))
        + "/evals/data/experiments/"
        + machine
        + name
        + ".csv";
    let file = File::create(path).unwrap();
    BufWriter::with_capacity(1 << 15, file)
}

#[cfg(not(feature = "graph_features"))]
fn run(e: &mut Experiment) {
    println!("Run experiment: {}", e.name);

    let suff;

    #[cfg(all(target_arch = "aarch64", not(feature = "stats")))]
    {
        suff = "_neon";
    }

    #[cfg(all(target_feature = "avx2", not(feature = "stats")))]
    {
        suff = "_avx";
    }

    #[cfg(feature = "stats")]
    {
        suff = "_stats";
    }

    // Create and open the file for the experiment
    let name = e.output_name.to_owned() + suff;
    let mut writer = build_writer(&name);
    let mut top_line = "elem_type,simd_backend,n,workload,heap".to_string();

    for metric in e.metrics.iter() {
        top_line += ",";
        top_line += &metric.get_name();
    }

    top_line += "\n";

    writer
        .write_all(top_line.as_bytes())
        .expect("Something went wrong writing to the file.");

    writer
        .flush()
        .expect("Something went wrong writing to the file.");

    dispatch_backend!(e, &mut writer);
}
