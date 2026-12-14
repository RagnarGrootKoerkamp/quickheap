use std::fs::File;
use std::hint::black_box;
use std::io::BufWriter;
use std::io::Write;
use std::time;

use bench::workloads::Elem;
use quickheap::partitioning::Partition;
use quickheap::partitioning::VecPartitioning;
use quickheap::pivots::{MedianOfM, VecPivotStrategy};
use quickheap::simd::{self, SPLIT_PIVOTS_CUR_AND_NEXT};
use quickheap::{ElemT, SimdElem};
use quickheap_dev::ElemConstraint;
use quickheap_dev::buckets::Bucket;
use quickheap_dev::buckets::block_arena::BlockArena;
use quickheap_dev::buckets::block_partitioning::FlatPartitioning;
use quickheap_dev::buckets::{
    block_partitioning::BlockedPartitioning, list_block_bucket::ListBlockBucket,
    vec_block_bucket::VecBlockBucket, vec_bucket::VecBucket,
};

const REPEATS: usize = 201;

fn generate_layer_input<T: Elem>(n: usize) -> (Vec<T>, T, usize) {
    let mut rng = fastrand::Rng::new();
    let stride = T::stride();

    let values: Vec<T>;

    #[cfg(feature = "only_equals")]
    {
        let val = <T as Elem>::clamp(T::from(rng.u64(..stride)));
        values = vec![val; n];
    }

    #[cfg(not(feature = "only_equals"))]
    {
        values = std::iter::repeat_with(|| <T as Elem>::clamp(T::from(rng.u64(..stride))))
            .take(n)
            .collect::<Vec<_>>();
    }

    let (pivot, pivot_pos) = MedianOfM::<3>::pick(&values);

    (values, pivot, pivot_pos)
}

// All prep functions take `data` by value. That way the returned closure owns
// everything and does not borrow from the caller, so it can be returned from
// `prep` as a single concrete type `R` (no higher-ranked lifetime problems).
//
// The closures return their layers, so that dropping them happens *after*
// the timed region and the results can be passed through `black_box`.

fn prep_vec_partition<T: ElemT + Elem, S: SimdElem<T>>(
    data: Vec<T>,
    pivot: T,
    pivot_pos: usize,
) -> impl FnOnce() {
    let mut cur_layer = data;
    let mut next_layer: Vec<T> = vec![];

    move || {
        VecPartitioning::<T, S>::partition::<SPLIT_PIVOTS_CUR_AND_NEXT>(
            &mut cur_layer,
            &mut next_layer,
            pivot,
            pivot_pos,
        );
        black_box(cur_layer);
        black_box(next_layer);
    }
}

fn prep_radix_partition<T: Clone + ElemT + Elem, S: SimdElem<T>>(
    data: Vec<T>,
    _: T,
    _: usize,
) -> impl FnOnce() {
    let mut layers = [data, vec![]];
    move || {
        VecPartitioning::<T, S>::radix_partition::<1>(&mut layers);
        black_box(layers);
    }
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    if samples.len() % 2 == 0 {
        (samples[mid - 1] + samples[mid]) / 2.0
    } else {
        samples[mid]
    }
}

// Generics: T (element), S (SIMD backend, only used for its name),
// P (prep function), R (closure returned by prep), O (closure output).
// Call as `bench_partition::<i64, simd::Avx2, _, _, _>(...)`.
//
// Runs REPEATS measurements on fresh copies of `data` and writes only the
// median (ns per element) to the file.
fn bench_partition<T: Elem + Copy, S, P, R>(
    n: usize,
    data: &[T],
    pivot: T,
    pivot_pos: usize,
    name: &str,
    writer: &mut BufWriter<File>,
    prep: P,
) where
    P: Fn(Vec<T>, T, usize) -> R,
    R: FnOnce(),
{
    let mut samples: Vec<f64> = Vec::with_capacity(REPEATS);

    println!("Run {} for {}", n, name);

    for _ in 0..REPEATS {
        // Setup (not timed)
        let f = prep(data.to_vec(), pivot, pivot_pos);

        // Timed region
        let now = time::Instant::now();
        f();
        let elapsed = now.elapsed().as_nanos();

        samples.push(black_box(elapsed) as f64 / n as f64);
    }

    let norm = median(&mut samples);

    let line = format!(
        "{},{},{},{},{},{:.2}\n",
        std::any::type_name::<T>(),
        std::any::type_name::<S>(),
        "OnlyPartition",
        n,
        name,
        norm
    )
    .replace("quickheap::simd::", "");

    writer.write_all(line.as_bytes()).unwrap();
}

fn run<T: Default + ElemConstraint + ElemT + Elem, S: SimdElem<T>>(writer: &mut BufWriter<File>) {
    let ns: Vec<usize> = (10..=24).step_by(2).map(|i| (2usize).pow(i)).collect();

    for n in ns {
        let (data, pivot, pivot_pos) = generate_layer_input::<T>(n);

        bench_partition::<T, S, _, _>(
            n,
            &data,
            pivot,
            pivot_pos,
            "vec_partition",
            writer,
            prep_vec_partition::<T, S>,
        );

        bench_partition::<T, S, _, _>(
            n,
            &data,
            pivot,
            pivot_pos,
            "radix_partition",
            writer,
            prep_radix_partition::<T, S>,
        );

        writer.flush().unwrap();
    }
}

fn main() {
    let mut suff: String;

    #[cfg(feature = "only_equals")]
    {
        suff = "_equal".to_string();
    }

    #[cfg(not(feature = "only_equals"))]
    {
        suff = "".to_string();
    }

    #[cfg(target_arch = "aarch64")]
    {
        suff += "_neon";
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        suff += "_avx";
    }

    let mut machine: String = "".to_string();
    #[cfg(feature = "hellman")]
    {
        machine = "hellman/".to_string();
    }

    #[cfg(feature = "macbook")]
    {
        machine = "macbook/".to_string();
    }

    #[cfg(feature = "iverson")]
    {
        machine = "iverson/".to_string();
    }

    #[cfg(feature = "floyd")]
    {
        machine = "floyd/".to_string();
    }

    let path = String::from(env!("CARGO_MANIFEST_DIR"))
        + "/evals/data/experiments/"
        + &machine
        + "partitions"
        + &suff
        + ".csv";
    let file = File::create(path).unwrap();
    let mut writer = BufWriter::with_capacity(1 << 15, file);

    writer
        .write_all("elem_type,simd_backend,workload,n,heap,nano_seconds\n".as_bytes())
        .unwrap();

    #[cfg(target_feature = "avx2")]
    {
        run::<i32, simd::Avx2>(&mut writer);
        run::<i64, simd::Avx2>(&mut writer);
    }

    #[cfg(target_feature = "avx512f")]
    {
        run::<i32, simd::Avx512>(&mut writer);
        run::<i64, simd::Avx512>(&mut writer);
    }

    #[cfg(target_arch = "aarch64")]
    {
        run::<i32, simd::Neon>(&mut writer);
        run::<i64, simd::Neon>(&mut writer);
    }
}
