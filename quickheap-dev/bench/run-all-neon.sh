#!/bin/sh

# Setup for the specific architectures
# arch=$(uname -m)
# export RUSTUP_HOME=$HOME/.rustup-$arch
# export CARGO_HOME=$HOME/.cargo-$arch
# export PATH=$CARGO_HOME/bin:$PATH
# export CARGO_TARGET_DIR=$HOME/target-$(uname -m)

# Run all experiments
# cargo run -r --package bench --example experiments -F simd_qh -F macbook
# cargo run -r --package bench --example experiments -F competitors -F macbook
# cargo run -r --package bench --example experiments -F scalar_qh -F macbook

# cargo run -r -q --package bench --example experiments -F multiway -F macbook
# cargo run -r -q --package bench --example experiments -F radix -F macbook
# cargo run -r --package bench --example experiments -F pivots -F macbook
# cargo run -r --package bench --example experiments -F lazy_qh -F macbook
cargo run -r -q  --package bench --example experiments -F rebalancing -F macbook


# cargo run -r -q --package bench --example experiments -F small_sort_qh -F macbook
# cargo run -r -q --package bench --example experiments -F equal_buckets -F macbook

# TODO COPY GRAPHS ON MAC
# cargo run -r -q --package bench --example experiments -F equal_buckets -F macbook -F graph_features
# cargo run -r --package bench --example experiments -F decrease_key -F macbook
# cargo run -r --package bench --example experiments -F graphs -F macbook

# cargo run -r -q --package bench --example partitions -F only_equals
# cargo run -r -q --package bench --example partitions
