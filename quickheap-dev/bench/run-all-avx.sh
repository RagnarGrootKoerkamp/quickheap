#!/bin/sh

# Setup for the specific architectures
arch=$(uname -m)
export RUSTUP_HOME=$HOME/.rustup-$arch
export CARGO_HOME=$HOME/.cargo-$arch
export PATH=$CARGO_HOME/bin:$PATH
export CARGO_TARGET_DIR=$HOME/target-$(uname -m)

# Run all experiments

# cargo run -r --package bench --example experiments -F rebalancing -F stats
# cargo run -r --package bench --example experiments -F rebalancing -F perf -F hellman

# cargo run -r  --package bench --example experiments -F lazy_qh -F hellman
# cargo run -r  --package bench --example experiments -F lazy_qh -F hellman -F stats


# cargo run -r --package bench --example experiments -F equal_buckets -F perf -F hellman
# cargo run -r --package bench --example experiments -F equal_buckets -F graph_features -F hellman
# cargo run -r --package bench --example experiments -F graphs -F perf -F hellman


# - - - -
# cargo run -r --package bench --example experiments -F kv_qh -F perf -F hellman
cargo run -r --package bench --example experiments -F decrease_key -F perf -F hellman
# - - - -

#
# DONE

# cargo run -r --package bench --example experiments -F multiway -F stats
# cargo run -r --package bench --example experiments -F radix -F stats

# cargo run -r --package bench --example experiments -F buckets -F perf -F hellman

# TODO
# cargo run -r --package bench --example experiments -F decrease_key -F hellman
# cargo run -r --package bench --example experiments -F competitors -F hellman -F perf
# cargo run -r --package bench --example experiments -F graphs -F hellman -F perf

# CATGORIZE
# cargo run -r --package bench --example experiments -F small_sort_qh -F perf -F hellman
# cargo run -r --package bench --example experiments -F simd_qh -F hellman

# cargo run -r  --package bench --example experiments -F scalar_qh -F ffi -F hellman
# cargo run -r --package bench --example experiments -F multiway -F perf -F hellman

# cargo run -r  --package bench --example experiments -F simd_qh -F floyd

# cargo run -r --package bench --example experiments -F equal_buckets -F graph_features -F perf -F hellman


# cargo run -r  --package bench --example experiments -F pivots -F perf -F hellman

# cargo run -r  --package bench --example experiments -F simd_qh -F hellman



# cargo run -r -q --package bench --example partitions -F hellman
# cargo run -r --package bench --example experiments -F buckets -F perf -F hellman


# cargo run -r --package bench --example experiments -F equal_buckets -F perf -F floyd

# cargo run -r --package bench --example experiments -F buckets -F perf -F floyd
# cargo run -r --package bench --example experiments -F simd_qh -F floyd
# cargo run -r --package bench --example experiments -F multiway -F perf -F floyd
# DONE cargo run -r --package bench --example experiments -F multiway -F stats
# DONE cargo run -r --package bench --example experiments -F radix -F stats

# cargo run -r --package bench --example experiments -F radix -F perf -F floyd




# cargo run -r --package bench --example partitions -F only_equals
# cargo run -r --package bench --example partitions

# TODO





# DONE STATS
# cargo run -r --package bench --example experiments -F implicit_equal_buckets -F stats
# cargo run -r  --package bench --example experiments -F equal_buckets -F stats


# DONE ON HELLMAN
# cargo run -r  --package bench --example experiments -F pivots -F perf -F hellman
# cargo run -r  --package bench --example experiments -F lazy_qh -F hellman
# cargo run -r --package bench --example experiments -F implicit_equal_buckets  -F perf -F hellman
# cargo run -r --package bench --example experiments -F equal_buckets -F perf -F hellman

# DONE ON FLOYD


# DONE ON IVERSON
