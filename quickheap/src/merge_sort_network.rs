#[inline(always)]
fn cswap<T: crate::ElemT>(a: &mut [T], i: usize, j: usize) {
    let (x, y) = (a[i], a[j]);
    a[i] = x.max(y);
    a[j] = x.min(y);
}

#[inline(always)]
fn sort_network<T: crate::ElemT, const N: usize>(a: &mut [T; N]) {
    let mut p = 1;
    while p < N {
        let mut k = p;
        while k >= 1 {
            let mut j = k % p;
            while j + k < N {
                for i in 0..k.min(N - j - k) {
                    if (i + j) / (2 * p) == (i + j + k) / (2 * p) {
                        cswap(a, i + j, i + j + k);
                    }
                }
                j += 2 * k;
            }
            k /= 2;
        }
        p *= 2;
    }
}

pub fn sort_small<T: crate::ElemT>(buf: &mut [T]) {
    let n = buf.len();
    debug_assert!(n <= 16);
    if n <= 1 {
        return;
    }
    let mut tmp = [T::minimum(); 16];
    tmp[..n].copy_from_slice(buf);
    match n {
        2..=4 => sort_network::<T, 4>((&mut tmp[..4]).try_into().unwrap()),
        5..=8 => sort_network::<T, 8>((&mut tmp[..8]).try_into().unwrap()),
        _ => sort_network::<T, 16>(&mut tmp),
    }
    buf.copy_from_slice(&tmp[..n]);
}
