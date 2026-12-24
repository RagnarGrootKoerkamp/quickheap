#!/usr/bin/env python3

import numpy as np
from math import comb

def p(N, k, t):
    M = int(2 * t + 1)
    left = comb(k - 1, t)
    right = comb(N - k, t)
    bottom = comb(N, M)

    return (left * right) / bottom

def entropy(p):
    if p == 0 or p == 1:
        return 0

    not_p = 1 - p
    array = np.array([p, not_p])
    logs = np.log2(array)
    return -1 * p * logs[0] - not_p * logs[1]


def expected_entropy(N, M):
    t = int((M - 1) / 2)
    result = 0

    start = int(t + 1)
    end = int(N - t)

    for i in range(start, end + 1):
        result += p(N, i, t) * entropy((i - 1) / (N - 1))

    return result


print("median_of,n,expected_entropy")
print(f"{2 ** 4},1,{expected_entropy(2 ** 4, 1)}")
print(f"{2 ** 10},1,{expected_entropy(2 ** 10, 1)}")
print(f"{2 ** 15},1,{expected_entropy(2 ** 15, 1)}")
print(f"{2 ** 20},1,{expected_entropy(2 ** 20, 1)}")

print(f"{2 ** 4},3,{expected_entropy(2 ** 4, 3)}")
print(f"{2 ** 10},3,{expected_entropy(2 ** 10, 3)}")
print(f"{2 ** 15},3,{expected_entropy(2 ** 15, 3)}")
print(f"{2 ** 20},3,{expected_entropy(2 ** 20, 3)}")

print(f"{2 ** 4},5,{expected_entropy(2 ** 4, 5)}")
print(f"{2 ** 10},5,{expected_entropy(2 ** 10, 5)}")
print(f"{2 ** 15},5,{expected_entropy(2 ** 15, 5)}")
print(f"{2 ** 20},5,{expected_entropy(2 ** 20, 5)}")

print(f"{2 ** 4},7,{expected_entropy(2 ** 4, 7)}")
print(f"{2 ** 10},7,{expected_entropy(2 ** 10, 7)}")
print(f"{2 ** 15},7,{expected_entropy(2 ** 15, 7)}")
print(f"{2 ** 20},7,{expected_entropy(2 ** 20, 7)}")

print(f"{2 ** 4},9,{expected_entropy(2 ** 4, 9)}")
print(f"{2 ** 10},9,{expected_entropy(2 ** 10, 9)}")
print(f"{2 ** 15},9,{expected_entropy(2 ** 15, 9)}")
print(f"{2 ** 20},9,{expected_entropy(2 ** 20, 9)}")

print(f"{2 ** 4},15,{expected_entropy(2 ** 4, 15)}")
print(f"{2 ** 10},15,{expected_entropy(2 ** 10, 15)}")
print(f"{2 ** 15},15,{expected_entropy(2 ** 15, 15)}")
print(f"{2 ** 20},15,{expected_entropy(2 ** 20, 15)}")
