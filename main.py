"""Exact batch solver for 0/1 knapsack."""

from collections import Counter
from math import gcd
from os import environ
from pathlib import Path


def frontier(items, capacity):
    # Keep only states that improve on every lighter state.
    states = {0: 0}
    for weight, value in items:
        updated = states.copy()
        for used, score in states.items():
            if used + weight <= capacity and score + value > updated.get(used + weight, -1):
                updated[used + weight] = score + value
        states = {}
        best = -1
        for used, score in sorted(updated.items()):
            if score > best:
                states[used] = best = score
    return states


def split_frontiers(items, capacity):
    middle = len(items) // 2
    left = frontier(items[:middle], capacity)
    right = iter(reversed(frontier(items[middle:], capacity).items()))
    right_weight, right_score = next(right)
    best = 0
    for left_weight, left_score in left.items():
        while left_weight + right_weight > capacity:
            right_weight, right_score = next(right)
        best = max(best, left_score + right_score)
    return best


def packed(items, capacity, width):
    # Lane c stores the best value for capacity c. Each high bit is a guard
    # so the parallel subtraction can compare lanes without borrowing.
    limit = (1 << (width * (capacity + 1))) - 1
    ones = limit // ((1 << width) - 1)
    guards = ones << (width - 1)
    scores = 0
    for weight, value in items:
        candidate = ((scores + ones * value) << (weight * width)) & limit
        wins = ((candidate | guards) - scores) & guards
        mask = wins - (wins >> (width - 1))
        scores ^= (scores ^ candidate) & mask
    return scores >> (capacity * width)


def packed_by_value(items, capacity, total_value, width):
    # Encode remaining capacity plus one at each exact value. A zero lane
    # is unreachable. Subtracting the weight saturates at zero.
    limit = (1 << (width * (total_value + 1))) - 1
    ones = limit // ((1 << width) - 1)
    guards = ones << (width - 1)
    payload = limit ^ guards
    remaining = capacity + 1
    for weight, value in items:
        reduced = (remaining | guards) - ones * weight
        feasible = reduced & guards
        mask = feasible - (feasible >> (width - 1))
        candidate = (reduced & mask) << (value * width)
        wins = ((candidate | guards) - remaining) & guards
        mask = wins - (wins >> (width - 1))
        remaining ^= (remaining ^ candidate) & mask & payload
    return (remaining.bit_length() - 1) // width


def solve(items, capacity):
    bonus = 0
    eligible = []
    for weight, value in items:
        if value > 0 and weight <= capacity:
            if weight == 0:
                bonus += value
            else:
                eligible.append((weight, value))
    if sum(weight for weight, _ in eligible) <= capacity:
        return bonus + sum(value for _, value in eligible)
    unit = gcd(*(weight for weight, _ in eligible))
    if unit > 1:
        capacity //= unit
        eligible = [(weight // unit, value) for weight, value in eligible]
    # Binary groups represent any usable count of identical copies.
    counts = Counter(eligible)
    if len(counts) < len(eligible):
        eligible = []
        for (weight, value), count in counts.items():
            count = min(count, capacity // weight)
            group = 1
            while count:
                take = min(group, count)
                eligible.append((weight * take, value * take))
                count -= take
                group <<= 1
    total_value = sum(value for _, value in eligible)
    width = total_value.bit_length() + 1
    value_width = (capacity + 1).bit_length() + 1
    weight_bits = width * (capacity + 1)
    value_bits = value_width * (total_value + 1)
    if weight_bits > 8_000_000 and len(eligible) <= 24:
        return bonus + split_frontiers(eligible, capacity)
    if value_bits < weight_bits and value_bits <= 8_000_000:
        return bonus + packed_by_value(eligible, capacity, total_value, value_width)
    if weight_bits <= 8_000_000:
        return bonus + packed(eligible, capacity, width)
    if len(eligible) <= 36:
        return bonus + split_frontiers(eligible, capacity)
    return bonus + next(reversed(frontier(eligible, capacity).values()))


def main():
    input_dir = Path(environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    input_path, = input_dir.glob("*.in")
    tokens = iter(map(int, input_path.read_bytes().split()))
    answers = []
    for _ in range(next(tokens, 0)):
        count, capacity = next(tokens), next(tokens)
        items = ((next(tokens), next(tokens)) for _ in range(count))
        answers.append(str(solve(items, capacity)) + "\n")
    output_path = output_dir / input_path.with_suffix(".out").name
    output_path.write_bytes("".join(answers).encode("ascii"))


if __name__ == "__main__":
    main()
