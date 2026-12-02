"""Compare prefix replay and cached attention in one layer with one head."""

from dataclasses import dataclass
from math import exp, fsum, isclose, log

HiddenState = tuple[float, float, float]
KeyValue = tuple[float, float]

STATES: tuple[HiddenState, ...] = (
    (1, 0, 2),
    (1, log(2), 8),
    (-1, log(2), 4),
    (1, 0, 10),
)


@dataclass
class Trace:
    outputs: list[float]
    projected_pairs: int
    scored_positions: int


def project_kv(state: HiddenState) -> KeyValue:
    _, key, value = state
    return key, value


def attend(query: float, pairs: list[KeyValue]) -> float:
    scores = [query * key for key, _ in pairs]
    peak = max(scores)
    weights = [exp(score - peak) for score in scores]
    return fsum(weight * value for weight, (_, value) in zip(weights, pairs)) / fsum(weights)


def replay_attention(states: tuple[HiddenState, ...]) -> Trace:
    trace = Trace([], 0, 0)
    for pos, state in enumerate(states):
        pairs = [project_kv(earlier) for earlier in states[:pos + 1]]
        trace.projected_pairs += len(pairs)
        trace.scored_positions += len(pairs)
        trace.outputs.append(attend(state[0], pairs))
    return trace


def cached_attention(states: tuple[HiddenState, ...]) -> Trace:
    trace = Trace([], 0, 0)
    cache: list[KeyValue] = []
    for state in states:
        cache.append(project_kv(state))
        trace.projected_pairs += 1
        trace.scored_positions += len(cache)
        trace.outputs.append(attend(state[0], cache))
    return trace


def cache_bytes(layers: int, kv_heads: int, head_size: int, positions: int, element_bytes: int) -> int:
    return 2 * layers * kv_heads * head_size * positions * element_bytes


def main() -> None:
    replay = replay_attention(STATES)
    cached = cached_attention(STATES)
    print(f"{'Position':>8} {'Replay':>9} {'Cached':>9}")
    for pos, (left, right) in enumerate(zip(replay.outputs, cached.outputs), start=1):
        print(f"{pos:>8} {left:>9.3f} {right:>9.3f}")

    print(f"Projected K/V pairs: {replay.projected_pairs} replay, {cached.projected_pairs} cached")
    print(f"Positions scored: {replay.scored_positions} replay, {cached.scored_positions} cached")
    if len(replay.outputs) != len(cached.outputs) or not all(
        isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)
        for left, right in zip(replay.outputs, cached.outputs)
    ):
        raise SystemExit("Attention outputs differ")
    print("Attention outputs match.")

    size = cache_bytes(6, 6, 48, 256, 4)
    print(f"Stories15M FP32 cache at 256 positions: {size:,} bytes ({size / 2**20:.3f} MiB)")


if __name__ == "__main__":
    main()
