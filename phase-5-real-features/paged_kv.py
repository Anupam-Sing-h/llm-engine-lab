"""Two requests share a completed two-token prefix in a five-page KV pool."""
from dataclasses import dataclass, field


@dataclass
class Request:
    name: str
    arrival: int
    prompt: tuple
    goal: int
    table: list = field(default_factory=list)
    seen: int = 0
    emitted: list = field(default_factory=list)
    ttft: int = 0


def simulate():
    requests = [Request("S", 1, ("A", "B", "C"), 2),
                Request("L", 2, ("A", "B", "D", "E", "F", "G", "H"), 3)]
    pages = [None] * 5
    # Each slot holds the complete token history ending at that page. The
    # history is a cache key; the simulated physical KV capacity is two tokens.
    def owners(i):
        return "".join(r.name for r in requests if i in r.table)

    for tick in range(1, 20):
        events = []
        for r in requests:
            if tick < r.arrival or len(r.emitted) == r.goal:
                continue
            if tick == r.arrival and r.prompt[:2] in pages:
                i = pages.index(r.prompt[:2])
                r.table.append(i)
                r.seen = 2
                events.append(f"{r.name} reuses p{i}")
            history = r.prompt + tuple(r.emitted)
            # Each prefill chunk covers up to two positions. Decode consumes
            # the previous output once and appends one new KV position.
            for pos in range(r.seen, min(r.seen + 2, len(history))):
                if pos % 2 == 0:
                    if None in pages:
                        i = pages.index(None)
                    else:
                        i = next(i for i in range(len(pages)) if not owners(i))
                        events.append(f"evict idle p{i} {pages[i]}")
                    r.table.append(i)
                i = r.table[-1]
                assert owners(i) == r.name
                pages[i] = history[:pos + 1]
                r.seen += 1
            if r.seen == len(history):
                token = r.name + str(len(r.emitted) + 1)
                r.emitted.append(token)
                if len(r.emitted) == 1:
                    r.ttft = tick - r.arrival + 1
                events.append(f"emit {token}")
            if len(r.emitted) == r.goal:
                r.table.clear()
        state = [owners(i) or ("idle" if page else "-") for i, page in enumerate(pages)]
        print(tick, *state, "|", ", ".join(events))
        if all(len(r.emitted) == r.goal for r in requests):
            break
    assert [(r.ttft, len(r.emitted)) for r in requests] == [(2, 2), (3, 3)]
    for r in requests:
        print(r.name, "TTFT", r.ttft, "ticks; outputs", r.emitted)


if __name__ == "__main__":
    simulate()
