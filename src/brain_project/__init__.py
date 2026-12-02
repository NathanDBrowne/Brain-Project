"""A mind built from microservices around a global workspace bus."""

from .brain import Brain
from .core.events import Event

__all__ = ["Brain", "Event", "main"]

# tick -> list of (what the body senses, intensity, reward)
DAY_ONE = {
    0: [("a laptop is open on the desk", 0.5, 0.0)],
    2: [("a bird lands outside the window", 0.4, 0.0)],
    4: [("Sam walks in annoyed about the report deadline", 0.6, 0.0)],
    8: [("Sam brings coffee and says thanks for the report", 0.5, 0.8)],
    11: [("a bird lands outside the window", 0.4, 0.0)],
}
DAY_TWO = {
    0: [("Sam walks in", 0.5, 0.0)],
    3: [("Sam brings coffee and says thanks for the report", 0.5, 0.8)],
}


def run_day(brain: Brain, script: dict, ticks: int) -> None:
    for t in range(ticks):
        for text, intensity, reward in script.get(t, []):
            brain.sense(text, intensity, reward)
        show(brain, brain.tick, brain.step())


def show(brain: Brain, tick: int, events: list[Event]) -> None:
    print(f"t{tick:02}  [{brain.mods}]" + ("" if events else "  (quiet)"))
    for e in events:
        print(f"      {e.source:>10} > {e.topic:<12} {e.content}  ({e.salience:.2f})")


def main() -> None:
    brain = Brain(name="demo")
    brain.stores.clear()  # start the demo from a blank memory each run
    print(brain.describe() + "\n")
    print("=== Day 1 ===")
    run_day(brain, DAY_ONE, 14)
    print("\n=== Sleep ===")
    print(brain.sleep())
    print("\n=== Day 2: waking up ===")
    for tick, events in brain.wake_up():
        show(brain, tick, events)
    print(
        f"On its mind: {brain.executive.goal.describe() if brain.executive.goal else 'nothing'}"
    )
    print("\n=== Day 2 ===")
    run_day(brain, DAY_TWO, 7)
