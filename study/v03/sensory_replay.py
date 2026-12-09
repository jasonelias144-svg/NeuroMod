"""Train on labeled reference telemetry, then score new, shuffled, label-blind readings."""
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference/python/v3.0.0"))
from sensory_cortices import MultimodalStimulusGenerator

EVENTS = ["ALARM_HAZARD", "HARMONIC_SAFE", "RESOURCE_SIGNAL", "UNKNOWN_ANOMALY"]
def replay(binary, seed):
    source = MultimodalStimulusGenerator(seed)
    shuffle = random.Random(seed + 1)
    rows = []
    def reading(index):
        vector = source.sample_numerical(EVENTS[index])
        return " ".join(str(vector[k]) for k in ["temp","pressure","flux"])
    for index in range(len(EVENTS)):
        for _ in range(8):
            rows.append(f"{index} {reading(index)}")
    labels = list(range(len(EVENTS))) * 20
    shuffle.shuffle(labels)
    rows.extend(f"? {reading(index)}" for index in labels)
    answers = subprocess.run([binary], input="\n".join(rows), text=True,
                             capture_output=True, check=True).stdout.splitlines()
    if len(answers) != len(labels):
        raise ValueError("missing sensory replies")
    return len(labels), sum(a == str(y) for a, y in zip(answers, labels))

if __name__ == "__main__":
    print("seed\tlabeled_training\theld_out\tcorrect")
    for seed in [7,19,36,42,99]:
        count, correct = replay(sys.argv[1], seed)
        print(seed, 32, count, correct, sep="\t")
