import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark import inject, inject_overlap, load_clean_datasets


HERE = Path(__file__).resolve().parent


def main():
    clean = load_clean_datasets()["breast_cancer"]
    rng = np.random.default_rng(7)

    dirty, _ = inject(clean, rng)
    dirty.to_csv(HERE / "breast_cancer_dirty.csv", index=False)

    train, test, _ = inject_overlap(clean, rng)
    train.to_csv(HERE / "breast_cancer_train.csv", index=False)
    test.to_csv(HERE / "breast_cancer_test.csv", index=False)

    print("Saved dirty demo files to examples/")


if __name__ == "__main__":
    main()
