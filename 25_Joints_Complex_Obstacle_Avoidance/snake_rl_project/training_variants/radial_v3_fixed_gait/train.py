"""Run the teacher trainer with the active Python interpreter."""
import os
from pathlib import Path
import sys


if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parent / "snake_rl_project"))
    from residual_climbing.train_local import main

    main()
