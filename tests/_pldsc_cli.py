import os
import subprocess
import sys


def command(*args):
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, "-m", "pldsc.cli", *map(str, args)],
                          text=True, capture_output=True, env=env, check=False)
