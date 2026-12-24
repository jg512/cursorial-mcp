import os

# The matrices are tiny: one thread is faster than four, and parallel runs do not block each other.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
