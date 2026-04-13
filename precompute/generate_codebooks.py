import os

import numpy as np

from kv_cache_rag_lab.codebooks import _ensure_codebooks


if __name__ == "__main__":
    _ensure_codebooks()
    data_dir = os.path.join(os.path.dirname(__file__), "..", "kv_cache_rag_lab", "data")
    print(f"Codebooks ready at: {os.path.abspath(os.path.join(data_dir, 'codebooks.npz'))}")
