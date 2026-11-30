"""The regression limits were fixed on CPU (float32, the compiled Fortran as reference), so the suite runs on CPU even where a GPU is installed.
On a GPU the same replay gives slightly different float32 rounding: tester M (V100) saw absorbed solar radiation (FSA) p99 errors of 5.6e-4 and
4.8e-3 W/m2 against CPU limits of 2e-4 and 4e-3 in the two snow replays, everything else passed. To run the suite on the GPU anyway, set
LISFJAX_TEST_PLATFORM=gpu (expect those two failures; the limits are not loosened to hide them)."""
import os

if os.environ.get("LISFJAX_TEST_PLATFORM", "cpu") != "gpu":
    os.environ["JAX_PLATFORMS"] = "cpu"
