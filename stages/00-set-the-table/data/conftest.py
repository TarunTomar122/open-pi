"""The tests are of the defaults: a switch that is set in the shell (reason_ends.SWITCHES) is read when the modules are imported, so it goes before that."""
import os

for _k in [k for k in os.environ if k.startswith("OPI_V2_") and k.endswith("_REASONING")]:
    del os.environ[_k]
