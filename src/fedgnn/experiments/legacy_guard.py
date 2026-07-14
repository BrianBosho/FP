import os
import sys

def check_legacy_run_allowed():
    """Enforces that legacy runners are read-only to prevent further results divergence.
    Can be bypassed by setting FEDPROP_ALLOW_LEGACY_RUN=1 in the environment.
    Allows --help or generate_example commands.
    """
    if os.environ.get("FEDPROP_ALLOW_LEGACY_RUN") == "1":
        return
    if any(arg in sys.argv for arg in ("--help", "-h", "generate_example")):
        return
    print("ERROR: Legacy runners are read-only/locked to prevent further results divergence.")
    print("Please use the new CLI or set FEDPROP_ALLOW_LEGACY_RUN=1 to bypass.")
    sys.exit(1)
