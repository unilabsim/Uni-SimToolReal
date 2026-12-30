"""Fixed configuration for the SimToolReal MJWarp task."""

from pathlib import Path

CONF_ROOT = Path(__file__).parent / "conf/rlgames_sapg"

SIM_BACKEND = "mjwarp"
DEFAULT_TASK = f"simtoolreal/{SIM_BACKEND}"
