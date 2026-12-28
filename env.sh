# Source from bash: source env.sh
# RAUM runs on ActiveBench. This file needs the ActiveBench checkout: ACTIVEBENCH_ROOT_OVERRIDE if set, else an
# exported ACTIVEBENCH_ROOT, else ../ActiveBench next to this checkout. It then sets the benchmark's path roots
# (ActiveBench docs/BENCHMARK.md) and puts RAUM, its forks and ActiveBench on PYTHONPATH.
# The data root is a property of the machine: an optional machine file, $ACTIVEBENCH_MACHINE_ENV or else
# ${XDG_CONFIG_HOME:-~/.config}/activebench/env.sh, is sourced first and may set it (docs/INSTALL.md).
if [ -f /opt/ros/jazzy/setup.bash ]; then source /opt/ros/jazzy/setup.bash; fi
export RAUM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_activebench_root="${ACTIVEBENCH_ROOT_OVERRIDE:-${ACTIVEBENCH_ROOT:-$RAUM_ROOT/../ActiveBench}}"
if [ ! -d "$_activebench_root/src/activebench" ]; then
  echo "env.sh: no ActiveBench checkout at $_activebench_root (export ACTIVEBENCH_ROOT=/path/to/ActiveBench)" >&2
  unset _activebench_root
  return 1 2>/dev/null || exit 1
fi
export ACTIVEBENCH_ROOT="$(cd -- "$_activebench_root" && pwd)"
unset _activebench_root
_activebench_machine_env="${ACTIVEBENCH_MACHINE_ENV:-${XDG_CONFIG_HOME:-$HOME/.config}/activebench/env.sh}"
if [ -f "$_activebench_machine_env" ]; then source "$_activebench_machine_env"; fi
unset _activebench_machine_env
export ACTIVEBENCH_DATA="${ACTIVEBENCH_DATA:-$ACTIVEBENCH_ROOT/data/data}"
export HABITAT_SIM_ROOT="${HABITAT_SIM_ROOT:-$ACTIVEBENCH_ROOT/data/habitat-sim}"
export HABITAT_GS_ROOT="${HABITAT_GS_ROOT:-$ACTIVEBENCH_ROOT/data/habitat-gs}"
# Compiled modules are loaded from the checked installation by the worker.
export PYTHONPATH="$RAUM_ROOT/src:$RAUM_ROOT/native/estimator:$RAUM_ROOT/native:$RAUM_ROOT/third_party/r3con:$ACTIVEBENCH_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
