#!/bin/sh
# Rebuild the precompiled Metal library from Kernel.metal.
# The host prefers Kernel.metallib over runtime JIT compilation
# (the large walk kernel intermittently interrupts the compiler
# service when compiled at runtime).
set -e
cd "$(dirname "$0")/Sources/metal-rho"
xcrun metal -mmacos-version-min=13.0 -c Kernel.metal -o Kernel.air
xcrun metallib Kernel.air -o Kernel.metallib
rm -f Kernel.air
xcrun metal -mmacos-version-min=13.0 -c SmallKernel.metal -o SmallKernel.air
xcrun metallib SmallKernel.air -o SmallKernel.metallib
rm -f SmallKernel.air
