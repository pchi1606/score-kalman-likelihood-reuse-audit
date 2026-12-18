# Moment calibration under likelihood reuse

Audit code and stored results for the manuscript "Moment calibration under likelihood reuse: a matched protocol audit of a Score Kalman Filter implementation".

The manuscript is prepared for Communications in Statistics, Simulation and Computation. It is not yet submitted.

## Contents

The exec folder holds the primary audit drivers and stored results. The broaden folder holds the Tier 1, Tier 2 and Tier 3 drivers and stored results. The fix2 folder holds the stored exact moment results.

The Score Kalman Filter companion code is by Iwasaki et al. (2026) under the MIT licence. Its sha256 is a5e3d8a90b565042a140e500786474d9e8d9abd66696bf024003d97f5fe9c657. It is not redistributed here. The audit drivers import it as the packages skf and experiments. A full rerun needs that companion code placed where each driver expects it. See the driver headers.

## Stored results check

One command checks the stored headline results without the companion code.

    python3 reproduce_stored.py

It verifies the manifest hashes for the files present. It aggregates the primary stored run. It aggregates the deterministic exact moment run with 10 seeds at each of two refinement levels.

Honest limit. The exact moment driver command was not recorded when that run was made. That provenance gap is stated in the manuscript. It is not reconstructed here. Only the stored exact moment results are checked. A full rerun from this repository alone is not possible without the companion code.

## Requirements

Python 3 with numpy and scipy. See requirements.txt. The companion code has its own requirements.

## Licence

See LICENSE. The licence covers the audit code and records in this repository only. It does not cover the Score Kalman Filter companion code. That code stays under its own MIT licence.
