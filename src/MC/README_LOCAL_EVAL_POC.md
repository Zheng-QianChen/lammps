# Minimal PoC: Companion `MPI_COMM_SELF` Local Cluster Energy (`lammps/lammps#5016`)

This branch is a minimal, single-rank proof of concept exploring a generic
middle tier between `Pair::single_energy()` and `energy_full()` for `MCEnergy`
(discussion reference for `lammps/lammps#5016`, not a PR).

## Design Summary

- **Zero core edits, zero pair-style edits**: all changes live under `src/MC/`
  (`mc_local_eval.{h,cpp}`, `fix_atom_swap.{h,cpp}`). The companion instance
  loads the exact same pair setup via a shared `pair_file` snippet.
- **Locality (`2*rc`) & telescoping swaps**: for finite-range, stateless
  center-energy many-body potentials where each atom's energy depends on
  neighbors within `rc`, modifying a probe atom changes energies of neighbors
  within `rc`, whose environments extend to `2*rc`. A two-atom swap evaluates
  as `dE(flip i) + dE(flip j | i already flipped)`, remaining exact even when
  the two patches overlap.
- **Scope limits (enforced fail-fast in `init()`)**: 1 MPI rank, fixed 3D
  orthogonal box, periodic box length `L > r_patch`, atomic (non-molecular)
  systems, short-range pair styles only (no `kspace`, `tail yes`, `rmass`,
  `neigh_modify exclude/include`, or energy-adding fixes).

## Minimal Reproducible Example

Create `pair_alcu.inc`:

```lammps
pair_style eam/alloy
pair_coeff * * potentials/AlCu.eam.alloy Al Cu
```

Run `fix atom/swap` with `local_eval no` vs. `local_eval yes pair_file pair_alcu.inc`:

```lammps
units metal
atom_style atomic
lattice fcc 4.05
region box block 0 16 0 16 0 16
create_box 2 box
create_atoms 1 box
set type 1 type/fraction 2 0.5 12345
include pair_alcu.inc
velocity all create 1000.0 54321
neighbor 0.3 bin
neigh_modify delay 0 every 1 check no
timestep 0.001
fix 1 all nve
fix sw all atom/swap 1 150 98765 1000.0 types 1 2 local_eval yes pair_file pair_alcu.inc
run 1
```

## Verification & Benchmarks (1 MPI rank, Release `-O3`, bundled `potentials/`)

Hardware/compiler: Intel Xeon Platinum 8163, GCC 9.3.1, OpenMPI, `OMP_NUM_THREADS=1`.

### 1. Per-Trial Accuracy & Process `VmRSS` Delta (`/proc/self/status`)

Measured directly against host `Pair::compute()` across all trials (including
rejected, close-neighbor, and cross-PBC swaps):

| Potential (bundled) | Trials (`mod + swap2`) | `max |dE_local - dE_full|` | `VmRSS` delta (MB) |
| --- | --- | ---: | ---: |
| `lj/cut` | `40 + 40` (20 near, 11 cross-PBC) | `1.81e-12` | `+0.85` |
| `eam/alloy` (`AlCu.eam.alloy`) | `30 + 30` (15 near, 7 cross-PBC) | `2.94e-12` | `+2.36` |
| `tersoff` (`GaN.tersoff`) | `30 + 30` (15 near, 7 cross-PBC) | `9.31e-13` | `+0.63` |
| `hybrid/overlay zbl + snap` (`WBe_Wood_PRB2019`) | `16 + 16` (8 near, 5 cross-PBC) | `2.44e-12` | `+1.86` |

All 8 multi-step (`run 5`) canonical and semi-grand MD+MC runs across these
four potentials produced identical accepted swap counts and identical final
reported host potential energies (`|dPE_final| = 0.00e+00`).

### 2. Wall-Time Benchmark (`run 1`, canonical `fix atom/swap`)

Timing definition:
- `ms/trial` = LAMMPS `Modify` timer divided by `Trials` (includes swap list
  updates; baseline `full_energy` also includes 1 initial `energy_full()` at the
  start of `pre_exchange()`).
- `LoopSpd` = ratio of LAMMPS total `Loop time` (includes 1 Verlet MD step,
  excludes `init()`).
- Note: `extract_sphere()` currently uses a simple `O(N)` owned-atom scan.

| Potential (bundled) | Atoms | Trials | `full_energy` (ms/tr) | `local_eval` (ms/tr) | `Modify` speedup | `Loop` speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eam/alloy` (`AlCu.eam.alloy`) | 4,000 | 200 | 9.044 | 7.254 | **1.25x** | 1.24x |
| `eam/alloy` (`AlCu.eam.alloy`) | 16,384 | 150 | 38.061 | 7.558 | **5.04x** | 4.82x |
| `eam/alloy` (`AlCu.eam.alloy`) | 62,500 | 60 | 145.058 | 8.809 | **16.47x** | **11.68x** |
| `tersoff` (`GaN.tersoff`) | 4,096 | 200 | 9.316 | 1.113 | **8.37x** | 7.94x |
| `tersoff` (`GaN.tersoff`) | 32,768 | 100 | 74.840 | 2.159 | **34.66x** | **23.61x** |
| `hybrid/overlay zbl + snap` (`WBe_Wood_PRB2019`) | 2,000 | 30 | 958.000 | 439.933 | **2.18x** | 2.10x |
| `hybrid/overlay zbl + snap` (`WBe_Wood_PRB2019`) | 16,000 | 15 | 7810.000 | 440.007 | **17.75x** | **8.88x** |
