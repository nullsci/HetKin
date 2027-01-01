# HetKin 0.1.0

HetKin is a JAX-based Python package for heterogeneous microkinetic modeling.
It computes transient and steady-state solutions, follows steady branches,
and evaluates rate sensitivities by implicit differentiation.

This repository contains the solver and unit tests used in *When Identical
Catalytic Rates Conceal Opposite Rate Control* by Yu Zhang, Guobing Zhou,
and Zhen Yang. The full calculation records and the Pt restart trajectories
are separate from this source distribution.

## Install

Use Python 3.12 in a clean virtual environment. From the repository root, run

```sh
python -m pip install -r requirements-hetkin.txt
python -m pip install --no-deps -e .
```

## Run the numerical tests

```sh
python -B -m pytest -q -p no:cacheprovider tests/unit
```

The tests use local sources from `src/` and default to CPU execution with
double precision. They cover transient solutions, surface balances, steady
states, derivatives, continuation, and stability.

## Using the paper's calculations

The source under `src/hetkin/` and tests under `tests/` match the
`Software/HetKin/` directory in the paper's code archive. For the separate
Fe, Ni, Cu and Rh calculations, follow `REPRODUCE.md` at the root of that
archive. The Rh flux reformulation and iterative refinement belong to the
case-specific verification scripts and are not enabled by the general solver.

## License

The source code is distributed under the [Apache License, Version 2.0](LICENSE).
The examples and tests use explicit inputs. Optional NIST thermochemical tables
are excluded. For attribution and instructions on restoring a licensed local
copy, see [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md).
