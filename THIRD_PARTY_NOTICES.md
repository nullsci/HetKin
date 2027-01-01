# Thermochemical data and dependencies

HetKin 0.1.0 is released under the [Apache License, Version 2.0](LICENSE).
The license covers original HetKin code. External data and dependencies retain
their own terms. Python dependencies are installed separately.

## Optional thermochemical lookups

The solver and numerical tests in this release use explicit model inputs.
The two system-wide tables previously used for optional gas-property lookups
are excluded from this distribution. For those lookups, users need appropriate
records from a source they are authorized to use. The selection list and
historical import reports in [the metadata directory](src/hetkin/thermo/data/nist/)
identify species and prior import outcomes. They contain no property tables.

- M. W. Chase, Jr., *NIST-JANAF Thermochemical Tables*, 4th ed.,
  Journal of Physical and Chemical Reference Data, Monograph 9 (1998).
  [NIST Standard Reference Database 13](https://janaf.nist.gov/).
  The optional SQLite snapshot indexed 736 gas-phase records.
- P. J. Linstrom and W. G. Mallard (eds.), *NIST Chemistry WebBook*,
  [NIST Standard Reference Database 69](https://doi.org/10.18434/T4D303).
  The optional JSON snapshot held 22 gas-species Shomate records from the
  [WebBook](https://webbook.nist.gov/chemistry/).

NIST Standard Reference Data are copyrighted by the U.S. Secretary of Commerce
on behalf of the United States of America. All rights reserved. See the
[NIST copyright statement](https://www.nist.gov/director/copyright-fair-use-and-licensing-statements-srd-data-and-software)
and [SRD terms](https://shop.nist.gov/apex/ccrz__CCPage?pageKey=SRDTC).
NIST does not endorse this software or warrant the data for a particular use.

## Reinstating a licensed local snapshot

A user who already has both authorized files in the historical HetKin formats
can restore them in a private working copy. Their SHA-256 digests are

| File | SHA-256 |
|---|---|
| `janaf_gas_public.sqlite` | `5c0de06e9c53855f63ddd803d29818dd15633c201626f6927ff3c84cc9deb4f4` |
| `shomate_webbook.json` | `2879acdad0ad520d38fc762d238bdd52249b7de8eca78846c99621786e5ecddd` |

From the directory containing this notice, use Python 3.12 and replace
`LOCAL_DIRECTORY` with the folder containing these two files.

```sh
python -B tools/restore_optional_thermo.py LOCAL_DIRECTORY
python -B tools/restore_optional_thermo.py LOCAL_DIRECTORY --install
```

The first command checks the supplied files. The second verifies them before
copying them to `src/hetkin/thermo/data/`. Neither command downloads data or
overwrites a different table. Use a private editable installation or local
source path for these lookups. Do not include restored files in a public
archive or distribution without permission.
