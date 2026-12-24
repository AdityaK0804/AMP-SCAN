# Model Weights and Data: Licence Position

The Apache-2.0 licence in [`LICENSE`](LICENSE) covers the source code and documentation. It does not cover the material below. Source-by-source terms and citations are in [`data/LICENSE_NOTES.md`](data/LICENSE_NOTES.md).

## Third-party sequence data

Peptide sequences and assay values belong to their upstream sources and are not relicensed here. This includes the sequences committed to this repository, such as the DBAASP sequences in `data/splits/dbaasp_ood/` and the sequences in `reports/benchmarks/`. If you reuse them, follow the upstream terms and credit the source.

## Curated tables, splits and labels

The AMPscan authors' own contribution (selection, labels, split assignments, audit files) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This grants no rights in the underlying third-party records.

## Trained model weights

No trained AMPscan weights are distributed in this repository, and no licence is granted for them yet. They are trained partly on GRAMPA, CHAMP and amPEPpy data, whose dataset terms have not been confirmed. The intended licence is Apache-2.0 with source attribution once they are.

If you train weights yourself with `ampscan-download`, check the upstream terms for your own use. The ESM-2 backbone is published by Meta under the MIT License.

This file states the project's position and is not legal advice.
