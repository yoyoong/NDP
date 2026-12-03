# HiCLR source and resources

Author repository: https://github.com/wujialu/HiCLR

Pinned revision: ff6d6e773f280cbb01bc34b886380ff9f0cae8bc

The upstream GitHub snapshot does not contain a standalone LICENSE file.
No additional license is asserted for that source snapshot here.
Original sources and attribution are retained under `upstream_models/` and
`upstream_*.py`. Runtime copies only adapt imports to this repository's namespace
packages and reduce the deterministic decoder mask to the supported 512 positions.
`smiles.py` contains unchanged functions extracted from `utils/smiles_utils.py`.

The author's data/checkpoint archive is published at
https://zenodo.org/records/11169946, whose resource page specifies CC BY 4.0:
https://creativecommons.org/licenses/by/4.0/ . Archive URLs and checksums are in
`../provenance.json`.

Paper: Jialu Wu et al., HiCLR: Knowledge-Induced Hierarchical Contrastive Learning
with Retrosynthesis Prediction Yields a Reaction Foundation Model,
JACS Au 2025, DOI: https://doi.org/10.1021/jacsau.5c00289 .

This benchmark uses the official pretrained backbone with full fine-tuning and
conditions merged into SMILES. The condition-adapter yield model described in
the paper is not implemented by this benchmark.
