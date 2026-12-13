# Primary G1 production run: execution note

- Run: 6 shards, `--mode production --design phase3_real_survey/preregistration/g1_factorial_design_primary_frozen.json --shard I/6`, started 2026-12-12 18:35 +04, all exited 0 by 19:39 +04.
- 385,280 branch records (48,160 objects x 8 cells), as designed.
- Every shard manifest's design_file_sha256 and script hashes match `preregistration/g1_freeze_record_primary.json`.
- The frozen script changes directory to the repository root before writing, so the relative `--outdir` resolved to `<repo>/results/...`, and the manifest's relative design path to `<repo>/preregistration/...`. A temporary symlink at `<repo>/preregistration/` pointing to the frozen design (same SHA-256) let the manifests be written. After completion the files were moved here unchanged (the manifests' output hashes still apply) and the symlink was removed. Later runs pass absolute paths.
