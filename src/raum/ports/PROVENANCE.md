# Neutral port source provenance

The adjacent `provenance.json` records exact source SHA256, selected top-level nodes and explicit textual relocations for each module. Source revision is the committed pre-migration checkpoint. These are RAUM-owned equivalents, not aliases to platform classes. Existing ActiveBench types remain untouched.

Only method-facing observation/action metadata, immutable publications, control replies/profiles, camera/math and declared constant-rate motion are extracted. No runner, simulator, estimator, queue, controller authority or GPU implementation is copied. Historical schemas and errors stay byte-for-byte compatible. Runtime repository resolution uses parents[3] rather than parents[2] solely because this file is one directory deeper; defaults and environment overrides are otherwise unchanged.

`test_port_parity.py` compares normalized AST nodes against the manifest source and exercises successful and invalid contract/math paths. Import relocations, the feedback function public name and repository parent depth are the only normalized changes. This is CPU semantic evidence, not measured online performance or native qualification. Platform integrations must adapt genuine platform class boundaries; importing the neutral core never imports ActiveBench.

2026-11-09 Q1 amendment: both protocol definitions accept explicit `jerk_limited_bspline_v3` alongside v2. The platform and editor retain v2 defaults; accepting the metadata does not configure a method-side dynamics controller. The amendment records the exact modified source and target hashes in `provenance.json`; native estimator sources and binaries are unchanged.

2026-11-09 v4 amendment: both protocol definitions accept explicit `jerk_limited_bspline_v4`, preserving v2/v3 and the v2 default. Target pitch saturation and continuous hard bounds are platform execution, not a method-side controller or private-state modification. Current source/target hashes and the amendment are recorded in `provenance.json`; estimator sources/binaries are unchanged.

2026-11-10 pitch enforcement amendment: `motion.py` follows the platform's `AgentMotionModel` (new field `pitch_enforcement`, `warn_only` or `saturate_v1`, with its validation). The method reads no new field; clipping commanded pitch targets to the declared range is platform execution.
