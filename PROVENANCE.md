# Source provenance

The portfolio excerpt is based on the frozen Stage VI integrated candidate v3 of the SKYNET 7.0.0 audit line. Its source manifest SHA-256 is `16f7a2cfc24bfbd263ddf40c0172eb365f3244c2b2c27a499ec8e813e20df46d`; the manifest records the candidate as audit-only and not deployable.

Source selection compared complete R3, R4 and R5 archives; the separated Stage II/III experiments; the Stage IV integrated candidate; both Stage V candidates; and Stage VI v3. The R5 partial archive had no valid ZIP directory and was excluded. Eight selected source files were matched byte-for-byte to the Stage VI manifest before export.

Seven selected files remain unmodified. The simulator retains the original fill implementation but omits the external paper-fill mirroring method. The execution entry gate is extracted from the original router; the rest of the router is omitted. Configuration, static package version, demo, packaging, documentation and tests are specific to this excerpt. All settings and fixtures are illustrative, synthetic values.

The research extension adds five further Stage VI manifest-pinned modules. Four are exact copies: `risk.py`, `time_series.py`, `data_quality.py`, and `validation.py`. The fifth, `alpha_dsl.py`, retains the original evaluator and removes the convenience genome parser and generated-source helper. The local `RiskLimits` contract contains only fields consumed by the kernel, with no inherited configuration values or defaults. The synthetic rule, risk limits, research demonstration and eleven new tests are newly authored for the export. There are thirteen source-derived modules in total, eleven unmodified and two deliberately reduced.

The original package metadata credits **Skynet Next**. The project and audit were developed with LLM assistance under owner direction. No separate open-source license was found in the inspected release archives or Stage VI candidate. This portfolio edition does not assign a new license or grant additional redistribution rights. No third-party or legacy workspace code is included in this extraction.

Historical full-system tests do not qualify this smaller export or imply profitability, real venue readiness, empirical accuracy, or autonomous performance.
