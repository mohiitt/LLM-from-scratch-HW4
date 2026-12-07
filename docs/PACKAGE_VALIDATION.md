# Build-time validation — 2026-12-05

- Offline Python syntax compile checked for all scripts.
- The kit's **four unit tests** passed in a local isolated fixture: fail-closed source-patch idempotency, exact ablation configuration/budget checks, 2-feature leave-one-out evidence reuse, and the requirement that compressed bytes **plus code bytes** fit within decimal 6.5 MB.
- The package has **not** been live-trained on the user's M4 Air, and no real downstream NanoLM causality test has yet run in that checkout. The first execution agent must run `feature-install`, see its actual pytest result, and benchmark actual MPS RAM before launching training. If that environment's upstream code has drifted, do not force the patch; request an updated patch.
- Every experiment starts only after the agent explicitly calls its stage script. Validation checks do not prove performance improvements or that a chosen stack will meet the artifact budget; these are empirical outputs from future runs.
