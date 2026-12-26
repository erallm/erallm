---
bump: minor
category: added
scopes: [quant]
---

Add streaming 2-point expert quantization (`probe_mode="two_point"`) to `driver.run_experts` with 2% tail measurement, slope-guard full-grid fallback, `cold_min_bits=0` default, and zero-cliff/downward-cap bounds in `auto_homologous_u_bounds`.
