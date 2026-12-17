---
bump: patch
category: added
scopes: [quant]
breaking: false
---

Wire unified `DenseExportPolicy` into the in-process quantizer and checkpoint exporter (`erallm_quant.dense`, `erallm_quant.export`, `erallm_quant.driver`, and `erallm-quant run`): supports zero-centred RMSNorm weights (all 12 plus-one families excluding `linear_attn.norm.weight`), configurable BF16 prefix layers, affine-8/raw/trellis-w15 trunk and `lm_head` codecs, 6-bit PLE (`u_6p10_f6`), calibration-bundle `calib_override` wiring, policy-aware resume keys, and single-command atomic `schema_version=2` `--stage all` export.
