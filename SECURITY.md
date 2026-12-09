# Security Policy

## Supported versions

Supported release lines are tracked in a single table at [RELEASES.md#supported-versions](RELEASES.md#supported-versions). During `0.x`, only the latest `0.x` line (currently `0.1.x` and `main`) receives security fixes.

## Reporting a vulnerability

Report privately through GitHub's private vulnerability reporting on this repository (**Security -> Report a vulnerability** at <https://github.com/erallm/erallm/security/advisories/new>). Do not open a public issue, pull request or discussion for a suspected vulnerability.

Include:

- affected component (`format/`, `runtime/`, `quant/`, `eval/`, `website/`) and commit SHA;
- steps to reproduce, ideally with a minimal checkpoint or manifest that triggers the issue;
- impact as you understand it.

We aim to acknowledge reports within 5 business days and to agree on a disclosure date with you. We credit reporters in the advisory unless you ask us not to.

## Scope

Treat every checkpoint directory, manifest, tensor table, PLE container and tokenizer file as untrusted input. In scope:

- memory-safety or bounds issues when `erallm-format`, `erallm-runtime` or the CUDA/Metal backends open or decode a crafted checkpoint (including `trellis-w15` payloads and `Q4PLES1` containers);
- integrity bypasses, such as a checkpoint that passes `erallm check` with a mismatched codebook digest or CRC;
- path traversal or arbitrary file access through manifest fields;
- issues in `erallm serve` (request handling, resource exhaustion from a single request);
- supply-chain issues in this repository's CI workflows or release pipeline.

Out of scope: output quality or factuality of any checkpoint, denial of service that needs local access to the machine, and vulnerabilities in third-party baselines (report those upstream).
