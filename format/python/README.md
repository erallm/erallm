# erallm-format

Reference Python reader, writer, and conformance validator for the native `erallm-checkpoint` v1 format contract (`manifest.json`, `trellis-w15` codebook digest `37f72431`, and `Q4PLES1` auxiliary PLE containers).

Zero third-party runtime dependencies (Python standard library only; no NumPy, PyTorch, or GPU required). Includes the `erallm-format` CLI (`erallm-format verify <dir> [--json]` and `erallm-format inspect <dir> [--json]`). Cross-language conformance against the Rust `erallm-format` crate is verified in 0-GPU CI.

## Links

- Documentation and measured results: <https://erallm.dev>
- Source repository: <https://github.com/erallm/erallm>
- Format contract (`erallm-checkpoint` v1): <https://github.com/erallm/erallm/blob/main/format/FORMAT.md>
- Release policy: <https://github.com/erallm/erallm/blob/main/RELEASES.md>

## License

Apache License 2.0.
