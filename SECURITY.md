# Security Policy

## Supported Versions

We provide security updates for the following versions:

| Version | Supported          |
| ------- | ------------------ |
| 4.0.x   | :white_check_mark: |
| < 4.0   | :x:                |

## Reporting a Vulnerability

If you discover a security vulnerability in Auto3D, please report it responsibly.

### How to Report

1. **Do NOT open a public issue** for security vulnerabilities.
2. Email the maintainers directly at: `isayev@andrew.cmu.edu`.
3. Include:
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

### What to Expect

- **Acknowledgment**: Within 48 hours
- **Initial assessment**: Within 1 week
- **Resolution timeline**: Depends on severity

### Severity Levels

| Level | Description | Response Time |
|---|---|---|
| Critical | Remote code execution, data loss | 24–48 hours |
| High | Privilege escalation, DoS | 1 week |
| Medium | Information disclosure | 2 weeks |
| Low | Minor issues | Next release |

## Security Best Practices

When using Auto3D:

1. **Keep updated**: Use the latest `4.0.x` release.
2. **Validate untrusted inputs**: Run `auto3d validate` / `validate_input` before processing untrusted SMILES/SDF files.
3. **Only load trusted custom potentials**: Export custom models as TorchScript archives (required by default); never enable `allow_unsafe_pickle=True` on untrusted `.pt` files.
4. **Isolate untrusted workloads**: Run in sandboxed or containerized environments with least-privilege filesystem permissions.
5. **Use offline mode on air-gapped hosts**: Pre-populate `~/.cache/aimnet` (or `AIMNET_CACHE_DIR`) via `auto3d potentials fetch aimnet2` (or `auto3d potentials fetch --all-featured`) and run with `--offline` / `AUTO3D_OFFLINE=1`.

## Security Model & Known Considerations

### Custom Potential Loader (`potential="/path/to/model.pt"`)

When loading a user-supplied PyTorch model file via `potential="/path/to/model.pt"`
(or `--potential /path/to/model.pt` / `load_potential(str(Path(...)))`),
`Auto3D.engines.potentials.backends.custom.load_custom_module` enforces a
TorchScript-by-default loading policy:

1. **TorchScript required by default**: Loads the archive via
   `torch.jit.load(path, map_location=device)` and verifies that the module
   satisfies the `CustomModule` contract (`coord_pad`, `species_pad`, and
   `forward(self, coords, species, charges) -> energies`).
2. **Eager pickled checkpoints rejected by default**: If the file is not a
   TorchScript archive, `load_custom_module` raises `PotentialLoadError` rather
   than invoking Python `pickle` deserialization.
3. **Explicit opt-in for trusted eager checkpoints**: Callers who need to load
   a trusted eager `nn.Module` checkpoint saved with `torch.save` must
   explicitly pass `allow_unsafe_pickle=True` to `load_potential`,
   `test_potential`, `generate_conformers`, or `load_custom_module` (the CLI
   intentionally does not expose an unsafe-pickle flag). When opted in, Auto3D
   emits a `UserWarning` explicitly noting that pickle deserialization can
   execute arbitrary code, loads via
   `torch.load(path, map_location=device, weights_only=False)`, and verifies
   that the result is an `nn.Module` satisfying the `CustomModule` contract.

Only load custom `.pt` model files from trusted sources, and never enable
`allow_unsafe_pickle=True` for untrusted checkpoints.

### CWD-Hijack-Safe Potential Resolution

`PotentialRegistry.resolve` enforces a fixed resolution precedence designed to
prevent current-working-directory hijacking:

1. **Explicit local filesystem paths** (absolute paths or strings containing
   path separators such as `./model.pt` or `/path/to/model.pt`) resolve strictly
   as existing regular files; directories are rejected.
2. **Registered single potentials and aliases** (built-ins such as `ani2x`,
   `ani2xt`, and installed `auto3d.potentials` plugins) are matched next.
3. **Registered potential families** (such as `aimnet2`, `aimnet2-2025`,
   `aimnet2-nse`, `aimnet2-pd`) are matched **before** checking the current
   working directory — so a hostile file named `aimnet2` or `ani2x` in the CWD
   cannot shadow a built-in potential.
4. **Bare CWD filenames** are checked only when no registered potential or
   family matches, and only regular files are accepted (directories are rejected).

### Downloaded Model Weights & Filesystem Safety

- **Checksum verification**: AIMNet2 weight artifacts cached in `~/.cache/aimnet`
  (or `AIMNET_CACHE_DIR`) are verified against their registry SHA-256 digests
  using stdlib `hashlib` before loading.
- **Atomic writes & path guards**: Output files are written atomically via
  temporary siblings, existing targets are refused unless `overwrite=True` /
  `--force`, overwriting the active input file is always refused even with
  `overwrite=True`, YAML configs are parsed strictly via `yaml.safe_load`, and
  `job_name` rejects path separators, control characters, bare `.`, and `..`
  traversal components.

## Acknowledgments

We thank security researchers who responsibly disclose vulnerabilities.
