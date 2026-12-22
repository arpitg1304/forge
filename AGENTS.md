# Working in Forge

Use the Python CLI from an editable checkout. For catalog, quality, and Hub work,
install the CPU dependencies with `python -m pip install -e '.[dev,catalog,hub,lerobot,video,zarr,visualize]'`.
The real SigLIP model is optional. Tests use a deterministic CPU substitute.

## Automation

Every command accepts `--json`. Parse stdout once. The top-level fields are
`ok`, `exit_code`, `data`, and `error`. Check the process status before consuming
results. Exit 0 means success, 1 means an operation failed or produced partial
results, 2 means CLI usage error, and 130 means interrupted. Logs from native
libraries may appear on stderr. A failed run may have committed some batches.
Use the same source, limit, and seed to resume.

```bash
forge catalog init ./catalog --json
forge ingest hf://lerobot/pusht -c ./catalog --limit 20 --seed 42 --json
forge query "SELECT episode_id, flags FROM v_latest_quality" -c ./catalog --json
forge studio -c ./catalog --max-thumbnails 0 -o review.html --json
```

Use a fresh catalog for throughput measurements. Hub ingest streams LeRobot v3
metadata and proprioception. Embedding and thumbnail extraction reopen source
media and may download a full snapshot. Check disk space before those steps.
Treat quality flags as evidence for review. Use explicit episode IDs for manual
decisions and record a reason with `--reason-code` and `--reason`.

## Development checks

- Keep raw datasets immutable. Route catalog writes through the manifest-last
  writer. Keep readers compatible with earlier schema files.
- Run `python -m pytest --no-cov -q tests/test_cli.py tests/test_catalog.py tests/test_catalog_dedup.py tests/test_embed.py tests/test_streaming.py`.
  The mock S3 tests bind a temporary loopback port.
- For scoring changes, run `python -m pytest --no-cov -q tests/test_quality.py tests/test_proprio_diagnostics.py tests/test_video_integrity.py`.
- Run Ruff on changed Python files. Keep optional heavyweight imports lazy.
- See [bench/README.md](bench/README.md) for timing boundaries and synthetic
  ground truth. Keep synthetic results separate from real robot measurements.
