# Validating experiment evidence

Install the optional research dependency from the repository root:

```bash
python -m pip install -e '.[research]'
python -m datapath_doctor.experiment_evidence /path/to/run/manifest.json \
  --schema experiments/research/experiment-record.schema.json
```

Artifact paths are relative to the manifest's directory. Keep raw files there;
the validator checks SHA-256 hashes, rejects escaping paths and verifies
selected semantic invariants in addition to JSON Schema. Use
`--metadata-only` only for preliminary checks before artifacts are available.

This is an integrity gate, not an authenticity guarantee. It cannot establish
that a claimed measurement, Git checkout, authorization, or fault actually
occurred. Verify those independently and archive the exact configuration and
raw logs. Do not validate an actively changing artifact directory; use a
completed, isolated run directory. A dirty source digest must refer to an
archived patch. Completed runs must include at least one raw output.
