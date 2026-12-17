# herc-pipeline

The Herculaneum processing pipeline: Slurm jobs that turn raw photogrammetry and
spectral scans into published datasets. Start with `README.md`.

- **Run everything from `pipeline/`.** The modules import each other flat because
  Slurm runs a spooled copy of each stage script.
- **Read `pipeline/DECISIONS.md` before changing a default**, and add to it when a
  measurement settles something.
- **Consider a version bump for every pipeline change.** The rules are in
  `pipeline/METADATA_SCHEMA.md`. Suggest one and leave the decision to the person
  you are working with.
- **Clusters run tagged releases only**, so every deployed change needs a new
  `PIPELINE_VERSION` and a matching `v` tag.

## Tests

```shell
pip install -r requirements.txt pytest ruff
python3 -m pytest
ruff check .
shellcheck --severity=warning pipeline/*.sh
```
