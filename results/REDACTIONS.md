# Redactions in `results/raw/`

The committed raw measurement logs are a redacted copy of the files fetched from the measurement machines.
Only identifying strings were replaced; **no timing, digest, count or other numeric field is changed**.
The replacement is done by `scripts/redact.py`, which `scripts/collect_results.py` applies to every file it
copies into `results/raw/` (so `results/raw/MANIFEST.sha256` covers the redacted bytes).

## Rule classes

| Class | Pattern (shape of the value) | Replacement |
|---|---|---|
| Home directory of a cluster account | `/home/<domain>/<numeric id>` | `/home/user` |
| Numeric account name | `<6+ digits>_<letters>` (user names, tar owners) | `user` |
| Lab user data directory | `/data/<name>-data` | `/data/lab` |
| Conda environment name | `/envs/<name>` | `/envs/lab-env` |
| GPU UUID | `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` (hex) | `GPU-REDACTED` |
| Bare GPU UUID and machine boot id | JSON string values of the keys `gpu_uuid`, `boot_id` | `REDACTED` |
| Host name (JSON string values of the keys `host`, `node`, `hostname`) | any | `lab-rtx4090`, `laptop-rtx3060` or `madar-h200`, chosen by the machine folder in `results/raw/` |
| Cluster node name (H200 files only: Slurm stdout, `sacct.txt`) | `gpu-<digits>-<digits>[.<domain>]` | `madar-h200` |
| Slurm account | `Account` column of `sacct.txt` data rows; `--account=...` / `-A ...` in batch scripts | `account` |
| Local data paths on the laptop | `<drive>:/<folder>/COSC738` and `<drive>:/<folder>/CCTA` (either slash style) | `/path/to/course-data`, `/path/to` |
| Windows user directory | `<drive>:/Users/<account name>` (either slash style, any letter case) | `/home/user` |
| Profiler trace name (JSON key `traceName`, the temporary export path) | any | `trace.json` |
| Tar archives (`*.tar.gz`) | member owner and group names, uid / gid | `user`, `users`, 1000 / 1000 |

Archives are re-packed deterministically: same members in the same order with the same names, types, modes and
modification times; text members (`.json`, `.jsonl`, `.csv`, `.txt`, `.log`, `.out`, `.err`, `.slurm`, `.sh`,
`.md`) get the rules above, other members are copied byte for byte; the gzip header carries mtime 0 and no
file name, so two runs give identical bytes.

`data/prepare-v1_report.json` (output of the window preparation on the laptop) had its `host` value replaced
the same way (`laptop-rtx3060`).

Profiler traces (`*.json.gz`, one gzip-compressed JSON text) are decompressed, redacted with the text rules
above and compressed again with gzip mtime 0 and no file name; timings, kernel names and event counts are
not touched.

## What did not change

- All timings, step times, throughputs, digests, seeds, sizes and counts. The tables in `results/tables/`,
  the figures in `report/figures/` and `report/key_numbers.json` rebuild byte-identically from the redacted
  `results/raw/` (`scripts/build_tables.py`, `scripts/cost_model.py`, `scripts/make_figures.py`; the
  `notebooks/reproduce.ipynb` notebook runs them).
- Hashes of the code and configuration that were staged on the lab host (`source_files`, `entrypoint_sha256`,
  `runner_sha256` in the runner records) and the hardware descriptions (GPU model, CPU model, driver, CUDA).

## Recorded hashes that refer to the unredacted originals

Each `results/raw/rtx4090/c1-*/receipt.json` records, for the files the runner fetched, the `size` and
`sha256` of the file **as fetched**: `campaign_summary.json`, `campaign_outputs.tar.gz`, `environment.json`,
`contract.json`, `state.json` for the J jobs and the single output JSON, `environment.json`, `contract.json`,
`state.json` for the X jobs. These values were deliberately left as recorded, so they do not match the
redacted files in this directory (they match the unredacted originals). `results/raw/MANIFEST.sha256`
is the checksum list that applies to the committed files.

## Originals

The unredacted originals are kept privately by the author and are available to the course instructor on
request.
