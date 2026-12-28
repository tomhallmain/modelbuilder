# Model Builder

CLI-first toolkit for training image-classification models with **PyTorch** or **Keras/TensorFlow**. Optional **PySide6** desktop UI (`mb-gui`) calls the same `mb` APIs as the command line.

> **Disclaimer:** Active development; not fully battle-tested.

## Features

- **Framework Agnostic**: Train models with PyTorch or Keras
- **Multiple Architectures**: ResNet, EfficientNet, and more
- **Data Pipeline**: Modular data processing pipeline (gather, convert, deduplicate, dataset creation)
- **Transfer Learning**: Two-phase training (frozen/unfrozen) with learning rate scheduling
- **Model Conversion**: Convert models to ONNX or SafeTensors format
- **Snapshot Tracking**: Track data samples through the entire pipeline

## Install

```bash
pip install -e .            # command line only
pip install -e ".[gui]"     # with the desktop UI (PySide6)
# Further extras: .[pytorch]  .[keras]  .[mcp]  .[all]  (all includes gui, but not mcp)
```

Extras can be combined, e.g. `pip install -e ".[gui,pytorch]"`. `requirements.txt` includes the
desktop UI and the test packages. The `keras` and `all` extras need Python 3.11 or newer.

### PyTorch with CUDA

On Windows, PyPI only has CPU builds of torch. For training on an NVIDIA GPU, install torch
from the PyTorch index before the extras. The compiled build uses CUDA 13.0 (`cu130`), so the
same tag keeps a checkout and the build on the same torch:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[pytorch]"
```

CUDA 13 needs an NVIDIA driver that supports it: `nvidia-smi` must show `CUDA Version: 13.0`
or higher. With an older driver, update it, or pick the tag that driver supports at
https://pytorch.org/get-started/locally/ (e.g. `cu128`).

If installing an extra makes pip upgrade torch (e.g. to satisfy a newer `transformers`), a
CUDA build is silently replaced by a CPU one. Check afterwards with
`python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"` and, if
needed, restore CUDA without touching other packages:
`pip install --force-reinstall --no-deps torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130`.

Launch the GUI (needs the `gui` extra): `mb-gui` or `python -m ui`.

## Tests

From repo root with `requirements.txt` installed: `python -m pytest tests/`

Order and layout are controlled in `tests/conftest.py` (`integration/` → `framework/` → `unit/` & co. → `ui/` → `e2e/`). **`tests/e2e/`** runs train + ONNX via `mb.cli.main`. **`ui_e2e`** includes the same-sized PyTorch+ONNX path **through the Train and Convert pages** (`test_ui_e2e_headless.py`) plus a fast shell-only test (nav + About). E2E may need PyTorch + **onnx** (`pip install -e ".[onnx]"` or `.[all]`); missing deps **skip** tests. Quick run: `pytest tests/ -m "not slow"`. Skip reasons: `pytest tests/ -rs`.

## Quick start (image classification)

```bash
mb data gather --source-dir /path/to/source --subdirs dir1 dir2 --target-count 16000
mb data convert --raw-data-dir raw_data
mb data deduplicate --raw-data-dir raw_data
mb data create-dataset --raw-data-dir raw_data --data-dir data --test-per-class 1000

mb train --framework pytorch --architecture resnet34 --data-dir data
# mb train --framework keras --architecture resnet50 --data-dir data

mb convert --input model.pth --output model.onnx --target onnx \
  --architecture resnet34 --num-classes 3
```

Use `mb --help` and `mb <subcommand> --help` for full flags. Config precedence: defaults → YAML (`mb --config my_pipeline.yaml <subcommand>`) → CLI.

## Quick start (text classification)

Binary classifiers over short strings, trained from a labelled `dataset.tsv` (`text`,
`label`, `split`; optional `tier`, `source`, `category_hint`, `group` and a reference-score
column) plus an optional `manifest.json`, `label_conflicts.tsv` and unlabeled file. Tier
roles (`gold_tiers`, `unreviewed_tier`), the reference-score column and the unlabeled file
name are set per dataset in the config. Everything is
configured by the pipeline YAML's `text_classification` section (see
`mb/config/text_classification.example.yaml`); unknown keys there are errors.

The neural backends need torch; for a GPU see [PyTorch with CUDA](#pytorch-with-cuda), as
installing `.[text]` can replace a CUDA torch with a CPU one.

```bash
pip install -e ".[text]"            # char_ngram_linear (CPU)
pip install -e ".[pytorch,text]"    # also embedding_probe / encoder_finetune

mb --config my_text_pipeline.yaml text verify     # hashes, counts, uniqueness, group/split isolation
mb --config my_text_pipeline.yaml train           # model.default_type: text_classification
mb train --model-type text_classification --text-backend encoder_finetune \
    --text-model-id answerdotai/ModernBERT-base --epochs 3
mb text evaluate --model data/models/text_runs/<run>
mb text score --model data/models/text_runs/<run> --input lines.txt --output scores.tsv
mb text compare "data/models/text_runs/*"
```

Each run writes `<runs_dir>/<timestamp>_<backend>_<model>/` with `config.yaml`,
`environment.json`, `model/`, `calibrator.json`, `thresholds.json`, `metrics.json`,
`predictions_test.tsv`, `review_queue.tsv`, `unlabeled_scores.tsv`, `extra_reports.json`,
`MODEL_CARD.md` and `predict.py`. `predict.py` scores strings without `mb` installed (only numpy
and the backend's libraries): `python predict.py "some string"`, or
`from predict import load; load().score([...])`. In the GUI: Train page (model type `text_classification`), Text page
(verify/evaluate/score/compare), Pipeline page (Text classification tab).

## Commands

PyTorch files (`.pth`/`.pt`) can contain code that runs when they are opened, so `mb` loads
only weights and refuses anything else. `info model`, `convert`, `evaluate`, `export bundle`
and `train --resume-from` accept `--allow-unsafe-load` for files whose origin you trust.
torch 2.6 or later is required: earlier releases have a known flaw that lets a crafted file
bypass this protection (CVE-2025-32434).

### Data

```bash
mb data gather --source-dir PATH --subdirs DIR1 DIR2 [--target-count N]
mb data convert --raw-data-dir PATH [--format jpeg]
mb data deduplicate --raw-data-dir PATH
mb data upscale --raw-data-dir PATH [--review-dir PATH]
mb data create-dataset --raw-data-dir PATH --data-dir PATH [--test-per-class N] [--yes]
```

`create-dataset` asks for confirmation when source and target are on the same drive (on
Windows not on the system drive). Without a terminal it stops there; `--yes` confirms it.

### Training

```bash
mb train [--framework pytorch|keras] [--architecture NAME] \
    [--data-dir PATH] [--output-dir PATH] \
    [--frozen-epochs N] [--unfrozen-epochs N] \
    [--batch-size N] [--image-size N] \
    [--resume-from PATH] [--run-id ID]
```

Large transformer backbones (e.g. `siglip2_so400m_patch16_512`, which needs the
`transformers` extra) generally need the opt-in fine-tuning options to fit and train well
on a single GPU:

```bash
mb train --architecture siglip2_so400m_patch16_512 --image-size 512 \
    --batch-size 8 --grad-accum-steps 4 \
    --frozen-epochs 2 --unfrozen-epochs 10 --unfrozen-lr-max 1e-4 --unfrozen-lr-min 1e-6 \
    --optimizer adamw --weight-decay 0.05 --layer-decay 0.8 \
    --mixed-precision bf16 --gradient-checkpointing --restore-best
```

All of these default to the original behavior (Adam, fp32, one learning rate, final-epoch
weights) and can also be set under `training:` in the pipeline config.
`mb/config/image_classification_siglip2_so400m.example.yaml` is a ready-made pipeline config
with the same settings; copy it into the project and run `mb --config <copy> train`.

Example pipeline configs for other image-classification families sit beside it in
`mb/config/`, each holding only the keys that differ from the defaults, with comments on
why: `image_classification_resnet` (320px with class weighting), `_mobilenet` (small and
fast), `_efficientnet` (B4 at 380px), `_convnext` (large CNN, AdamW), `_focalnet`
(shortest-edge crop), `_vit` and `_siglip2_base` (fixed-resolution transformers with
layer-wise decay). Their values are starting points, not tuned results.

### Conversion

```bash
mb convert --input PATH --output PATH --target onnx|safetensors \
    [--framework pytorch|keras] \
    [--architecture NAME] [--num-classes N] [--image-size N]
```

### Information

```bash
mb info model --path PATH
mb info dataset --data-dir PATH
```

### JSON output

`info`, `evaluate`, `text` and `data estimate-space` accept `--json` after the subcommand.
stdout then holds exactly one JSON document, and log messages go to stderr:

```json
{"schema": 1, "command": "info dataset", "ok": true, "result": {}}
{"schema": 1, "command": "info model", "ok": false, "error": {"code": "not_found", "message": "..."}}
```

- `ok` says whether the command delivered a result. A failed `text verify` or too little disk
  space is a result with `"ok": true`, its own `result.ok` false and a non-zero exit code.
- `error.code` is one of `not_found`, `invalid_input`, `unsafe_file`, `missing_dependency`,
  `not_implemented`, `cancelled`, `failed`. `message` is translated, codes and keys are not.
- If `info model` can identify a file but not read its contents, `result.details` is null and
  `result.details_error` holds the code and message.
- NaN and infinite numbers become null.
- Invalid command-line options print usage help to stderr, leave stdout empty and exit with 2.

### Following long runs

The long-running commands (`data gather|convert|deduplicate|upscale|create-dataset`, `train`,
`convert`, `evaluate`, `text evaluate|score`, `export bundle`) accept `--job-dir PATH` after the
subcommand. Another program can then follow and stop the run through that folder:

- `progress.json` holds `message`, `fraction` (0 to 1, or null when unknown), `pid` and
  `updated_at` (UTC). The timestamp is renewed every few seconds while the process lives.
  The `data` steps, `convert` and `export bundle` report no progress of their own.
- Creating a file named `cancel` stops the run at its next checkpoint, with exit code 130. A
  model conversion or bundle export that has started runs to its end.
- `result.json` is written last, in the format described under [JSON output](#json-output). A
  process that is killed leaves none.

Use a new folder for each run; one with files from another run is refused.

## MCP server

`mb mcp` lets an [MCP](https://modelcontextprotocol.io) client on the same machine inspect and
evaluate models and datasets, with `--allow-write` also prepare datasets and convert models, and
with `--allow-train` train models. It speaks MCP over stdio, opens no network port, and needs
Python 3.11 or newer:

```bash
pip install -e ".[mcp,pytorch]"
```

The client starts the server itself. Many clients take a configuration like this one; use the
full path of `mb` if the client does not see your Python environment:

```json
{
  "mcpServers": {
    "modelbuilder": {
      "command": "mb",
      "args": ["mcp", "--root", "D:/ml/models", "--root", "D:/ml/data"]
    }
  }
}
```

Paths outside the `--root` folders are refused. To use a pipeline config, put
`"--config", "PATH"` before `"mcp"`.

| Tools | |
|---|---|
| `info_model`, `info_dataset`, `estimate_space`, `text_verify`, `text_compare_runs` | answer directly |
| `evaluate_metrics`, `evaluate_misclassified`, `evaluate_compare` | run as a job |
| `job_status`, `job_list`, `job_log`, `job_cancel` | follow and stop jobs |
| `data_gather`, `data_convert`, `data_deduplicate`, `data_upscale`, `data_create_dataset` | run as a job; only with `--allow-write` |
| `convert_model`, `export_bundle`, `text_evaluate`, `text_score` | run as a job; only with `--allow-write` |
| `train` (image classifier, text classifier or image LoRA) | runs as a job; only with `--allow-train` |

Both options go after `"mcp"`, like `--root`, and neither includes the other. Without them these
tools are not offered.

- Jobs run one at a time and go on when the client closes; a later session finds them again.
  They live in `jobs/` in the app data directory and are removed after 30 days. Queued jobs
  start only while a server is running. On Windows, a client that ties child processes to its
  own lifetime also ends the running job, which then shows as `lost`.
- Without these options the server changes no models or datasets. It writes job folders, logs,
  and the cache file of `estimate_space` in the raw data folder.
- With them, existing output files and non-empty output folders are only touched when a call sets
  `overwrite`. `data_deduplicate` deletes duplicates and images under 80 px for good,
  unless `list_only` is set.
- `text_evaluate` and `text_score` may download the embedding model of an `embedding_probe` run
  from the Hugging Face hub. `train` downloads pretrained weights that are missing.
- `train` uses PyTorch and leaves the dataset and its snapshot unchanged. After a failed or
  cancelled training, `job_status` names a finished model or the last checkpoint.
- PyTorch files are loaded weights-only. The server evaluates no Keras models, because opening
  such a file can run code.
- The client's model sees file names, class names, logs and metadata from your folders. Only
  give it folders whose contents it may see. Links inside a dataset are followed.

`python scripts/check_mcp_server.py` checks the server end to end with test data of its own: all
permission levels, a job that outlives the client, and a training that is cancelled and resumed.
With `--model`, `--dataset` and `--architecture` it runs only the reading tools, on your files.

## Build

`build_exe.py` compiles single-file executables with [Nuitka](https://nuitka.net/) into
`dist/`: `ModelBuilder` (the GUI) and, with `--with-headless`, `ModelBuilderHeadless` (the
`mb` CLI without Qt); `.exe` on Windows. Nuitka does not cross-compile, so build on each target
OS. Needs a C compiler (on Windows Visual Studio Build Tools, or Nuitka downloads MinGW) and the
Python named in `.python-version`.

```bash
python build_exe.py --with-headless [--with-oqs]
```

- The build installs its own `.venv-build` from `requirements-build.txt`, adding the PyTorch
  CUDA 13.0 index, so the executables carry torch `+cu130` and train on the GPU only where the
  NVIDIA driver supports CUDA 13 (see [PyTorch with CUDA](#pytorch-with-cuda)); elsewhere they
  run on the CPU. `requirements-build.txt` pins torch to a release the cu130 index has; for
  one it lacks, pip would take PyPI's CPU torch. A `.venv-build` left from another CUDA tag
  keeps its torch: delete it first. The build stops before compiling when its torch is not a
  `+cu130` build.
- `--with-oqs` bundles liboqs for quantum-safe keys; build with it when
  `python scripts/key_material.py` reports the quantum encryptor.
- tensorflow (Keras) and the LoRA stack (diffusers, peft) are not in the build.
- Each executable is smoke-tested (`--smoke-test`) with all app data in a scratch directory.
  Its output goes to the build log; after a failure its log files are kept in
  `build/logs/smoke-<exe>-<build id>/`.
  The build records itself in `build/nuitka/build_info.json` and the build venv in
  `build/nuitka/build-requirements.lock.txt`; `--lock=<file>` repeats a recorded build.
- At first start an executable unpacks to `unpacked/` in the app data directory; settings,
  cache and keys are the same as a checkout's (see below).

Before compressing, the build waits for enough free memory, using the plugin that
[app-release](https://github.com/tomhallmain/release-tools) ships; without app-release
installed it warns and does not wait. Releases are made with `app-release <checkout>` (a
separate tool, installed with pipx; see its README for the options), from a committed checkout,
with `--variant cuda` for the CUDA build, e.g. `app-release . --no-upload --variant cuda` and
then `app-release . --variant cuda`.

## Configuration

Configuration can be provided via:
1. Default values (built-in)
2. YAML config file (`mb --config my_pipeline.yaml <subcommand>`)
3. Command-line arguments (highest priority)

Relative paths inside a pipeline YAML (`data.raw_data_dir`, `data.data_dir`, `paths.models_dir`, `text_classification.data_dir` / `runs_dir`) resolve against the folder holding that YAML, or against the GUI workspace root when the YAML lies inside it. With no YAML of your own (built-in defaults, or the `pipeline.yaml` the GUI saves in the app data directory) they resolve against the GUI workspace root if one is set, else `Documents/ModelBuilder` (set `MODELBUILDER_WORK_DIR` to choose another folder). Paths given on the command line (`--data-dir`, `--config`, …) resolve from the current directory as usual.

## Encrypted cache keys

The app info cache (`app_info_cache.enc`, with its `.bak*` backups) is encrypted and sits in `cache/` under the app data directory: `%APPDATA%\ModelBuilder` on Windows, `~/.local/share/ModelBuilder` elsewhere, next to `logs/` and `application.yaml`. Cache files left in the repo root by older versions are moved there on first start, unless a file of the same name is already there, in which case nothing is moved and a warning names the clash. Its keys sit in `MyPersonalApplicationsService/modelbuilder__key_store.json` under `%LOCALAPPDATA%` on Windows, `~/Library/Application Support` on macOS and `$XDG_DATA_HOME` (default `~/.local/share`) elsewhere; only the passphrase protecting them stays in the OS keychain. Keys kept in the keychain by older versions are moved into that file on first start. After every write the key store is backed up to an external drive (set `MODELBUILDER_KEY_BACKUP_DIR` to choose where). Run `python scripts/key_material.py` to check that backup's state, or `python scripts/key_material.py backup` to take one by hand.

## Supported Architectures

| Family | PyTorch | Keras |
|---|---|---|
| ResNet | 18, 34, 50, 101, 152 | 50, 101, 152 |
| EfficientNet | B0–B4 | B0–B3 |
| MobileNet | V2, V3 small/large | V2, V3 small/large |
| DenseNet | 121, 169, 201 | 121, 169, 201 |
| VGG | 16, 19 | 16, 19 |
| ConvNeXt | tiny, small, base, large | – |
| SigLIP2, ViT, FocalNet (`transformers` extra) | yes | – |

## Layout

Python package **`mb/`** holds CLI, data modules, trainers, conversion. **`ui/`** is the desktop shell.

## License

MIT. See [LICENSE](LICENSE).
