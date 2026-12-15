# Picsellia Pipelines CLI

The Picsellia Pipelines CLI lets you quickly create, test, dockerize, deploy, and manage custom processing or training pipelines.


## How it works

A pipeline is simply:

- a Python function (`pipeline.py`)

- calling steps (`steps.py`)

- configured via `run_config.toml`

- run locally or on Picsellia infrastructure

## Workflow at a glance

1. **[Init](#3-init--create-a-new-pipeline)** → generate project template

2. **[Customize](#4-customize-your-pipeline--add-steps--parameters)** → implement steps & parameters

3. **[Test](#5-test--run-your-pipeline-locally)** → run locally

4. **[Smoke Test](#6-smoke-test--validate-the-docker-runtime)** → validate Docker image

5. **[Deploy — Publish Your Pipeline to Picsellia](#7-deploy--publish-your-pipeline-to-picsellia)** → push & register pipeline

## 1. Installation

<details>
<summary>Show installation instructions</summary>


#### With uv (recommended)

```bash
uv pip install picsellia-pipelines-cli
```

#### With Poetry:

```bash
poetry add picsellia-pipelines-cli
```

Check installation:

```bash
pxl-pipeline --help
```
</details>

## 2. Authentication

**Objective: Use the same Picsellia user and environment across all commands**

```bash
pxl-pipeline login
```

<details>
<summary>Show detailed explanation</summary>

This stores your:

- organization
- environment (PROD / BETA / DEV / CUSTOM)
- API token
- optional custom base URL

Other helpful commands:

```bash
pxl-pipeline whoami   # show active context
pxl-pipeline switch   # change organization/environment
pxl-pipeline logout   # clear active context
```
</details>

## 3. Init — Create a new pipeline

**Objective: Generate a ready-to-use pipeline project folder with all required template files**

```bash
pxl-pipeline init <pipeline_name> --type [training|processing] --template <template_name>
```

<details>
<summary>Show detailed explanation</summary>

Examples:
```bash
pxl-pipeline init yolov8 --type training --template yolov8
pxl-pipeline init resize-images --type processing --template dataset_version_creation
```

This generates:

- a single entrypoint: `pipeline.py`

- `config.toml` (metadata + execution parameters). For training pipelines it ends with the optional deploy settings as comments (model version description, image, tags and labels, `[[models]]`), ready to uncomment; see **Deploy** below.

- `Dockerfile` and `.dockerignore`

- a consistent folder structure:

```bash
my-pipeline/
├── pipeline.py
├── steps.py
├── utils/
│   ├── parameters.py
├── config.toml
├── Dockerfile
├── .dockerignore
├── runs/
│   └── run_config.toml   # template for test/smoke-test/launch
└── pyproject.toml
```

You're now ready to implement your custom logic.

</details>

## 4. Customize your pipeline — Add steps & parameters

**Objective: Adapt the pipeline template to your specific use case**

After running `init`, your pipeline project is generated with a default structure:

- `pipeline.py` — your entrypoint

- `steps.py` (a default process step) — implement processing or training steps

- `utils/parameters.py` — define your pipeline parameters

👉 In most cases, if you chose the right template, you only need to modify the existing `process` step to implement your use case.

You do not need to redesign the whole pipeline unless your logic is more advanced.

### Recommended approach

1. Start by editing the existing `process` step

    This step already exposes the correct inputs, outputs, and parameters expected by Picsellia.

2. Only add new steps if needed

   If your pipeline requires additional logic (pre-processing, post-processing, custom validation, chaining operations, etc.), you can:

   - modify the existing step
   - replace it entirely
   - or add new steps and compose them in `pipeline.py`

### Working with Steps

<details>
<summary>Show detailed explanation</summary>

Steps are Python functions decorated with `@step`.
You can define them in `steps.py` and call them freely inside `pipeline.py`.

Example (`steps.py`):

```python
from picsellia_pipeline.core import step

@step
def process(dataset_input, dataset_output):
    # your processing logic here
    dataset_output["images"] = [img.upper() for img in dataset_input["images"]]
    return dataset_output
```

Example pipeline (`pipeline.py`):

```python
from steps import process
from picsellia_pipeline.core import pipeline, step

@pipeline
def dataset_version_creation_pipeline():
    dataset_collection = load_coco_datasets()
    dataset_collection["output"] = process(
        dataset_collection["input"], dataset_collection["output"]
    )
    upload_full_dataset(dataset_collection["output"], use_id=False)
    return dataset_collection
```
</details>

### Adding Parameters

<details>
<summary>Show detailed explanation</summary>

Define pipeline parameters in `utils/parameters.py`.

All parameters declared here are:

- automatically detected by the CLI

- injected at runtime

- uploaded to Picsellia during deploy or sync

Example:

```python
from picsellia.types.schemas import LogDataType
from picsellia_cv_engine.core.parameters import Parameters

class ProcessingParameters(Parameters):
    def __init__(self, log_data: LogDataType):
        super().__init__(log_data=log_data)
        self.datalake = self.extract_parameter(["datalake"], expected_type=str, default="default")
        self.data_tag = self.extract_parameter(["data_tag"], expected_type=str, default="processed")
```

Each parameter requires:

- a key → used as the parameter name on the Picsellia platform

- an expected type → str, int, float, etc.

- a default value → mandatory for parameter registration

Once parameters are defined, you can reference them directly in your step logic and override their values in `run_config.toml`.


</details>

## 5. Test — Run your pipeline locally

**Objective: Ensure your Python code works exactly as expected, using real Picsellia objects**

```bash
pxl-pipeline test <pipeline_name> --run-config-file <path>
```

<details>
<summary>Show detailed explanation</summary>

#### ⚠️ Important
Even though the pipeline runs locally, all datasets, experiments, and outputs are created and updated on the Picsellia platform.

This command:

- runs the pipeline locally in the virtual env (.venv/)
- loads the configuration from your run_config.toml
- interacts with real Picsellia objects
- uploads results to the platform exactly like a real run
- guarantees your step logic and parameters behave correctly

A template run config is generated automatically at:

```bash
<pipeline_name>/runs/run_config.toml
```

You simply need to fill it with your dataset/model IDs, parameters, or metadata.

Example (dataset version creation processing):

```toml
override_outputs = true

[job]
type = "DATASET_VERSION_CREATION"

[input.dataset_version]
id = ""

[output.dataset_version]
name = "test_my_pipeline"

[parameters]
datalake = "default"
data_tag = "processed"
```

Once the file is filled:

```bash
pxl-pipeline test my-pipeline \
  --run-config-file my-pipeline/runs/run_config.toml
```

</details>

## 6. Smoke Test — Validate the Docker runtime

**Objective: Ensure your Dockerfile, dependencies, imports, paths, and runtime fully work before deployment**

```bash
pxl-pipeline smoke-test <pipeline_name> --run-config-file <path>
```

<details>
<summary>Show detailed explanation</summary>

This command:

1. Builds the Docker image
2. Runs the pipeline inside the container (not Python locally)
3. Uses the same run_config.toml as the test command
4. Updates real objects/results on Picsellia

It is your final validation step before deployment.

A successful smoke test strongly indicates that the pipeline will run properly on Picsellia’s infrastructure.

</details>

## 7. Deploy — Publish your pipeline to Picsellia

**Objective: Build, version, push the Docker image, and register/update the pipeline in your organization**

```bash
pxl-pipeline deploy <pipeline_name>
```

<details>
<summary>Show detailed explanation</summary>

This command:

- builds the Docker image
- pushes it to your configured registry
- versions the image
- creates or updates the Picsellia processing or training asset
- ensures the pipeline is ready to be launched from the UI

For training pipelines, define **either** one `[model_version]` **or** several `[[model_versions]]` rows — not both (the CLI will reject ambiguous configs).

**Single target:**

```toml
[model_version]
origin_name = "MyModel"
name = "v1"
framework = "ONNX"
inference_type = "OBJECT_DETECTION"
```

**Multiple targets** (each row must include all fields):

```toml
[[model_versions]]
origin_name = "MyModel"
name = "v1"
framework = "ONNX"
inference_type = "OBJECT_DETECTION"

[[model_versions]]
origin_name = "MyModel"
name = "v2"
framework = "ONNX"
inference_type = "OBJECT_DETECTION"
```

`deploy` propagates Docker image/tag and default parameters to every listed model version.

**Description, image, tags and labels** (optional): declare `description`, `thumbnail`, `tags` and `labels` on a target (`[model_version]` or a `[[model_versions]]` row), and `deploy` sets them on that model version. Each target has its own values; nothing is shared between targets.

```toml
[[model_versions]]
origin_name = "MyModel"
name = "v1"
framework = "ONNX"
inference_type = "OBJECT_DETECTION"
description = """
# My training pipeline

Requirements, parameters, outputs...
"""
thumbnail = "assets/thumbnail.png"
tags = ["yolov8", "detection"]
labels = ["car", "person", "bike"]   # → {"0": "car", "1": "person", "2": "bike"}

[[model_versions]]          # no description, image, tags or labels: left untouched
origin_name = "MyModel"
name = "v2"
framework = "ONNX"
inference_type = "OBJECT_DETECTION"
```

- **`description`**: markdown is supported. It is **replaced at each deploy**, so edits made on the platform are overwritten.
- **`thumbnail`**: path to a `.png`, `.jpg` or `.jpeg` file, relative to the pipeline folder. It is **uploaded again at each deploy**, under a new storage object; previous copies are not deleted. For the image of the model itself, see **Models** below.
- **`tags`**: `deploy` makes the tags of the model version **exactly** this list: missing tags are added (and created in the organization if needed), and tags that are not in the list are **removed**, including tags added on the platform. `tags = []` removes them all.
- **`labels`**: the labelmap of the model version, in the order of the classes the model outputs. A list gives indexes from 0; a table sets them explicitly: `labels = { "0" = "car", "1" = "person" }`. Either way, indexes must run from 0 to N-1 with **no gap** (`{ "0" = "car", "2" = "person" }` is refused). It is **replaced at each deploy**. An empty labelmap is refused, so it can never be wiped by mistake: remove the key to leave the platform labels untouched.
  > ⚠️ Declare `labels` only if your training step does not write the labelmap itself (many trainings set it from the dataset classes). Otherwise the two overwrite each other: the training sets its labelmap, and the next deploy replaces it with yours.
- **Missing or empty** (`description = ""`, `thumbnail = ""`): `deploy` leaves the platform value untouched.
- Values are checked before the Docker build: `deploy` stops on a missing image file, a non-PNG / JPEG image, tags that are not a list of non-empty strings (duplicates and surrounding spaces are ignored), or labels with an empty or duplicate name, an index that is not a non-negative integer, or a gap in the indexes.
- Two `[[model_versions]]` rows for the same `origin_name` and `name` must be identical; rows that differ stop the deploy.
- In the deploy phase, a model version that fails is reported as `Error` and the other targets are still deployed; `deploy` then exits with code 1.
- `[metadata] description` stays the description of the pipeline itself: it is shown by the CLI but **not** sent to the model versions. `thumbnail`, `tags` or `labels` written in `[metadata]` are ignored.

**Models** (optional): each target's `origin_name` is the model that holds the version. `deploy` reuses the model of that name in your organization, and creates it only if it does not exist. To give a created model a description, tags and an image, add a `[[models]]` entry with the same name:

```toml
[[models]]
name = "MyModel"                  # = origin_name of one or more targets
description = "YOLOv8 detectors exported to ONNX"
tags = ["yolov8", "detection"]    # model tags, separate from model version tags
thumbnail = "assets/model.png"    # .png / .jpg / .jpeg, relative to the pipeline folder
```

- Applied **only when `deploy` creates the model** (during the pre-check, before the Docker build). An existing model is **never modified**, as it may be shared with other pipelines. The pre-check then notes that its `[[models]]` entry is not applied (you can remove the entry once the model exists). If the model is created but its tags or image cannot be set, `deploy` says so: in the pre-check it stops before the Docker build; in the deploy phase that target is reported as `Error` and the others are still deployed. Finish the model in the web app, or delete it and deploy again.
- Without a `[[models]]` entry, a new model is created with its name only.
- Checked before anything is created: each entry needs a `name` that matches a target `origin_name` (catches typos), names are unique, only `name`, `description`, `tags` and `thumbnail` are allowed, and the image must exist and be a PNG / JPEG.
- The model image is not exposed by the Picsellia SDK: `deploy` sets it the way the web app does. To change the image of an existing model, use the web app (model Settings → General).
- Framework and inference type are set on model versions, not on models.

**Dataset constraints** (optional): declare which dataset versions the training expects, as named groups of aliases. Picsellia uses them to assign dataset versions when an experiment is created from the model version (Model version → Settings → Constraints).

```toml
[dataset_constraints]
required = true

[[dataset_constraints.groups]]
name = "1 dataset"
description = "One dataset version, split at random into train / val / test."
aliases = ["train"]

[[dataset_constraints.groups]]
name = "3 datasets"
description = "Three dataset versions, each used as it is."
aliases = ["train", "val", "test"]
alias_descriptions = { train = "Training images" }  # optional
```

- When `[dataset_constraints]` is present, `deploy` **replaces** the constraints of every listed model version with it (`groups = []` clears them).
- When it is absent, `deploy` leaves the constraints set in the UI untouched.
- The section is validated before the Docker build: each group needs a unique `name` and at least one alias, and aliases must be unique within a group.

After deployment, the pipeline becomes usable by your team in the Picsellia interface.

</details>

## Launch — Run your pipeline on Picsellia’s infrastructure

*(Optional)*

**Objective: Trigger a real Picsellia job (not local), using the same `run_config.toml`**

```bash
pxl-pipeline launch <pipeline_name> --run-config-file <path>
```

<details>
<summary>Show detailed explanation</summary>

Launch behaves like:

- launching a processing job on a dataset
- or launching a training experiment
- without manually creating an experiment or job in the UI

The `run_config.toml` defines:

- the dataset/model input
- the output dataset or experiment name
- the pipeline parameters

This is equivalent to triggering an actual job from the Picsellia UI.

</details>

## Sync — Synchronize local parameters with Picsellia

*(Optional)*

**Objective: Update parameters stored on Picsellia to match your local**

```bash
pxl-pipeline sync <pipeline_name>
```

<details>
<summary>Show detailed explanation</summary>

For processing pipelines, this syncs:

- default parameter values
- parameter schema / types

Sync is usually unnecessary if you run:

```bash
pxl-pipeline deploy
```

because deploy already updates the parameter definition on the platform.

Training sync is not yet implemented.

</details>

## Tips

- Use `--output-dir` during init to generate the pipeline elsewhere
- Virtual environments are created in `<pipeline>/.venv`
- You can edit `config.toml` at any time (metadata, entrypoints, dependencies)
- Always run `test` → `smoke-test` → `deploy` for a clean workflow
- A successful smoke test almost guarantees a successful production run

--------------------------------

Made with ❤️ by the Picsellia team.
