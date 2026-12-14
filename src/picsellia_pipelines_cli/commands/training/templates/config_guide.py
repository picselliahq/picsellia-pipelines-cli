"""Commented guide appended to the config.toml of training pipelines.

`config.toml` is written with `toml.dump`, which cannot write comments, so the
optional deploy settings are appended as a commented block right after
[model_version], ready to be uncommented.
"""

# Optional keys of a target ([model_version] or a [[model_versions]] row).
MODEL_VERSION_SETTINGS_EXAMPLE = '''description = """
# My training pipeline

Requirements, parameters, outputs...
"""
thumbnail = "assets/thumbnail.png"
tags = ["detection"]
labels = ["car", "person"]
'''

# Details of a model that deploy creates.
MODELS_EXAMPLE = """[[models]]
name = "MyNewModel"
description = "Detectors trained with this pipeline"
tags = ["detection"]
thumbnail = "assets/model.png"
"""


def _commented(toml_text: str) -> str:
    return "".join(f"# {line}\n" if line else "#\n" for line in toml_text.splitlines())


TRAINING_CONFIG_GUIDE = (
    "\n"
    "# ─────────────────────────────────────────────────────────────────────────\n"
    "# Optional deploy settings: uncomment what you need (see the README, Deploy).\n"
    "# `pxl-pipeline deploy` rewrites this file and removes these comments.\n"
    "#\n"
    "# Model version settings, keys of [model_version] above. Set at each deploy;\n"
    "# a missing key leaves the platform value untouched.\n"
    "#   thumbnail: .png / .jpg / .jpeg, relative to this folder\n"
    "#   tags:      the EXACT tags of the version (other tags are removed)\n"
    '#   labels:    labelmap, a list gives indexes from 0 → {"0": "car", "1": "person"}\n'
    "#              (indexes 0..N-1, no gap); skip it if training sets the labelmap\n"
    + _commented(MODEL_VERSION_SETTINGS_EXAMPLE)
    + "#\n"
    "# Several targets: replace [model_version] with [[model_versions]] rows, each\n"
    "# with origin_name, name, framework, inference_type and its own settings.\n"
    "#\n"
    "# Details of a model that deploy creates, for a new origin_name. An existing\n"
    "# model, such as the one selected or created by init, is never modified.\n"
    + _commented(MODELS_EXAMPLE)
    + "#\n"
    "# Dataset version constraints: see [dataset_constraints] in the README.\n"
)
