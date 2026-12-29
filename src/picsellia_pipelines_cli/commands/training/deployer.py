from pathlib import Path

import orjson
import typer
from picsellia import Client, Model, ModelVersion, Tag
from picsellia.exceptions import ResourceNotFoundError
from picsellia.types.enums import Framework, InferenceType, ObjectDataType, TagTarget

from picsellia_pipelines_cli.utils.dataset_constraints import (
    apply_dataset_constraints,
    describe_dataset_constraints,
    parse_dataset_constraints,
)
from picsellia_pipelines_cli.utils.deployer import (
    Bump,
    build_and_push_docker_image,
    bump_pipeline_version,
    prompt_docker_image_if_missing,
)
from picsellia_pipelines_cli.utils.env_utils import Environment, get_env_config
from picsellia_pipelines_cli.utils.logging import bullet, hr, kv, section
from picsellia_pipelines_cli.utils.pipeline_config import PipelineConfig

ModelVersionDeployResult = tuple[str, str, str]  # (target_label, status, details)


def _validate_enum_name(value: str, enum_cls, field_name: str) -> str:
    candidate = (value or "NOT_CONFIGURED").upper()
    if candidate not in enum_cls.__members__:
        allowed = ", ".join(enum_cls.__members__.keys())
        typer.echo(f"❌ Invalid {field_name} '{value}'. Allowed values: {allowed}.")
        raise typer.Exit(code=1)
    return candidate


def deploy_training(
    pipeline_name: str,
    env: Environment,
    organization: str | None = None,
    bump: Bump | None = None,
):
    """Deploy a training pipeline to Picsellia.

    Steps performed:
        1. Ensure environment variables and load pipeline config.
        2. Display pipeline metadata (name, type, description).
        3. Ensure model + version exist on the target host(s).
        4. Build & push Docker image (new version + "latest" or "test").
        5. Update model version with Docker details, default parameters and,
           when [dataset_constraints] is declared, its dataset version constraints.
           description, thumbnail, tags and labels declared on a target
           ([model_version] or a [[model_versions]] row) are set on that model
           version (see README).
        A model created by the deploy gets the description, tags and thumbnail
        of its [[models]] entry; an existing model is never modified.

    Args:
        pipeline_name: The name of the pipeline project to deploy.
        env: The environment to deploy.
        organization: The organization to deploy to.
        bump: The version to bump the pipeline from.

    Raises:
        typer.Exit: If no environment matches the provided host.
    """
    pipeline_config = PipelineConfig(pipeline_name=pipeline_name)

    # ── Environment ─────────────────────────────────────────────────────────
    section("🌍 Environment")
    env_config = get_env_config(organization=organization, env=env)
    kv("Host", env_config["host"])
    kv("Organization", env_config["organization_name"])

    # ── Pipeline details ─────────────────────────────────────────────────────
    section("🧩 Pipeline")
    kv("Type", pipeline_config.get("metadata", "type"))
    kv("Description", pipeline_config.get("metadata", "description"))

    prompt_docker_image_if_missing(pipeline_config=pipeline_config)
    new_version = bump_pipeline_version(pipeline_config=pipeline_config, bump=bump)
    runtime_tag = "test" if "-rc" in new_version else "latest"
    tags_to_push = [new_version, runtime_tag]

    image_name = pipeline_config.get("docker", "image_name")

    model_targets = _get_model_targets(pipeline_config)
    section("Model targets")
    kv("Count", str(len(model_targets)))
    for idx, target in enumerate(model_targets, start=1):
        declared = [key for key in _VERSION_SETTING_KEYS if key in target]
        kv(
            f"Target {idx}",
            f"{target['origin_name']}:{target['name']} "
            f"[{target['framework']}/{target['inference_type']}]"
            + (f" — sets {', '.join(declared)}" if declared else ""),
        )

    # Validate before building the image so a config error fails fast.
    model_settings = _parse_models(
        pipeline_config.config.get("models"),
        model_targets,
        pipeline_config.pipeline_dir,
    )
    section("Models (applied only when created)")
    if not model_settings:
        kv("Status", "no [[models]] — new models are created with their name only")
    for model_name, settings in model_settings.items():
        declared = [
            key for key in ("description", "tags", "thumbnail") if key in settings
        ]
        kv(model_name, ", ".join(declared) if declared else "name only")

    dataset_constraints = parse_dataset_constraints(pipeline_config.config)
    section("🗂️ Dataset constraints")
    if dataset_constraints is None:
        kv("Status", "not declared — left unchanged on the platform")
    else:
        for label, value in describe_dataset_constraints(dataset_constraints):
            kv(label, value)

    # ── Ensure model/version exist before build ──────────────────────────────
    section("Model / Version (Pre-check)")
    bullet(f"Checking {env_config['host']}...", accent=True)
    client = Client(
        api_token=env_config["api_token"],
        organization_name=env_config["organization_name"],
        host=env_config["host"],
        session=env_config["session"],
    )
    default_parameters = pipeline_config.extract_default_parameters()
    precheck_results = _ensure_model_versions_on_host(
        client=client,
        model_targets=model_targets,
        default_parameters=default_parameters,
        model_settings=model_settings,
        apply_deployment=False,
    )
    _log_model_version_results(precheck_results, title="Pre-check results")

    section("Docker")
    kv("Image", image_name)
    kv("Will push tags", ", ".join(tags_to_push))

    bullet("Building and pushing image…", accent=True)
    build_and_push_docker_image(
        pipeline_dir=pipeline_config.pipeline_dir,
        image_name=image_name,
        image_tags=tags_to_push,
        force_login=True,
    )
    bullet("Image pushed ✅", accent=False)

    pipeline_config.config["metadata"]["version"] = str(new_version)
    pipeline_config.config["docker"]["image_tag"] = str(runtime_tag)
    pipeline_config.save()

    # ── Register/Update Model + Version with Docker info ────────────────────
    section("📦 Model versions (deploy)")
    kv("Host", env_config["host"])
    deploy_results: list[ModelVersionDeployResult] = []
    try:
        client = Client(
            api_token=env_config["api_token"],
            organization_name=env_config["organization_name"],
            host=env_config["host"],
            session=env_config["session"],
        )
        deploy_results = _ensure_model_versions_on_host(
            client=client,
            model_targets=model_targets,
            default_parameters=default_parameters,
            image_name=image_name,
            image_tag=pipeline_config.get("docker", "image_tag"),
            dataset_constraints=dataset_constraints,
            model_settings=model_settings,
            apply_deployment=True,
        )
        _log_model_version_results(deploy_results, title="Deploy results")
    except typer.Exit:
        raise
    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        deploy_results = [
            (target["origin_name"] + ":" + target["name"], "Error", str(e))
            for target in model_targets
        ]

    section("✅ Summary")
    kv("Pipeline", pipeline_name)
    kv("Host", env_config["host"])
    kv("Docker image", f"{image_name}:{pipeline_config.get('docker', 'image_tag')}")
    kv("Pipeline version", str(new_version))
    for target_label, status, details in deploy_results:
        kv(target_label, f"{status} — {details}")
    typer.echo("")
    hr()
    _report_deploy_outcome(pipeline_name, deploy_results)


def _report_deploy_outcome(
    pipeline_name: str, deploy_results: list[ModelVersionDeployResult]
) -> None:
    """Print the final deploy message.

    Raises:
        typer.Exit: With code 1 if any model version failed to deploy.
    """
    failed = [result for result in deploy_results if result[1] == "Error"]
    if failed:
        typer.secho(
            f"❌ Training pipeline '{pipeline_name}': {len(failed)} of "
            f"{len(deploy_results)} model version(s) failed to deploy",
            fg=typer.colors.RED,
            bold=True,
        )
        raise typer.Exit(code=1)
    typer.secho(
        f"Training pipeline '{pipeline_name}' deployed to "
        f"{len(deploy_results)} model version(s)",
        fg=typer.colors.GREEN,
        bold=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _normalize_model_target(
    target: dict, pipeline_dir: Path, index: int | None = None
) -> dict:
    """Validate and normalize a model version target from config.

    description / thumbnail / tags / labels are copied only when the target declares them:
    a missing key leaves the platform value untouched.
    """
    prefix = f"model_versions[{index}]" if index is not None else "model_version"
    origin_name = target.get("origin_name")
    version_name = target.get("name")
    if not origin_name or not version_name:
        typer.echo(
            "Missing model configuration.\n"
            f"Please provide '{prefix}.origin_name' and '{prefix}.name'."
        )
        raise typer.Exit(code=1)

    framework = _validate_enum_name(
        value=target.get("framework") or "NOT_CONFIGURED",
        enum_cls=Framework,
        field_name="framework",
    )
    inference_type = _validate_enum_name(
        value=target.get("inference_type") or "NOT_CONFIGURED",
        enum_cls=InferenceType,
        field_name="inference_type",
    )
    normalized = {
        "origin_name": origin_name,
        "name": version_name,
        "framework": framework,
        "inference_type": inference_type,
    }
    if "description" in target:
        normalized["description"] = _parse_description(
            target["description"], f"{prefix}.description"
        )
    if "thumbnail" in target:
        normalized["thumbnail"] = _resolve_thumbnail_path(
            target["thumbnail"], pipeline_dir, f"{prefix}.thumbnail"
        )
    if "tags" in target:
        normalized["tags"] = _parse_tags(target["tags"], f"{prefix}.tags")
    if "labels" in target:
        normalized["labels"] = _parse_labels(target["labels"], f"{prefix}.labels")
    return normalized


# Optional per-target settings synced to the model version at deploy.
_VERSION_SETTING_KEYS = ("description", "thumbnail", "tags", "labels")


_MODEL_VERSION_DEPLOY_KEYS = frozenset(
    {"origin_name", "name", "framework", "inference_type", *_VERSION_SETTING_KEYS}
)


def _model_version_section_is_defined(table: dict) -> bool:
    """True when [model_version] declares deploy fields (not just init metadata like id)."""
    return bool(_MODEL_VERSION_DEPLOY_KEYS.intersection(table.keys()))


def _dedupe_model_targets(targets: list[dict]) -> list[dict]:
    """Keep one entry per (origin_name, name).

    Identical rows are merged; rows that differ would silently lose settings.

    Raises:
        typer.Exit: If two rows target the same model version with different values.
    """
    by_key: dict[tuple[str, str], dict] = {}
    for target in targets:
        key = (target["origin_name"], target["name"])
        if key in by_key and by_key[key] != target:
            typer.echo(
                f"❌ Duplicate [[model_versions]] rows for '{key[0]}:{key[1]}' "
                "with different values: keep a single row per model version."
            )
            raise typer.Exit(code=1)
        by_key[key] = target
    return list(by_key.values())


def _get_model_targets(cfg: PipelineConfig) -> list[dict]:
    """Extract model version targets from config.

    Use exactly one of:
      - [model_version] for a single deploy target
      - [[model_versions]] for multiple deploy targets (each row must be complete)
    """
    config = cfg.config or {}
    raw_multi = config.get("model_versions")
    single = (
        config.get("model_version")
        if isinstance(config.get("model_version"), dict)
        else {}
    )

    has_multi = bool(raw_multi)
    has_single = _model_version_section_is_defined(single)

    if has_multi and has_single:
        typer.echo(
            "❌ Ambiguous model configuration: use either [model_version] OR "
            "[[model_versions]], not both.\n"
            "  • Single target  → [model_version] with origin_name, name, framework, inference_type\n"
            "  • Many targets   → [[model_versions]] only (repeat full fields on each row)"
        )
        raise typer.Exit(code=1)

    if has_multi:
        if not isinstance(raw_multi, list):
            typer.echo(
                "❌ Invalid config: 'model_versions' must be an array of tables "
                "(use [[model_versions]] in TOML)."
            )
            raise typer.Exit(code=1)

        normalized_targets: list[dict] = []
        for i, target in enumerate(raw_multi):
            if not isinstance(target, dict):
                typer.echo(f"❌ Invalid model_versions[{i}] entry.")
                raise typer.Exit(code=1)
            normalized_targets.append(
                _normalize_model_target(
                    target=target, index=i, pipeline_dir=cfg.pipeline_dir
                )
            )
        return _dedupe_model_targets(normalized_targets)

    if has_single:
        return [_normalize_model_target(target=single, pipeline_dir=cfg.pipeline_dir)]

    typer.echo(
        "Missing model configuration.\n"
        "Define exactly one of:\n"
        "  [model_version]        — single target\n"
        "  [[model_versions]]     — multiple targets"
    )
    raise typer.Exit(code=1)


_THUMBNAIL_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})


def _parse_description(value, field: str) -> str | None:
    """Validate a description value. None or empty means "leave untouched".

    Raises:
        typer.Exit: If the value is not a string.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        typer.echo(f"❌ Invalid {field}: expected a string.")
        raise typer.Exit(code=1)
    return value or None


def _resolve_thumbnail_path(value, pipeline_dir: Path, field: str) -> Path | None:
    """Resolve a thumbnail path, relative to the pipeline directory.

    Returns None when the value is missing or empty.

    Raises:
        typer.Exit: If the file does not exist or is not a PNG / JPEG image.
    """
    if not value:
        return None
    if not isinstance(value, str):
        typer.echo(f"❌ Invalid {field}: expected a file path.")
        raise typer.Exit(code=1)
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = pipeline_dir / path
    if not path.is_file():
        typer.echo(f"❌ Thumbnail not found: {path} (from {field}).")
        raise typer.Exit(code=1)
    if path.suffix.lower() not in _THUMBNAIL_EXTENSIONS:
        typer.echo(
            f"❌ Invalid {field} '{path.name}': expected a .png, .jpg or .jpeg image."
        )
        raise typer.Exit(code=1)
    return path


def _set_model_version_thumbnail(mv: ModelVersion, path: Path) -> None:
    """Upload an image and set it as the model version thumbnail."""
    object_name = mv.connection.generate_model_version_object_name(
        path.name, ObjectDataType.MODEL_THUMB, mv.id
    )
    mv.connection.upload_file(object_name, path)
    mv.update(thumb_object_name=object_name)


def _parse_tags(value, field: str) -> list[str] | None:
    """Validate tags as a list of unique, non-empty tag names.

    Returns None when the value is missing, so the platform tags are left untouched.

    Raises:
        typer.Exit: If tags is not a list of non-empty strings.
    """
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(tag, str) and tag.strip() for tag in value
    ):
        typer.echo(
            f"❌ Invalid {field}: expected a list of non-empty strings, "
            'e.g. tags = ["yolov8", "detection"].'
        )
        raise typer.Exit(code=1)
    return list(dict.fromkeys(tag.strip() for tag in value))


_LABELS_EXAMPLE = (
    'e.g. labels = ["car", "person"] or labels = { "0" = "car", "1" = "person" }'
)


def _parse_labels(value, field: str) -> dict[str, str]:
    """Validate a model version labelmap and return it as {"<index>": "<name>"}.

    A list maps names to indexes from 0, in order; a table gives explicit indexes,
    which must still run from 0 to N-1 with no gap (class ids of the model output).

    Raises:
        typer.Exit: If the labelmap is empty, has an empty or duplicate name, an
            index that is not a non-negative integer, or indexes with a gap.
    """
    if isinstance(value, list):
        items = [(str(index), name) for index, name in enumerate(value)]
    elif isinstance(value, dict):
        items = list(value.items())
    else:
        typer.echo(
            f"❌ Invalid {field}: expected a list or a table, {_LABELS_EXAMPLE}."
        )
        raise typer.Exit(code=1)
    if not items:
        typer.echo(
            f"❌ Invalid {field}: the labelmap is empty. Remove the key to leave "
            "the platform labels untouched."
        )
        raise typer.Exit(code=1)

    labels: dict[str, str] = {}
    for index, name in items:
        if not (isinstance(index, str) and index.isascii() and index.isdigit()):
            typer.echo(
                f"❌ Invalid {field}: index '{index}' is not a non-negative integer, "
                f"{_LABELS_EXAMPLE}."
            )
            raise typer.Exit(code=1)
        if not (isinstance(name, str) and name.strip()):
            typer.echo(f"❌ Invalid {field}: label {index} must be a non-empty string.")
            raise typer.Exit(code=1)
        labels[str(int(index))] = name.strip()
    if len(labels) != len(items):
        typer.echo(f"❌ Invalid {field}: the same index is used twice.")
        raise typer.Exit(code=1)
    if len(set(labels.values())) != len(labels):
        typer.echo(f"❌ Invalid {field}: each label name must be unique.")
        raise typer.Exit(code=1)
    missing = sorted(set(range(len(labels))) - {int(index) for index in labels})
    if missing:
        typer.echo(
            f"❌ Invalid {field}: indexes must run from 0 to {len(labels) - 1} "
            f"with no gap (missing: {', '.join(map(str, missing))}), "
            f"{_LABELS_EXAMPLE}."
        )
        raise typer.Exit(code=1)
    return dict(sorted(labels.items(), key=lambda item: int(item[0])))


_TAGS_PAGE_SIZE = 100


def _list_organization_tags(client: Client, target: TagTarget) -> list[Tag]:
    """List every organization tag of a target type.

    The endpoint is paginated and the SDK only reads its first page.
    """
    tags: list[Tag] = []
    while True:
        page = client.connection.get(
            f"/api/organization/{client.id}/tags",
            params={
                "target_type": target.value,
                "limit": _TAGS_PAGE_SIZE,
                "offset": len(tags),
            },
        ).json()
        tags += [Tag(client.connection, item) for item in page["items"]]
        if not page["items"] or len(tags) >= page["count"]:
            return tags


def _get_or_create_tag(
    client: Client, name: str, cache: dict[str, Tag], target: TagTarget, create
) -> Tag:
    """Get the organization tag named exactly `name`, creating it with `create`.

    The find_*_tag methods of the SDK are not used: they match every tag whose name
    contains `name`, so "mask" fails when "mask-rcnn" and "mask2former" exist, and
    returns the wrong tag when only one of them does.
    """
    if not cache:
        for tag in _list_organization_tags(client, target):
            cache.setdefault(tag.name, tag)
    if name not in cache:
        cache[name] = create(name)
    return cache[name]


def _get_or_create_model_version_tag(
    client: Client, name: str, cache: dict[str, Tag]
) -> Tag:
    """Get an organization model version tag by its exact name, creating it if missing."""
    return _get_or_create_tag(
        client,
        name,
        cache,
        TagTarget.MODEL_VERSION,
        client.create_model_version_tag,
    )


_MODEL_KEYS = frozenset({"name", "description", "tags", "thumbnail"})

# Field of PATCH /api/model/{id} that holds the model image (checked against the
# request the web app sends). Not exposed by the SDK: Model.update only sends name
# and description.
_MODEL_THUMBNAIL_FIELD = "thumbnail_object_name"


def _parse_model_entry(entry, field: str, pipeline_dir: Path) -> tuple[str, dict]:
    """Validate one [[models]] entry. Returns (name, declared details).

    Raises:
        typer.Exit: On a malformed entry, an unknown key or a missing name.
    """
    if not isinstance(entry, dict):
        typer.echo(f"❌ Invalid {field} entry.")
        raise typer.Exit(code=1)
    unknown = sorted(set(entry) - _MODEL_KEYS)
    if unknown:
        typer.echo(
            f"❌ Unknown key(s) in {field}: {', '.join(unknown)}. "
            f"Allowed: {', '.join(sorted(_MODEL_KEYS))}."
        )
        raise typer.Exit(code=1)
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        typer.echo(f"❌ Missing {field}.name.")
        raise typer.Exit(code=1)
    details: dict = {}
    if "description" in entry:
        details["description"] = _parse_description(
            entry["description"], f"{field}.description"
        )
    if "tags" in entry:
        details["tags"] = _parse_tags(entry["tags"], f"{field}.tags")
    if "thumbnail" in entry:
        details["thumbnail"] = _resolve_thumbnail_path(
            entry["thumbnail"], pipeline_dir, f"{field}.thumbnail"
        )
    return name, details


def _parse_models(
    value, model_targets: list[dict], pipeline_dir: Path
) -> dict[str, dict]:
    """Validate [[models]]: details applied to models created by the deploy.

    Returns {model name: {"description": ..., "tags": [...], "thumbnail": Path}}
    with only the keys each entry declares. Every name must be the origin_name of a target.

    Raises:
        typer.Exit: On a malformed entry, an unknown or duplicate name.
    """
    if value is None:
        return {}
    if not isinstance(value, list):
        typer.echo(
            "❌ Invalid config: 'models' must be an array of tables (use [[models]])."
        )
        raise typer.Exit(code=1)

    origin_names = {target["origin_name"] for target in model_targets}
    settings: dict[str, dict] = {}
    for i, entry in enumerate(value):
        name, details = _parse_model_entry(entry, f"models[{i}]", pipeline_dir)
        if name in settings:
            typer.echo(f"❌ Duplicate [[models]] entry for '{name}'.")
            raise typer.Exit(code=1)
        if name not in origin_names:
            typer.echo(
                f"❌ models[{i}].name '{name}' matches no target origin_name "
                f"({', '.join(sorted(origin_names))})."
            )
            raise typer.Exit(code=1)
        settings[name] = details
    return settings


class ModelSetupError(RuntimeError):
    """A model was created by deploy, but its [[models]] details could not all be set."""


def _get_or_create_model(
    client: Client, name: str, settings: dict, tag_cache: dict[str, Tag]
) -> tuple[Model, bool]:
    """Return (model named `name`, whether it was created), creating it with `settings`.

    An existing model is returned as it is: its details are never modified.

    Raises:
        ModelSetupError: If the model was created but its tags or image could not be set.
    """
    try:
        return client.get_model(name=name), False
    except ResourceNotFoundError:
        pass
    model = client.create_model(name=name, description=settings.get("description"))
    try:
        _set_new_model_details(client, model, settings, tag_cache)
    except Exception as e:
        typer.echo(
            f"❌ Model '{name}' was created, but its [[models]] details could not all "
            f"be set: {e}\n"
            "   deploy never modifies an existing model: finish it in the web app, "
            "or delete it and deploy again.",
            err=True,
        )
        raise ModelSetupError(
            f"model '{name}' was created, but its [[models]] details could not "
            f"all be set: {e}"
        ) from e
    return model, True


def _set_new_model_details(
    client: Client, model: Model, settings: dict, tag_cache: dict[str, Tag]
) -> None:
    """Attach the [[models]] tags and image to a model this deploy just created."""
    tag_names = settings.get("tags")
    if tag_names:
        model.add_tags(
            [
                _get_or_create_tag(
                    client, tag, tag_cache, TagTarget.MODEL, client.create_model_tag
                )
                for tag in tag_names
            ]
        )
    thumbnail_path = settings.get("thumbnail")
    if thumbnail_path is not None:
        _set_model_thumbnail(model, thumbnail_path)


def _set_model_thumbnail(model: Model, path: Path) -> None:
    """Upload an image and set it as the model thumbnail, as the web app does."""
    connection = model.connection
    object_name = connection._generate_object_name(
        path.name, ObjectDataType.MODEL_THUMB, context={"model_id": model.id}
    )
    connection.upload_file(object_name, path)
    connection.patch(
        f"/api/model/{model.id}",
        data=orjson.dumps({_MODEL_THUMBNAIL_FIELD: object_name}),
    )


def _sync_model_version_tags(
    client: Client, mv: ModelVersion, tag_names: list[str], cache: dict[str, Tag]
) -> tuple[int, int]:
    """Make the version's tags exactly tag_names. Returns (added, removed) counts."""
    current = {tag.name: tag for tag in mv.get_tags()}
    to_add = [
        _get_or_create_model_version_tag(client, name, cache)
        for name in tag_names
        if name not in current
    ]
    to_remove = [tag for name, tag in current.items() if name not in tag_names]
    if to_add:
        mv.add_tags(to_add)
    if to_remove:
        mv.remove_tags(to_remove)
    return len(to_add), len(to_remove)


def _log_model_version_results(
    results: list[ModelVersionDeployResult], *, title: str
) -> None:
    """Print per-target deploy outcomes in a consistent key–value layout."""
    if not results:
        return
    typer.echo("")
    typer.echo(typer.style(title, bold=True))
    for target_label, status, details in results:
        level = "ok" if status in {"Created", "Updated", "Verified"} else "error"
        kv("Target", target_label, level=level)
        kv("Status", status, level=level)
        kv("Details", details, level=level)
        typer.echo("")


def _apply_version_settings(
    client: Client,
    mv: ModelVersion,
    *,
    thumbnail_path: Path | None,
    tags: list[str] | None,
    dataset_constraints: dict | None,
    tag_cache: dict[str, Tag],
) -> str:
    """Apply thumbnail, tags and dataset constraints (deploy phase).

    Each setting set to None is left untouched. Returns a note for the deploy results.
    """
    notes = ""
    if thumbnail_path is not None:
        _set_model_version_thumbnail(mv, thumbnail_path)
        notes += " — thumbnail"
    if tags is not None:
        added, removed = _sync_model_version_tags(client, mv, tags, tag_cache)
        notes += f" — tags +{added}/-{removed}"
    if dataset_constraints is not None:
        apply_dataset_constraints(mv, dataset_constraints)
        notes += (
            f" — {len(dataset_constraints['constraints_groups'])} "
            "dataset constraint group(s)"
        )
    return notes


def _ensure_model_versions_on_host(
    client: Client,
    model_targets: list[dict],
    default_parameters: dict,
    image_name: str | None = None,
    image_tag: str | None = None,
    dataset_constraints: dict | None = None,
    model_settings: dict[str, dict] | None = None,
    *,
    apply_deployment: bool = False,
) -> list[ModelVersionDeployResult]:
    """Ensure each configured model version exists and optionally deploy to it.

    Args:
        client: Authenticated Picsellia client.
        model_targets: List of normalized targets from config. A target's optional
            "description", "thumbnail" (Path), "tags" and "labels" are set on its version in
            the deploy phase only; a missing, None or empty value leaves the
            platform value untouched, except tags = [] which removes them all.
        default_parameters: Pipeline default hyperparameters (extracted once upstream).
        image_name: Docker image name to attach (deploy phase only).
        image_tag: Docker tag to attach (deploy phase only).
        dataset_constraints: Dataset version constraints payload to set on each
            version (deploy phase only). None leaves the platform value untouched.
        model_settings: Details ({"description", "tags", "thumbnail"}) of each model by name,
            applied only when this call creates the model (in either phase).
        apply_deployment: When False, only verify/create resources without updating
            existing versions. When True, push docker image + parameters to each target.

    Returns:
        One (target_label, status, details) tuple per configured target.
    """
    results: list[ModelVersionDeployResult] = []
    docker_flags = ["--gpus all", "--ipc host", "--name training"]
    base_parameters = default_parameters or {}
    tag_cache: dict[str, Tag] = {}
    model_tag_cache: dict[str, Tag] = {}
    model_settings = model_settings or {}

    warned_models: set[str] = set()

    for target in model_targets:
        target_label = f"{target['origin_name']}:{target['name']}"
        details = model_settings.get(target["origin_name"], {})
        try:
            model, created = _get_or_create_model(
                client, target["origin_name"], details, model_tag_cache
            )
            if details and not created and target["origin_name"] not in warned_models:
                warned_models.add(target["origin_name"])
                if not apply_deployment:
                    kv(
                        "Model",
                        f"{target['origin_name']} exists — [[models]] entry not "
                        "applied (you can remove it)",
                    )
            results.append(
                _ensure_target_version(
                    client,
                    model,
                    target,
                    base_parameters=base_parameters,
                    docker_flags=docker_flags,
                    image_name=image_name,
                    image_tag=image_tag,
                    dataset_constraints=dataset_constraints,
                    tag_cache=tag_cache,
                    apply_deployment=apply_deployment,
                )
            )
        except typer.Exit:
            raise
        except Exception as e:
            # Pre-check errors stop the deploy before the build; in the deploy
            # phase, report the failed target and go on with the others.
            if not apply_deployment:
                if isinstance(e, ModelSetupError):
                    raise typer.Exit(code=1) from e
                raise
            results.append((target_label, "Error", f"{type(e).__name__}: {e}"))

    return results


def _ensure_target_version(
    client: Client,
    model: Model,
    target: dict,
    *,
    base_parameters: dict,
    docker_flags: list[str],
    image_name: str | None,
    image_tag: str | None,
    dataset_constraints: dict | None,
    tag_cache: dict[str, Tag],
    apply_deployment: bool,
) -> ModelVersionDeployResult:
    """Ensure one target's model version exists and, in the deploy phase, update it."""
    target_label = f"{target['origin_name']}:{target['name']}"
    framework = Framework[target["framework"]]
    inference_type = InferenceType[target["inference_type"]]
    target_description = target.get("description")
    target_labels = target.get("labels")

    version_existed = True
    try:
        mv = model.get_version(version=target["name"])
    except ResourceNotFoundError:
        version_existed = False
        mv = model.create_version(
            name=target["name"],
            framework=framework,
            type=inference_type,
            docker_image_name=image_name if apply_deployment else None,
            docker_tag=image_tag if apply_deployment else None,
            docker_flags=docker_flags if apply_deployment else None,
            base_parameters=base_parameters,
            description=target_description if apply_deployment else None,
            labels=target_labels if apply_deployment else None,
        )

    if not apply_deployment:
        if version_existed:
            return (target_label, "Verified", "Model version already exists")
        return (
            target_label,
            "Created",
            "Model version created (docker will be set on deploy)",
        )

    docker_ref = (
        f"{image_name}:{image_tag}"
        if image_name and image_tag
        else (image_name or "not set")
    )
    if version_existed:
        # The SDK rejects some types on update (e.g. MASK) even when they do
        # not change, so only send framework/type when they actually differ.
        mv.update(
            name=target["name"],
            framework=framework if mv.framework != framework else None,
            type=inference_type if mv.type != inference_type else None,
            docker_image_name=image_name,
            docker_tag=image_tag,
            docker_flags=docker_flags,
            base_parameters=base_parameters,
            description=target_description,
            labels=target_labels,
        )

    notes = _apply_version_settings(
        client,
        mv,
        thumbnail_path=target.get("thumbnail"),
        tags=target.get("tags"),
        dataset_constraints=dataset_constraints,
        tag_cache=tag_cache,
    )
    if target_labels is not None:
        notes += f" — {len(target_labels)} labels"
    return (
        target_label,
        "Updated" if version_existed else "Created",
        f"{target['framework']}/{target['inference_type']} — {docker_ref}{notes}",
    )
