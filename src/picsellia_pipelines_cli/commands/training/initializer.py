from pathlib import Path

import toml
import typer
from picsellia import Client
from picsellia.exceptions import ResourceNotFoundError
from picsellia.types.enums import Framework, InferenceType

from picsellia_pipelines_cli.commands.training.templates.simple_template import (
    SimpleTrainingTemplate,
)
from picsellia_pipelines_cli.commands.training.templates.yolov8_template import (
    YOLOV8TrainingTemplate,
)
from picsellia_pipelines_cli.utils.env_utils import get_env_config
from picsellia_pipelines_cli.utils.initializer import handle_pipeline_name, init_client
from picsellia_pipelines_cli.utils.logging import bullet, hr, kv, section, step
from picsellia_pipelines_cli.utils.pipeline_config import PipelineConfig


def init_training(
    pipeline_name: str,
    template: str,
    output_dir: str | None = None,
    use_pyproject: bool | None = True,
    run_config_file: str | None = None,
):
    """Initialize and scaffold a training pipeline project.

    Steps performed:
        1. Validate environment and organization inputs.
        2. Create a new pipeline project directory from the chosen template.
        3. Prompt the user to reuse or create a new model version.
        4. Store model metadata (name, version, framework, inference type, IDs) in `config.toml`.
        5. Print next steps for editing, testing, and deploying the pipeline.

    Args:
        pipeline_name: Name of the new pipeline project.
        template: Template to scaffold (e.g., "ultralytics").
        output_dir: Directory where the pipeline will be created (default: current dir).
        use_pyproject: Whether to generate a `pyproject.toml` (default: True).

    Raises:
        typer.Exit: If required arguments are missing or invalid.
    """
    output_dir = output_dir or "."
    use_pyproject = True if use_pyproject is None else use_pyproject
    pipeline_name = handle_pipeline_name(pipeline_name=pipeline_name)

    # ── Environment ─────────────────────────────────────────────────────────
    section("🌍 Environment")
    env_config = get_env_config()
    kv("Host", env_config["host"])
    kv("Organization", env_config["organization_name"])

    client = init_client(env_config=env_config)

    # Template setup
    template_instance = get_template_instance(
        template_name=template,
        pipeline_name=pipeline_name,
        output_dir=output_dir,
        use_pyproject=use_pyproject,
    )

    section("Project setup")
    kv("Template", template)
    template_dir = template_instance.pipeline_dir
    bullet(f"Template scaffold generated at {template_dir}", accent=True)
    bullet("Key files:")
    typer.echo("  • steps.py")
    typer.echo("  • pipeline.toml")
    if use_pyproject:
        typer.echo("  • pyproject.toml")
    template_instance.write_all_files()
    template_instance.post_init_environment()
    bullet(f"Virtual environment: {template_dir}/.venv")
    bullet("Dependencies installed and locked")

    # Model setup
    section("Model")

    config = PipelineConfig(pipeline_name=pipeline_name)

    if run_config_file:
        # non-interactive path
        run_path = Path(run_config_file)
        if not run_path.is_file():
            typer.echo(
                typer.style(
                    f"❌ run config file not found: {run_config_file}",
                    fg=typer.colors.RED,
                )
            )
            raise typer.Exit(code=1)

        data = toml.load(str(run_path))

        model_id = data.get("input", {}).get("model_version", {}).get("id")
        if not model_id:
            typer.echo(
                typer.style(
                    "❌ run_config.toml is missing [input.model_version].id",
                    fg=typer.colors.RED,
                )
            )
            raise typer.Exit(code=1)

        # On met juste l’ID, pas besoin d’autres infos en CI
        config.config.setdefault("model_version", {})
        config.config["model_version"].update({"id": model_id})
        config.save()
        # save() rewrites the file without comments: add the deploy settings guide back.
        template_instance.append_config_toml_comments(config.config_path)

        kv("Mode", "run_config.toml (non-interactive)")
        kv("Model version id", model_id)
        hr()
        return

    # interactive path (local)
    model_name, model_version_name, model_url, framework, inference_type = (
        choose_or_create_model_version(
            client=client,
            default_parameters=_extract_default_parameters(config=config),
        )
    )
    kv("Name", model_name)
    kv("Version", model_version_name)
    kv("URL", model_url, color=typer.colors.BLUE)
    typer.echo("")
    bullet(
        "Upload a file named 'pretrained-weights' to this model version (required for training).",
        accent=True,
    )

    register_pipeline_metadata(
        config=config,
        model_version_name=model_version_name,
        origin_name=model_name,
        framework=framework,
        inference_type=inference_type,
    )
    # save() rewrites the file without comments: add the deploy settings guide back.
    template_instance.append_config_toml_comments(config.config_path)

    # Next steps
    section("Next steps")
    step(
        1,
        f"Open {typer.style(model_url, fg=typer.colors.BLUE)} and upload "
        + typer.style("'pretrained-weights'", bold=True)
        + " to this model version.",
    )
    step(
        2, "Edit training steps: " + typer.style(f"{template_dir}/steps.py", bold=True)
    )
    if use_pyproject:
        step(
            3,
            "Update dependencies in "
            + typer.style(f"{template_dir}/pyproject.toml", bold=True),
        )
        step(
            4,
            "Adjust pipeline config: "
            + typer.style(f"{template_dir}/config.toml", bold=True),
        )
        step(
            5,
            "Run locally: "
            + typer.style(
                f"pxl-pipeline test {pipeline_name}", fg=typer.colors.GREEN, bold=True
            ),
        )
        step(
            6,
            "Deploy: "
            + typer.style(
                f"pxl-pipeline deploy {pipeline_name}", fg=typer.colors.GREEN, bold=True
            ),
        )
    else:
        step(
            3,
            "Adjust pipeline config: "
            + typer.style(f"{template_dir}/config.toml", bold=True),
        )
        step(
            4,
            "Run locally: "
            + typer.style(
                f"pxl-pipeline test {pipeline_name}", fg=typer.colors.GREEN, bold=True
            ),
        )
        step(
            5,
            "Deploy: "
            + typer.style(
                f"pxl-pipeline deploy {pipeline_name}", fg=typer.colors.GREEN, bold=True
            ),
        )
    hr()


def get_template_instance(
    template_name: str, pipeline_name: str, output_dir: str, use_pyproject: bool = True
):
    """Return a training template instance based on the template name.

    Args:
        template_name: Name of the template (e.g., "ultralytics").
        pipeline_name: Name of the pipeline.
        output_dir: Output directory for the pipeline project.
        use_pyproject: Whether to use `pyproject.toml` for dependency management.

    Returns:
        A template instance.

    Raises:
        typer.Exit: If the template name is not recognized.
    """
    match template_name:
        case "yolov8":
            return YOLOV8TrainingTemplate(
                pipeline_name=pipeline_name,
                output_dir=output_dir,
                use_pyproject=use_pyproject,
            )
        case "simple":
            return SimpleTrainingTemplate(
                pipeline_name=pipeline_name,
                output_dir=output_dir,
                use_pyproject=use_pyproject,
            )
        case _:
            typer.echo(
                typer.style(
                    f"Unknown template '{template_name}'",
                    fg=typer.colors.RED,
                    bold=True,
                )
            )
            raise typer.Exit(code=1)


def _extract_default_parameters(config: PipelineConfig) -> dict:
    """Read the parameters the freshly scaffolded pipeline declares.

    The parameters class is imported from the pipeline directory, which needs
    the pipeline dependencies to be importable from the CLI. When they are not,
    the model version is created without base parameters and gets them on the
    first `pxl-pipeline deploy`.
    """
    try:
        return config.extract_default_parameters()
    except Exception as e:
        bullet(
            f"Could not read the pipeline parameters ({e}). "
            "The model version is created without base parameters; "
            "they will be set on the first deploy.",
            accent=True,
        )
        return {}


def choose_or_create_model_version(
    client: Client,
    default_parameters: dict | None = None,
) -> tuple[str, str, str, str, str]:
    """Prompt the user to select or create a model version.

    Args:
        client: Authenticated Picsellia client.
        default_parameters: Parameters declared by the pipeline, used as the
            base parameters of a newly created model version.

    Returns:
        Tuple containing:
            - model_name: Name of the Picsellia model
            - model_version_name: Version name
            - model_url: Web URL for the model version
            - framework: Framework name (e.g., "ONNX", "PYTORCH")
            - inference_type: Inference type (e.g., "OBJECT_DETECTION")
    """
    if typer.confirm("Reuse an existing model version?", default=False):
        is_public = typer.confirm("Is it a public model?", default=False)
        if is_public:
            model_name = typer.prompt("Public model name")
            model_version_name = typer.prompt("Model version name")

            try:
                model = client.get_public_model(name=model_name)
                mv = model.get_version(version=model_version_name)
            except ResourceNotFoundError as e:
                typer.echo(
                    typer.style(
                        f"❌ Could not find public model '{model_name}' with version '{model_version_name}'.",
                        fg=typer.colors.RED,
                    )
                )
                raise typer.Exit(code=1) from e
        else:
            model_version_id = typer.prompt("Private model version ID")
            mv = client.get_model_version_by_id(id=model_version_id)

        return (
            mv.origin_name,
            mv.name,
            f"{client.connexion.host}/{client.connexion.organization_id}/model/{mv.origin_id}/version/{mv.id}",
            mv.framework.name,
            mv.type.name,
        )

    # Create a new model version
    model_name = typer.prompt("Model name")
    model_version_name = typer.prompt("Version name", default="v1")

    framework_options = [f.name for f in Framework if f != Framework.NOT_CONFIGURED]
    inference_options = [
        i.name for i in InferenceType if i != InferenceType.NOT_CONFIGURED
    ]

    framework_input = typer.prompt(
        f"Select framework ({', '.join(framework_options)})", default="ONNX"
    ).upper()
    if framework_input not in framework_options:
        typer.echo(
            f"❌ Invalid framework '{framework_input}'. Must be one of {framework_options}."
        )
        raise typer.Exit(code=1)

    inference_type_input = typer.prompt(
        f"Select inference type ({', '.join(inference_options)})",
        default="OBJECT_DETECTION",
    ).upper()
    if inference_type_input not in inference_options:
        typer.echo(
            f"❌ Invalid inference type '{inference_type_input}'. Must be one of {inference_options}."
        )
        raise typer.Exit(code=1)

    # Ensure model exists
    try:
        model = client.get_model(name=model_name)
    except ResourceNotFoundError:
        model = client.create_model(name=model_name)

    # Ensure version does not exist yet
    try:
        _ = model.get_version(model_version_name)
        typer.echo(
            typer.style(
                f"Model version '{model_version_name}' already exists in '{model_name}'.",
                fg=typer.colors.RED,
            )
        )
        raise typer.Exit(code=1)
    except ResourceNotFoundError:
        pass

    mv = model.create_version(
        name=model_version_name,
        framework=Framework[framework_input],
        type=InferenceType[inference_type_input],
        base_parameters=default_parameters or {},
    )

    return (
        model.name,
        mv.name,
        f"{client.connexion.host}/{client.connexion.organization_id}/model/{model.id}/version/{mv.id}",
        framework_input,
        inference_type_input,
    )


def register_pipeline_metadata(
    config: PipelineConfig,
    model_version_name: str,
    origin_name: str,
    framework: str,
    inference_type: str,
):
    """Register model metadata in the pipeline configuration file.

    Saved under `[model_version]` in `config.toml`:

    ```toml
    [model_version]
    name = "v1"
    origin_name = "MyModel"
    framework = "ONNX"
    inference_type = "OBJECT_DETECTION"
    ```

    Args:
        config: Pipeline configuration object.
        model_version_name: Name of the model version.
        origin_name: Origin model name.
        framework: Framework string (validated against `Framework` enum).
        inference_type: Inference type string (validated against `InferenceType` enum).
    """
    try:
        _ = Framework[framework.upper()]
    except KeyError as e:
        typer.echo(
            f"❌ Invalid framework '{framework}'. Must be one of {[f.name for f in Framework]}."
        )
        raise typer.Exit(code=1) from e

    try:
        _ = InferenceType[inference_type.upper()]
    except KeyError as e:
        typer.echo(
            f"❌ Invalid inference type '{inference_type}'. Must be one of {[i.name for i in InferenceType]}."
        )
        raise typer.Exit(code=1) from e

    config.config.setdefault("model_version", {})
    config.config["model_version"].update(
        {
            "name": model_version_name,
            "origin_name": origin_name,
            "framework": framework.upper(),
            "inference_type": inference_type.upper(),
        }
    )
    config.save()


def _load_model_from_run_config(run_config_file: str) -> tuple[str, str]:
    data = toml.load(run_config_file)

    model_id = data.get("input", {}).get("model_version", {}).get("id")
    if not model_id:
        raise typer.Exit(
            typer.echo(
                typer.style(
                    "❌ run_config.toml is missing [input.model_version].id",
                    fg=typer.colors.RED,
                )
            )
            or 1
        )

    # auth est optionnel (si vous préférez rester sur env var / context)
    auth = data.get("auth", {})
    org = auth.get("organization_name")
    env = auth.get("env")
    return model_id, f"{org}|{env}"
