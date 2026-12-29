"""Unit tests for the training deployer (no network: the Picsellia client is mocked)."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call
from uuid import uuid4

import pytest
import typer
from picsellia.exceptions import ResourceNotFoundError
from picsellia.sdk.connection import Connection
from picsellia.types.enums import Framework, InferenceType, ObjectDataType

from picsellia_pipelines_cli.commands.training.deployer import (
    _ensure_model_versions_on_host,
    _get_model_targets,
    _parse_labels,
    _parse_models,
    _parse_tags,
    _report_deploy_outcome,
    _resolve_thumbnail_path,
)

TARGET = {
    "origin_name": "MyModel",
    "name": "v1",
    "framework": "ONNX",
    "inference_type": "OBJECT_DETECTION",
}
DESCRIPTION = "# My pipeline\n\nRequirements, parameters, outputs..."


def _make_client(*, version_exists: bool, model_exists: bool = True):
    """Fake client whose get_model / get_version raise ResourceNotFoundError when missing."""
    mv = MagicMock(name="model_version")
    mv.framework = Framework.ONNX
    mv.type = InferenceType.OBJECT_DETECTION
    mv.id = "mv-id"
    mv.connection.generate_model_version_object_name.return_value = "obj/thumb.png"

    model = MagicMock(name="model")
    if version_exists:
        model.get_version.return_value = mv
    else:
        model.get_version.side_effect = ResourceNotFoundError("missing")
    model.create_version.return_value = mv

    client = MagicMock(name="client")
    if model_exists:
        client.get_model.return_value = model
    else:
        client.get_model.side_effect = ResourceNotFoundError("missing")
    client.create_model.return_value = model
    return client, model, mv


def _run(client, *, apply_deployment, targets=None, model_settings=None, **settings):
    """Deploy to `targets`, or to TARGET declaring `settings` (description, thumbnail, tags)."""
    if targets is None:
        targets = ({**TARGET, **settings},)
    return _ensure_model_versions_on_host(
        client=client,
        model_targets=list(targets),
        default_parameters={"epochs": 3},
        image_name="registry/image" if apply_deployment else None,
        image_tag="1.0.0" if apply_deployment else None,
        model_settings=model_settings,
        apply_deployment=apply_deployment,
    )


def test_precheck_creates_missing_version_without_description():
    client, model, mv = _make_client(version_exists=False)

    results = _run(client, description=DESCRIPTION, apply_deployment=False)

    model.create_version.assert_called_once()
    assert model.create_version.call_args.kwargs["description"] is None
    mv.update.assert_not_called()
    assert results[0][1] == "Created"


def test_precheck_existing_version_writes_nothing():
    client, model, mv = _make_client(version_exists=True)

    results = _run(client, description=DESCRIPTION, apply_deployment=False)

    model.create_version.assert_not_called()
    mv.update.assert_not_called()
    assert results[0][1] == "Verified"


def test_deploy_missing_version_creates_it_with_description():
    client, model, mv = _make_client(version_exists=False)

    results = _run(client, description=DESCRIPTION, apply_deployment=True)

    model.create_version.assert_called_once()
    assert model.create_version.call_args.kwargs["description"] == DESCRIPTION
    mv.update.assert_not_called()
    assert results[0][1] == "Created"


def test_deploy_existing_version_updates_description():
    client, model, mv = _make_client(version_exists=True)

    results = _run(client, description=DESCRIPTION, apply_deployment=True)

    model.create_version.assert_not_called()
    mv.update.assert_called_once()
    kwargs = mv.update.call_args.kwargs
    assert kwargs["description"] == DESCRIPTION
    # Unchanged framework / type are still not sent (SDK rejects e.g. MASK on update).
    assert kwargs["framework"] is None
    assert kwargs["type"] is None
    assert kwargs["docker_image_name"] == "registry/image"
    assert kwargs["docker_tag"] == "1.0.0"
    assert results[0][1] == "Updated"


def test_deploy_existing_version_missing_description_is_not_wiped():
    client, _model, mv = _make_client(version_exists=True)

    _run(client, description=None, apply_deployment=True)

    assert mv.update.call_args.kwargs["description"] is None


def test_deploy_missing_version_without_description_sends_none():
    client, model, _mv = _make_client(version_exists=False)

    _run(client, description=None, apply_deployment=True)

    assert model.create_version.call_args.kwargs["description"] is None


def test_empty_target_description_is_read_as_missing(tmp_path):
    # "" must never reach the SDK: ModelVersion.update would send it and wipe the text.
    cfg = _pipeline_cfg(tmp_path, {"model_version": {**TARGET, "description": ""}})

    (target,) = _get_model_targets(cfg)

    assert target.get("description") is None


# ── Thumbnail ────────────────────────────────────────────────────────────────

THUMBNAIL = Path("/pipeline/thumbnail.png")


def _assert_thumbnail_set(mv):
    mv.connection.generate_model_version_object_name.assert_called_once_with(
        "thumbnail.png", ObjectDataType.MODEL_THUMB, "mv-id"
    )
    mv.connection.upload_file.assert_called_once_with("obj/thumb.png", THUMBNAIL)
    assert mv.update.call_args_list[-1] == call(thumb_object_name="obj/thumb.png")


def test_deploy_existing_version_uploads_thumbnail():
    client, _model, mv = _make_client(version_exists=True)

    results = _run(client, apply_deployment=True, thumbnail=THUMBNAIL)

    _assert_thumbnail_set(mv)
    assert mv.update.call_count == 2  # deploy update, then thumbnail
    assert "thumbnail" in results[0][2]


def test_deploy_missing_version_uploads_thumbnail_after_create():
    client, model, mv = _make_client(version_exists=False)

    _run(client, apply_deployment=True, thumbnail=THUMBNAIL)

    model.create_version.assert_called_once()
    _assert_thumbnail_set(mv)
    assert mv.update.call_count == 1


@pytest.mark.parametrize("version_exists", [True, False])
def test_precheck_never_uploads_thumbnail(version_exists):
    client, _model, mv = _make_client(version_exists=version_exists)

    _run(client, apply_deployment=False, thumbnail=THUMBNAIL)

    mv.connection.upload_file.assert_not_called()
    mv.update.assert_not_called()


def test_deploy_without_thumbnail_leaves_image_untouched():
    client, _model, mv = _make_client(version_exists=True)

    _run(client, apply_deployment=True, thumbnail=None)

    mv.connection.upload_file.assert_not_called()
    assert "thumb_object_name" not in mv.update.call_args.kwargs


@pytest.mark.parametrize("value", [None, ""])
def test_resolve_thumbnail_not_declared(tmp_path, value):
    assert _resolve_thumbnail_path(value, tmp_path, "thumbnail") is None


def test_resolve_thumbnail_relative_to_pipeline_dir(tmp_path):
    image = tmp_path / "assets" / "thumb.PNG"
    image.parent.mkdir()
    image.write_bytes(b"png")

    assert _resolve_thumbnail_path("assets/thumb.PNG", tmp_path, "thumbnail") == image


def test_resolve_thumbnail_missing_file_fails(tmp_path):
    with pytest.raises(typer.Exit):
        _resolve_thumbnail_path("missing.png", tmp_path, "thumbnail")


def test_resolve_thumbnail_rejects_non_image(tmp_path):
    (tmp_path / "thumb.gif").write_bytes(b"gif")

    with pytest.raises(typer.Exit):
        _resolve_thumbnail_path("thumb.gif", tmp_path, "thumbnail")


# ── Tags ─────────────────────────────────────────────────────────────────────


def _tag(name):
    tag = MagicMock(name=f"tag:{name}")
    tag.name = name
    return tag


def _set_organization_tags(client, target_type, names):
    """Serve `names` like the paginated tag endpoint does."""
    items = [
        {"id": str(uuid4()), "name": name, "target_type": target_type} for name in names
    ]

    def get(path, params):
        assert path == f"/api/organization/{client.id}/tags"
        assert params["target_type"] == target_type
        page = items[params["offset"] : params["offset"] + params["limit"]]
        return MagicMock(json=lambda: {"items": page, "count": len(items)})

    client.connection = MagicMock(spec=Connection)
    client.connection.get.side_effect = get


def _client_with_tags(current, known):
    """Version tagged with `current`; `known` tags exist in the organization."""
    client, model, mv = _make_client(version_exists=True)
    mv.get_tags.return_value = [_tag(name) for name in current]
    _set_organization_tags(client, "MODEL_VERSION", known)
    client.create_model_version_tag.side_effect = _tag
    return client, model, mv


def _names(mock_call):
    return [tag.name for tag in mock_call.args[0]]


def test_deploy_tags_sync_adds_missing_and_removes_extra():
    client, _model, mv = _client_with_tags(current=["keep", "old"], known=["new"])

    results = _run(client, apply_deployment=True, tags=["keep", "new"])

    assert _names(mv.add_tags.call_args) == ["new"]
    assert _names(mv.remove_tags.call_args) == ["old"]
    client.create_model_version_tag.assert_not_called()
    assert "tags +1/-1" in results[0][2]


def test_deploy_tags_creates_unknown_organization_tag():
    client, _model, mv = _client_with_tags(current=[], known=[])

    _run(client, apply_deployment=True, tags=["brand-new"])

    client.create_model_version_tag.assert_called_once_with("brand-new")
    assert _names(mv.add_tags.call_args) == ["brand-new"]
    mv.remove_tags.assert_not_called()


def test_deploy_empty_tags_removes_all():
    client, _model, mv = _client_with_tags(current=["a", "b"], known=[])

    _run(client, apply_deployment=True, tags=[])

    mv.add_tags.assert_not_called()
    assert _names(mv.remove_tags.call_args) == ["a", "b"]


def test_deploy_tags_already_in_sync_changes_nothing():
    client, _model, mv = _client_with_tags(current=["a"], known=["a"])

    _run(client, apply_deployment=True, tags=["a"])

    mv.add_tags.assert_not_called()
    mv.remove_tags.assert_not_called()


def test_deploy_without_tags_leaves_them_untouched():
    client, _model, mv = _client_with_tags(current=["a"], known=[])

    _run(client, apply_deployment=True, tags=None)

    mv.get_tags.assert_not_called()
    mv.add_tags.assert_not_called()
    mv.remove_tags.assert_not_called()


def test_precheck_never_touches_tags():
    client, _model, mv = _client_with_tags(current=["a"], known=[])

    _run(client, apply_deployment=False, tags=["b"])

    mv.get_tags.assert_not_called()
    client.connection.get.assert_not_called()


def test_deploy_tags_are_resolved_once_for_several_targets():
    client, _model, _mv = _client_with_tags(current=[], known=["shared"])
    first = {**TARGET, "tags": ["shared"]}
    second = {**TARGET, "name": "v2", "tags": ["shared"]}

    _run(client, apply_deployment=True, targets=(first, second))

    client.connection.get.assert_called_once()


@pytest.mark.parametrize(
    "known",
    [["mask-rcnn", "mask2former"], ["mask-rcnn"], ["Mask"]],
    ids=["several-tags-contain-it", "one-tag-contains-it", "other-case"],
)
def test_deploy_tags_only_match_the_exact_name(known):
    client, _model, mv = _client_with_tags(current=[], known=known)

    _run(client, apply_deployment=True, tags=["mask"])

    client.create_model_version_tag.assert_called_once_with("mask")
    assert _names(mv.add_tags.call_args) == ["mask"]


def test_deploy_tags_reuses_the_exact_tag_among_similar_ones():
    client, _model, mv = _client_with_tags(
        current=[], known=["instance-segmentation", "segmentation"]
    )

    _run(client, apply_deployment=True, tags=["segmentation"])

    client.create_model_version_tag.assert_not_called()
    assert _names(mv.add_tags.call_args) == ["segmentation"]


def test_deploy_tags_finds_a_tag_after_the_first_page():
    known = [f"tag-{i}" for i in range(250)]
    client, _model, mv = _client_with_tags(current=[], known=known)

    _run(client, apply_deployment=True, tags=["tag-249"])

    client.create_model_version_tag.assert_not_called()
    assert _names(mv.add_tags.call_args) == ["tag-249"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ([], []),
        ([" yolov8 ", "detection", "yolov8"], ["yolov8", "detection"]),
    ],
)
def test_parse_tags(value, expected):
    assert _parse_tags(value, "tags") == expected


@pytest.mark.parametrize("value", ["yolov8", ["ok", 3], ["ok", "  "]])
def test_parse_tags_rejects_invalid_values(value):
    with pytest.raises(typer.Exit):
        _parse_tags(value, "tags")


# ── Per-target settings ──────────────────────────────────────────────────────


def _pipeline_cfg(tmp_path, config):
    return SimpleNamespace(pipeline_dir=tmp_path, config=config)


def test_targets_read_own_settings(tmp_path):
    (tmp_path / "v1.png").write_bytes(b"png")
    cfg = _pipeline_cfg(
        tmp_path,
        {
            "model_versions": [
                {
                    **TARGET,
                    "description": "Only v1",
                    "thumbnail": "v1.png",
                    "tags": ["prod", "prod"],
                },
                {**TARGET, "name": "v2"},
            ]
        },
    )

    v1, v2 = _get_model_targets(cfg)

    assert v1["description"] == "Only v1"
    assert v1["thumbnail"] == tmp_path / "v1.png"
    assert v1["tags"] == ["prod"]
    assert not {"description", "thumbnail", "tags"} & v2.keys()


def test_single_target_reads_own_settings(tmp_path):
    cfg = _pipeline_cfg(tmp_path, {"model_version": {**TARGET, "tags": []}})

    (target,) = _get_model_targets(cfg)

    assert target["tags"] == []


@pytest.mark.parametrize(
    "bad",
    [{"tags": "prod"}, {"thumbnail": "missing.png"}, {"description": 3}],
)
def test_targets_reject_invalid_own_settings(tmp_path, bad):
    cfg = _pipeline_cfg(tmp_path, {"model_versions": [{**TARGET, **bad}]})

    with pytest.raises(typer.Exit):
        _get_model_targets(cfg)


def test_model_version_with_only_settings_needs_origin_and_name(tmp_path):
    cfg = _pipeline_cfg(tmp_path, {"model_version": {"tags": ["prod"]}})

    with pytest.raises(typer.Exit):
        _get_model_targets(cfg)


def test_settings_only_apply_to_the_target_declaring_them():
    client, model, _mv = _client_with_tags(current=["a"], known=["own"])
    v1_mv, v2_mv = MagicMock(name="v1"), MagicMock(name="v2")
    for mv in (v1_mv, v2_mv):
        mv.framework, mv.type = Framework.ONNX, InferenceType.OBJECT_DETECTION
        mv.get_tags.return_value = [_tag("a")]
    model.get_version.side_effect = lambda version: {"v1": v1_mv, "v2": v2_mv}[version]
    v1 = {**TARGET, "description": "Own", "thumbnail": THUMBNAIL, "tags": ["own"]}
    v2 = {**TARGET, "name": "v2"}

    _run(client, apply_deployment=True, targets=(v1, v2))

    assert v1_mv.update.call_args_list[0].kwargs["description"] == "Own"
    v1_mv.connection.upload_file.assert_called_once()
    assert _names(v1_mv.add_tags.call_args) == ["own"]
    assert v2_mv.update.call_args.kwargs["description"] is None
    v2_mv.connection.upload_file.assert_not_called()
    v2_mv.get_tags.assert_not_called()


# ── [[models]] ───────────────────────────────────────────────────────────────

MODEL_DETAILS = {"MyModel": {"description": "All detectors", "tags": ["yolo", "known"]}}


def _client_creating_model(known_model_tags=()):
    client, model, mv = _make_client(version_exists=False, model_exists=False)
    _set_organization_tags(client, "MODEL", known_model_tags)
    client.create_model_tag.side_effect = _tag
    return client, model, mv


@pytest.mark.parametrize("apply_deployment", [False, True])
def test_missing_model_is_created_with_its_details(apply_deployment):
    client, model, _mv = _client_creating_model(known_model_tags=["known"])

    _run(client, apply_deployment=apply_deployment, model_settings=MODEL_DETAILS)

    client.create_model.assert_called_once_with(
        name="MyModel", description="All detectors"
    )
    client.create_model_tag.assert_called_once_with("yolo")
    assert _names(model.add_tags.call_args) == ["yolo", "known"]


def test_missing_model_without_details_is_created_with_its_name_only():
    client, model, _mv = _client_creating_model()

    _run(client, apply_deployment=False)

    client.create_model.assert_called_once_with(name="MyModel", description=None)
    model.add_tags.assert_not_called()


def test_missing_model_with_empty_tags_gets_no_tags():
    client, model, _mv = _client_creating_model()

    _run(client, apply_deployment=False, model_settings={"MyModel": {"tags": []}})

    model.add_tags.assert_not_called()


def test_existing_model_is_never_modified():
    client, model, _mv = _make_client(version_exists=True)

    _run(client, apply_deployment=True, model_settings=MODEL_DETAILS)

    client.create_model.assert_not_called()
    model.update.assert_not_called()
    model.add_tags.assert_not_called()
    client.connection.get.assert_not_called()


TARGETS = [TARGET, {**TARGET, "origin_name": "Other"}]


def test_parse_models(tmp_path):
    value = [
        {"name": "MyModel", "description": "All detectors", "tags": ["a", "a "]},
        {"name": "Other"},
    ]

    assert _parse_models(value, TARGETS, tmp_path) == {
        "MyModel": {"description": "All detectors", "tags": ["a"]},
        "Other": {},
    }


def test_parse_models_absent(tmp_path):
    assert _parse_models(None, TARGETS, tmp_path) == {}


@pytest.mark.parametrize(
    "value",
    [
        {"name": "MyModel"},  # [models] table instead of [[models]]
        [{"description": "no name"}],
        [{"name": "MyModel"}, {"name": "MyModel"}],
        [{"name": "Typo"}],
        [{"name": "MyModel", "private": True}],
        [{"name": "MyModel", "tags": "yolo"}],
        [{"name": "MyModel", "description": 3}],
        [{"name": "MyModel", "thumbnail": "missing.png"}],
        ["MyModel"],
    ],
)
def test_parse_models_rejects_invalid_config(tmp_path, value):
    with pytest.raises(typer.Exit):
        _parse_models(value, TARGETS, tmp_path)


# ── Model thumbnail ──────────────────────────────────────────────────────────

MODEL_IMAGE = Path("/pipeline/model.png")


def test_parse_models_resolves_thumbnail(tmp_path):
    (tmp_path / "model.png").write_bytes(b"png")
    value = [{"name": "MyModel", "thumbnail": "model.png"}]

    assert _parse_models(value, TARGETS, tmp_path) == {
        "MyModel": {"thumbnail": tmp_path / "model.png"}
    }


def test_missing_model_is_created_with_its_thumbnail():
    client, model, _mv = _client_creating_model()
    model.id = "model-id"
    connection = model.connection
    connection._generate_object_name.return_value = "obj/model.png"

    _run(
        client,
        apply_deployment=False,
        model_settings={"MyModel": {"thumbnail": MODEL_IMAGE}},
    )

    connection._generate_object_name.assert_called_once_with(
        "model.png", ObjectDataType.MODEL_THUMB, context={"model_id": "model-id"}
    )
    connection.upload_file.assert_called_once_with("obj/model.png", MODEL_IMAGE)
    connection.patch.assert_called_once()
    url = connection.patch.call_args.args[0]
    payload = json.loads(connection.patch.call_args.kwargs["data"])
    assert url == "/api/model/model-id"
    assert payload == {"thumbnail_object_name": "obj/model.png"}


def test_existing_model_thumbnail_is_never_changed():
    client, model, _mv = _make_client(version_exists=True)

    _run(
        client,
        apply_deployment=True,
        model_settings={"MyModel": {"thumbnail": MODEL_IMAGE}},
    )

    model.connection._generate_object_name.assert_not_called()
    model.connection.upload_file.assert_not_called()
    model.connection.patch.assert_not_called()


# ── Labels ───────────────────────────────────────────────────────────────────

LABELS = {"0": "car", "1": "person"}


def test_precheck_creates_missing_version_without_labels():
    client, model, _mv = _make_client(version_exists=False)

    _run(client, labels=LABELS, apply_deployment=False)

    assert model.create_version.call_args.kwargs["labels"] is None


def test_deploy_missing_version_creates_it_with_labels():
    client, model, mv = _make_client(version_exists=False)

    results = _run(client, labels=LABELS, apply_deployment=True)

    assert model.create_version.call_args.kwargs["labels"] == LABELS
    mv.update.assert_not_called()
    assert "2 labels" in results[0][2]


def test_deploy_existing_version_updates_labels():
    client, _model, mv = _make_client(version_exists=True)

    results = _run(client, labels=LABELS, apply_deployment=True)

    assert mv.update.call_args.kwargs["labels"] == LABELS
    assert "2 labels" in results[0][2]


def test_deploy_without_labels_leaves_them_untouched():
    client, _model, mv = _make_client(version_exists=True)

    results = _run(client, apply_deployment=True)

    assert mv.update.call_args.kwargs["labels"] is None
    assert "labels" not in results[0][2]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (["car", " person "], {"0": "car", "1": "person"}),
        ({"1": "dog", "0": "cat"}, {"0": "cat", "1": "dog"}),
        ({"00": "cat"}, {"0": "cat"}),
    ],
)
def test_parse_labels(value, expected):
    assert _parse_labels(value, "model_version.labels") == expected


@pytest.mark.parametrize(
    "value",
    [
        [],
        {},
        "car",
        ["car", ""],
        ["car", 3],
        ["car", "car"],
        {"-1": "car"},
        {"a": "car"},
        {"0": "car", "00": "dog"},
        {"²": "car"},
        {"٣": "car"},
        {"0": "car", "2": "dog"},
        {"1": "car", "2": "dog"},
        {"1": "car"},
    ],
)
def test_parse_labels_rejects_invalid_values(value):
    with pytest.raises(typer.Exit):
        _parse_labels(value, "model_version.labels")


def test_targets_read_own_labels(tmp_path):
    cfg = _pipeline_cfg(
        tmp_path,
        {
            "model_versions": [
                {**TARGET, "labels": ["car", "person"]},
                {**TARGET, "name": "v2"},
            ]
        },
    )

    v1, v2 = _get_model_targets(cfg)

    assert v1["labels"] == LABELS
    assert "labels" not in v2


# ── Review fixes: duplicates, existing models, per-target errors ─────────────


def test_identical_duplicate_targets_are_merged(tmp_path):
    cfg = _pipeline_cfg(tmp_path, {"model_versions": [TARGET, dict(TARGET)]})

    assert len(_get_model_targets(cfg)) == 1


def test_duplicate_targets_with_different_values_are_rejected(tmp_path):
    cfg = _pipeline_cfg(
        tmp_path,
        {"model_versions": [{**TARGET, "tags": ["a"]}, {**TARGET, "tags": ["b"]}]},
    )

    with pytest.raises(typer.Exit):
        _get_model_targets(cfg)


def test_precheck_notes_once_when_existing_model_ignores_its_entry(capsys):
    client, _model, _mv = _make_client(version_exists=True)
    targets = (TARGET, {**TARGET, "name": "v2"})

    _run(client, apply_deployment=False, targets=targets, model_settings=MODEL_DETAILS)

    assert capsys.readouterr().out.count("entry not applied") == 1


def test_deploy_phase_does_not_repeat_the_ignored_entry_note(capsys):
    client, _model, _mv = _make_client(version_exists=True)

    _run(client, apply_deployment=True, model_settings=MODEL_DETAILS)

    assert "entry not applied" not in capsys.readouterr().out


def test_no_note_for_existing_model_without_entry(capsys):
    client, _model, _mv = _make_client(version_exists=True)

    _run(client, apply_deployment=False)

    assert "entry not applied" not in capsys.readouterr().out


def test_created_model_with_failing_details_stops_with_a_clear_error(capsys):
    client, model, _mv = _client_creating_model()
    model.add_tags.side_effect = RuntimeError("tag API down")

    with pytest.raises(typer.Exit):
        _run(client, apply_deployment=False, model_settings=MODEL_DETAILS)

    err = capsys.readouterr().err
    assert "was created, but its [[models]] details" in err
    assert "tag API down" in err


def test_deploy_phase_model_setup_failure_is_a_per_target_error(capsys):
    client, model, _mv = _client_creating_model()
    # Missing at deploy time, created by the first target, then found by the second.
    client.get_model.side_effect = [ResourceNotFoundError("missing"), model]
    model.add_tags.side_effect = RuntimeError("tag API down")

    results = _run(
        client,
        apply_deployment=True,
        targets=(TARGET, {**TARGET, "name": "v2"}),
        model_settings=MODEL_DETAILS,
    )

    assert [status for _label, status, _details in results] == ["Error", "Created"]
    assert "ModelSetupError" in results[0][2]
    assert "tag API down" in results[0][2]
    assert "was created, but its [[models]] details" in capsys.readouterr().err


def test_deploy_failure_is_reported_per_target():
    client, model, _mv = _make_client(version_exists=True)
    ok_mv, failing_mv = MagicMock(name="v1"), MagicMock(name="v2")
    for mv in (ok_mv, failing_mv):
        mv.framework, mv.type = Framework.ONNX, InferenceType.OBJECT_DETECTION
    failing_mv.update.side_effect = RuntimeError("boom")
    model.get_version.side_effect = lambda version: {"v1": ok_mv, "v2": failing_mv}[
        version
    ]

    results = _run(
        client, apply_deployment=True, targets=(TARGET, {**TARGET, "name": "v2"})
    )

    assert [status for _label, status, _details in results] == ["Updated", "Error"]
    assert "boom" in results[1][2]


def test_precheck_failure_stops_the_deploy():
    client, model, _mv = _make_client(version_exists=True)
    model.get_version.side_effect = RuntimeError("boom")

    with pytest.raises(RuntimeError):
        _run(client, apply_deployment=False)


def test_deploy_outcome_exits_non_zero_when_a_target_failed():
    results = [("M:v1", "Updated", "ok"), ("M:v2", "Error", "boom")]

    with pytest.raises(typer.Exit) as exc_info:
        _report_deploy_outcome("p", results)

    assert exc_info.value.exit_code == 1


def test_deploy_outcome_succeeds_when_all_targets_deployed(capsys):
    _report_deploy_outcome("p", [("M:v1", "Updated", "ok")])

    assert "deployed to 1 model version(s)" in capsys.readouterr().out
