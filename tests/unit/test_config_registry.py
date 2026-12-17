import pytest

from faceguard.core import ConfigError, Registry, UnknownStageError, load_pipeline_config
from faceguard.core.config import parse_pipeline_config


def ok(stages):
    return {"version": 1, "stages": stages}


def test_use_defaults_to_name_and_params_to_empty():
    spec = parse_pipeline_config(ok([{"name": "liveness"}])).stages[0]
    assert (spec.use, spec.enabled, dict(spec.params)) == ("liveness", True, {})


@pytest.mark.parametrize(
    "raw, message",
    [
        ([], "mapping"),
        ({"version": 2, "stages": [{"name": "a"}]}, "version"),
        ({"version": 1}, "non-empty list"),
        ({"version": 1, "stages": []}, "non-empty list"),
        ({"version": 1, "stages": ["a"]}, "must be a mapping"),
        ({"version": 1, "stages": [{"nmae": "a"}]}, "unknown key"),
        ({"version": 1, "stages": [{"name": ""}]}, "non-empty string"),
        ({"version": 1, "stages": [{"name": "a"}, {"name": "a"}]}, "duplicate"),
        ({"version": 1, "stages": [{"name": "a", "enabled": "yes"}]}, "true or false"),
        ({"version": 1, "stages": [{"name": "a", "params": 3}]}, "'params' must be a mapping"),
        ({"version": 1, "extra": 1, "stages": [{"name": "a"}]}, "unknown key"),
    ],
)
def test_invalid_configs_give_a_clear_error(raw, message):
    with pytest.raises(ConfigError, match=message):
        parse_pipeline_config(raw)


def test_bad_yaml_text_is_a_config_error(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text("version: [1,", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_pipeline_config(path)


def test_registry_rejects_duplicates_and_names_unknown_types():
    registry = Registry()
    registry.register("a")(lambda name, params: None)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("a")(lambda name, params: None)
    with pytest.raises(UnknownStageError, match="registered: a"):
        registry.build("zzz", "z", {})
