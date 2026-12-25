"""Check that the shared configuration loads correctly."""

from src.config import PROJECT_ROOT, load_config


def test_seed_is_an_integer():
    assert isinstance(load_config()["seed"], int)


def test_paths_are_inside_the_project():
    for path in load_config()["paths"].values():
        assert path.is_absolute()
        assert path.is_relative_to(PROJECT_ROOT)
