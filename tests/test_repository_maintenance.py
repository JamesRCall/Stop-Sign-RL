"""Guard the destructive boundary of the cache-only cleanup command."""
import pytest

from tools.cleanup_runs import cache_targets


@pytest.mark.parametrize('name', ['_runs', 'runs', 'data', 'weights', '.', '..',
    '../.pytest_cache', 'nested/.pytest_cache', '/tmp/.pytest_cache', 'artifacts'])
def test_research_and_outside_paths_are_refused(tmp_path, name):
    with pytest.raises(ValueError):
        cache_targets(tmp_path, [name])


def test_plan_is_validated_before_any_target_is_deleted(tmp_path):
    cache = tmp_path / '.pytest_cache'
    cache.mkdir()
    with pytest.raises(ValueError):
        cache_targets(tmp_path, ['.pytest_cache', '_runs'])
    assert cache.is_dir()


def test_only_existing_top_level_caches_are_returned(tmp_path):
    cache = tmp_path / '.pytest_tmp_example'
    cache.mkdir()
    (tmp_path / 'runs').mkdir()
    assert cache_targets(tmp_path, ['.pytest_tmp_example', '.pytest_cache']) == [cache]
    assert (tmp_path / 'runs').is_dir()


def test_symlink_target_is_refused(tmp_path):
    outside = tmp_path / 'important_results'
    outside.mkdir()
    link = tmp_path / '.pytest_cache'
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip('Creating symlinks requires privileges on this host')
    with pytest.raises(ValueError):
        cache_targets(tmp_path, ['.pytest_cache'])
    assert outside.is_dir()
