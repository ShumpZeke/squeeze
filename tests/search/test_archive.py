from squeeze.search.archive import ArchiveEntry, MapElitesArchive


def _entry(name: str, *, ratio: float, speed: float, fitness: float) -> ArchiveEntry:
    return ArchiveEntry(name, fitness, ratio, speed, {"name": name})


def test_map_elites_retains_tradeoffs_and_replaces_only_within_cell() -> None:
    archive = MapElitesArchive(compression_bucket_width=0.1, speed_bucket_width=5.0)

    assert archive.add(_entry("small", ratio=1.70, speed=100, fitness=1.0))
    assert archive.add(_entry("fast", ratio=1.45, speed=150, fitness=0.8))
    assert len(archive) == 2

    assert archive.add(_entry("small-better", ratio=1.74, speed=101, fitness=1.2))
    assert archive.add(_entry("small-worse", ratio=1.72, speed=102, fitness=0.5)) is False
    assert {entry.fingerprint for entry in archive.entries()} == {"small-better", "fast"}


def test_archive_round_trip_preserves_cells() -> None:
    archive = MapElitesArchive(compression_bucket_width=0.1, speed_bucket_width=5.0)
    archive.add(_entry("a", ratio=1.5, speed=100, fitness=0.5))
    archive.add(_entry("b", ratio=1.8, speed=130, fitness=0.7))

    restored = MapElitesArchive.from_dict(archive.to_dict())

    assert restored.to_dict() == archive.to_dict()
