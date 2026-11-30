"""Frames whose pixels stay in a file: add_frame_reference."""
import json
import sqlite3

import pytest

from didascalie import DidascalieProject, FrameSource, ProjectConfig


@pytest.fixture
def project(tmp_path):
    config = ProjectConfig(name="refs", input_folder=str(tmp_path / "images"))
    with DidascalieProject.create(tmp_path / "refs.dida", config=config) as p:
        yield p


def test_an_image_is_referenced_without_being_opened(project):
    seq = project.add_sequence("s")
    frame_id = project.add_frame_reference(seq, "a/missing.tif", 80, 64)
    frame = project.get_frame(frame_id)
    assert (frame.relative_path, frame.width, frame.height) == ("a/missing.tif", 80, 64)
    row = project._conn.execute(
        "SELECT embedded_data, content_hash FROM frames WHERE id = ?", (frame_id,)
    ).fetchone()
    assert tuple(row) == (None, None)
    assert project.get_frame_source(frame_id) is None
    # Indices follow on.
    second = project.add_frame_reference(seq, "a/b.png", 80, 64)
    assert project.get_frame(second).frame_index == 1


def test_a_microscopy_plane_is_named_as_the_application_names_it(project):
    seq = project.add_sequence("plate")
    source = FrameSource(source_path="run/plate.czi", series=1, t=2, z=None, channels=[0, 2],
                         physical_size_x=0.13, physical_size_y=0.13)
    frame_id = project.add_frame_reference(seq, None, 100, 50, source=source)
    assert project.get_frame(frame_id).relative_path == "run/plate.czi#s1/t2/zmax"
    stored = project.get_frame_source(frame_id)
    assert stored == FrameSource(frame_id=frame_id, source_path="run/plate.czi", series=1,
                                 level=0, t=2, z=None, channels=[0, 2],
                                 physical_size_x=0.13, physical_size_y=0.13)
    with pytest.raises(ValueError, match="only the application can decode"):
        project.get_frame_image(frame_id, input_folder="/anywhere")


def test_a_microscopy_file_needs_its_plane(project):
    seq = project.add_sequence("s")
    with pytest.raises(ValueError, match="give `source`"):
        project.add_frame_reference(seq, "run/plate.nd2", 10, 10)
    with pytest.raises(ValueError, match="needs a path"):
        project.add_frame_reference(seq, None, 10, 10)


def test_the_table_is_created_inside_a_bulk_block(project, tmp_path):
    seq = project.add_sequence("s")
    with pytest.raises(RuntimeError):
        with project.bulk():
            project.add_frame_reference(
                seq, None, 4, 4, source=FrameSource(source_path="x.czi", channels=[0])
            )
            raise RuntimeError("rolled back")
    # Nothing was committed half-way: the frame is gone with the block.
    assert project.get_frame_count() == 0

    with project.bulk():
        frame_id = project.add_frame_reference(
            seq, None, 4, 4, source=FrameSource(source_path="x.czi", z=0, channels=[1])
        )
    project.close()
    conn = sqlite3.connect(tmp_path / "refs.dida")
    assert conn.execute("SELECT channels FROM frame_sources WHERE frame_id = ?",
                        (frame_id,)).fetchone() == (json.dumps([1]),)
    assert conn.execute("SELECT relative_path FROM frames").fetchone() == ("x.czi#s0/t0/z0",)
