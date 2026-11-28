"""Label attributes and keypoints, stored where the application reads them."""
import json

import numpy as np
import pytest

from didascalie import DidascalieProject, Keypoint, KeypointSet, Label, ProjectConfig, VectorShape


@pytest.fixture
def project(tmp_path):
    config = ProjectConfig(name="p", segmentation_labels=[])
    with DidascalieProject.create(tmp_path / "p.dida", config=config) as p:
        p.add_label(Label(name="hand", color="#FF0000"))
        p.add_label(Label(name="cell", color="#00FF00"))
        yield p


def label(project, name):
    return project.get_label_by_name(name).id


def frame(project):
    sequence = project.get_or_create_sequence("s")
    return project.add_frame(sequence.id, np.zeros((8, 8, 3), np.uint8))


def stored_labels(project):
    row = project._conn.execute("SELECT config FROM project WHERE id = 1").fetchone()
    return {l["name"]: l for l in json.loads(row["config"])["segmentation_labels"]}


def test_a_schema_is_written_with_the_label_and_kept_when_labels_change(project):
    hand = label(project, "hand")
    project.set_label_schema(
        hand,
        attributes=[{"name": "side", "kind": "choice", "options": ["left", "right"]}],
        keypoints={"points": ["wrist", "thumb"], "edges": [(0, 1)]},
    )
    project.add_label(Label(name="third", color="#0000FF"))

    entry = stored_labels(project)["hand"]
    assert entry["attributes"] == [{"name": "side", "kind": "choice", "options": ["left", "right"]}]
    assert entry["keypoints"] == {"points": ["wrist", "thumb"], "edges": [[0, 1]]}
    assert "attributes" not in stored_labels(project)["cell"]

    project.set_label_schema(hand)
    assert "keypoints" not in stored_labels(project)["hand"]


def test_a_bad_schema_is_refused(project):
    hand = label(project, "hand")
    with pytest.raises(ValueError):
        project.set_label_schema(hand, attributes=[{"name": "a", "kind": "choice"}])
    with pytest.raises(ValueError):
        project.set_label_schema(hand, attributes=[{"name": "a", "kind": "colour"}])
    with pytest.raises(ValueError):
        project.set_label_schema(hand, keypoints=["a", "a"])
    with pytest.raises(ValueError):
        project.set_label_schema(hand, keypoints={"points": ["a", "b"], "edges": [[0, 2]]})


def test_template_and_free_keypoints_round_trip(project):
    f = frame(project)
    hand, cell = label(project, "hand"), label(project, "cell")
    project.set_label_schema(hand, keypoints=["wrist", "thumb", "index"])

    project.add_keypoints(f, hand, {"wrist": (1, 2), "index": (3, 4)},
                          attributes={"index": {"occluded": True}})
    project.add_keypoints(f, cell, [(5, 5), (6, 6)], attributes={"type": "T cell"})

    sets = project.get_keypoints(f, hand)
    assert len(sets) == 1
    named = sets[0].named(project.get_label_schema(hand)["keypoints"]["points"])
    assert (named["index"].x, named["index"].y) == (3.0, 4.0)
    assert named["index"].attributes == {"occluded": True}
    assert "thumb" not in named

    free = project.get_keypoints(f, cell)
    assert [len(s.points) for s in free] == [1, 1]
    assert all(s.points[0].slot is None and s.points[0].attributes == {"type": "T cell"} for s in free)

    project.set_keypoints(f, cell, [])
    assert project.get_keypoints(f, cell) == []


def test_points_must_match_the_template(project):
    f = frame(project)
    hand = label(project, "hand")
    project.set_label_schema(hand, keypoints=["wrist"])
    with pytest.raises(ValueError):
        project.add_keypoints(f, hand, {"elbow": (0, 0)})
    with pytest.raises(ValueError):
        project.set_keypoints(f, hand, [KeypointSet(points=[Keypoint(0, 0)])])
    with pytest.raises(ValueError):
        project.set_keypoints(f, hand, [KeypointSet(points=[Keypoint(float("nan"), 0, slot=0)])])


def test_shape_attributes_are_stored_with_the_shape(project):
    f = frame(project)
    hand = label(project, "hand")
    shape = VectorShape.from_points([(0, 0), (4, 0), (4, 4)])
    shape.attributes = {"side": "left"}
    project.add_vector_shape(f, shape, hand)
    assert project.get_vector_shapes(f, hand)[0].attributes == {"side": "left"}


def test_keypoints_go_to_the_first_account_when_accounts_are_enabled(project):
    f = frame(project)
    cell = label(project, "cell")
    project.add_keypoints(f, cell, [(1, 1)])
    project.enable_user_accounts("Owner")
    assert len(project.get_keypoints(f, cell)) == 1
    second = project.add_user("second")
    project.set_user(second.name)
    assert project.get_keypoints(f, cell) == []
    project.add_keypoints(f, cell, [(2, 2)])
    assert len(project.get_keypoints(f, cell)) == 1
