# didascalie

Python library for creating and manipulating Didascalie annotation files (`.dida`).

## Installation

Didascalie is not published to PyPI. Install it directly from GitHub:

```bash
pip install git+https://github.com/ClementPla/pydidascalie.git
```

Or clone the repository and install locally:

```bash
git clone https://github.com/ClementPla/pydidascalie.git
cd pydidascalie
pip install .
```

## Quick Start

### Create a New Project

```python
from didascalie import DidascalieProject, Label

# Create a new project
with DidascalieProject.create("dataset.dida", name="My Dataset") as project:
    # Add labels
    project.add_label(Label(name="tumor", color="#FF0000"))
    project.add_label(Label(name="background", color="#00FF00"))

    # Import images from folder
    stats = project.import_folder("/path/to/images")
    print(f"Imported {stats['frames']} images in {stats['sequences']} sequences")
```

### Create a Project from Images and Masks

The most common case: a list of images and, for each image, a mask. Pair them
by file name and import each pair with `import_with_masks`:

```
data/
├── images/  case_000.png  case_001.png  ...
└── masks/   case_000.png  case_001.png  ...   (0 = background, anything else = lesion)
```

```python
from pathlib import Path

import numpy as np
from PIL import Image

from didascalie import DidascalieProject, Label

images = sorted(Path("data/images").glob("*.png"))
masks = sorted(Path("data/masks").glob("*.png"))
assert [p.name for p in images] == [p.name for p in masks]

with DidascalieProject.create("lesions.dida", name="Lesions") as project:
    project.add_label(Label(name="lesion", color="#FF0000"))

    with project.bulk():  # one transaction: much faster than a commit per image
        for image_path, mask_path in zip(images, masks):
            mask = np.array(Image.open(mask_path).convert("L"))
            project.import_with_masks(
                image=image_path,
                masks={"lesion": mask > 0},   # any non-zero pixel is the lesion
            )

    print(project.get_statistics())
    # {'sequences': 3, 'frames': 3, 'labels': 1, 'annotations': 3, ...}
```

- Each image becomes its own sequence, named after the file. Pass
  `sequence_name=` to group images into one sequence.
- A mask is an `H x W` array of the image's size: bool, 0/1 or 0/255. Any
  non-zero pixel belongs to the label.
- A label named in `masks` that the project does not have yet is created with
  a default colour. Add it first with `add_label` to choose the colour.
- Images are embedded in the `.dida` file by default, so the project can be
  moved on its own. See [Frames That Stay in Their Files](#frames-that-stay-in-their-files)
  to keep them outside.

#### Several classes in one label map

When a single mask holds a class index per pixel (0 background, 1 optic disc,
2 macula...), split it into one mask per label. Classifications, text notes
and regression values can be given in the same call:

```python
from pathlib import Path

import numpy as np
from PIL import Image

from didascalie import DidascalieProject, Label

classes = {1: ("optic_disc", "#00FF00"), 2: ("macula", "#0000FF")}

with DidascalieProject.create("fundus.dida") as project:
    for name, color in classes.values():
        project.add_label(Label(name=name, color=color))

    with project.bulk():
        for image_path in sorted(Path("data/images").glob("*.png")):
            label_map = np.array(Image.open(Path("data/labelmaps") / image_path.name))
            project.import_with_masks(
                image=image_path,
                masks={name: label_map == value for value, (name, _) in classes.items()},
                classification={"quality": ["good"]},
            )
```

#### Videos and volumes

For a sequence of frames (a video, a CT volume), `import_sequence` encodes
frames on several threads and writes the whole sequence in one transaction.
It takes images, or `(image, masks)` pairs, and a generator works:

```python
import numpy as np
from didascalie import DidascalieProject

volume = np.load("ct.npy")                 # T x H x W, uint8
segmentation = np.load("ct_labels.npy")    # T x H x W

with DidascalieProject.create("volume.dida") as project:
    frame_ids = project.import_sequence(
        "patient_001",
        ((volume[t], {"tissue": segmentation[t]}) for t in range(len(volume))),
    )
```

### Instance Segmentation

A label created with `is_instance=True` stores an instance id per pixel: 0 is
background, and ids go from 1 to 255 within each frame.

Instance segmentation is a setting of the whole project, as in the application:
in an instance project, every label is an instance label.

```python
import numpy as np
from didascalie import DidascalieProject, Label, ProjectConfig

config = ProjectConfig(instance_segmentation_enabled=True)
with DidascalieProject.create("nuclei.dida", config=config) as project:
    project.add_label(Label(name="nucleus", color="#FF0000", is_instance=True))

    ids = np.load("instance_ids.npy")  # H x W, one id per nucleus
    frame_id = project.import_with_masks(image="patch.png", masks={"nucleus": ids})

    # Read the ids back; without raw=True the mask is binary (0 or 255)
    label = project.get_label_by_name("nucleus")
    height, width = ids.shape
    ids = project.get_annotation(frame_id, label.id, width, height, raw=True)
```

### Classification and Text

Tasks are declared in the project, which is where the application looks for
them. Adding a classification declares its task and classes if needed, so this is
enough:

```python
project.add_classification(frame_id, "grade", ["mild"])              # multiclass
project.add_classification(frame_id, "findings", ["drusen", "edema"])  # multilabel
project.add_text_description(frame_id, "note", "Blurry at the edges")
```

To declare them up front, with classes no frame uses yet:

```python
project.add_classification_task("grade", ["none", "mild", "severe"])
project.set_multilabel_task("findings", ["drusen", "edema", "haemorrhage"])
project.add_text_field("note")
```

A project has any number of multiclass tasks (one class per frame) and one
multilabel task.

### Regression

A regression value is a number given to a frame: an age, a diameter, a score.
A project declares any number of them, each with a type and an optional range:

```python
from didascalie import DidascalieProject, ProjectConfig

project = DidascalieProject.create(
    "galaxies.dida",
    config=ProjectConfig(name="Galaxies", segmentation_enabled=False),
)
project.add_regression_task("smooth", min=0, max=1)          # float32 by default
project.add_regression_task("edge_on", dtype="float64", min=0, max=1)
project.add_regression_task("arm_count", dtype="int32", min=0)

frame_id = project.import_with_masks(
    "galaxy.png",
    masks={},
    regression={"smooth": 0.82, "edge_on": 0.05, "arm_count": 2},
)
project.add_regression(frame_id, "smooth", 0.9)              # replaces 0.82
project.get_regressions_for_frame(frame_id)                  # {"smooth": 0.9, ...}
```

- `dtype` is `float32`, `float64` or `int32`. A value is rounded to it when it
  is stored, and `add_regression` returns what was stored.
- `min` and `max` are each optional. A value outside the range raises
  `ValueError`. With both bounds, the application sets the value with a slider.
- Storing a value for a name that is not declared declares it, as a `float32`
  without a range.

Regression needs a version of the application that has it (schema version 8):
older ones open the project but do not show the values.

### Users

Recent versions of the application give each annotator an account, with their
own masks, classifications, texts and reviews. In such a project you read and
write as one user: by default the first administrator, who owns everything
annotated before accounts existed.

```python
with DidascalieProject("study.dida", user="Alice") as project:
    print([u.name for u in project.get_users()])
    masks = project.get_annotations_for_frame(frame_id)   # Alice's

    project.set_user("Bob")
    masks = project.get_annotations_for_frame(frame_id)   # Bob's

    # Keep a model's predictions apart from the annotators' work
    model = project.add_user("model")
    project.set_user(model.id)
    project.add_annotation(frame_id, label_id, prediction)
```

A project without accounts has no users (`project.get_users()` is empty) and
works as before.

### Vector Annotations

Shapes drawn with the editor's vector tools (paths, polygons, ellipses) are
`VectorShape`s: a list of `VectorNode`s, each a point with two Bézier handles,
in image pixels. They belong to a label and, like masks, to the current user.

```python
from didascalie import DidascalieProject, VectorShape, rasterize

with DidascalieProject("study.dida") as project:
    bg = project.get_label_by_name("Background")

    # Read
    for frame_id, shapes in project.iter_vector_shapes(bg.id):
        frame = project.get_frame(frame_id)
        inside = rasterize(shapes, frame.width, frame.height, fill=True)  # 0 / 255

    shapes = project.get_vector_shapes(frame_id)        # every label
    mask = project.get_vector_mask(frame_id, bg.id)     # rasterized at the frame size

    # Write
    project.add_vector_shape(frame_id, VectorShape.ellipse(400, 300, 120), bg.id)
    project.set_vector_shapes(frame_id, bg.id, [
        VectorShape.from_points([(10, 10), (200, 10), (200, 150)]),
    ])
    project.delete_vector_shapes(frame_id, bg.id)
```

Rasterization matches the application's export: a shape that is closed and
`filled` is filled (a pixel is set when its centre is inside, even-odd), any
other is drawn as a 3 px stroke. `fill=True` fills every closed shape whatever
its `filled` flag; `fill=False` strokes them all.

### Keypoints and Label Attributes

A label can declare **attributes**, values given to each of its vector shapes
and keypoints (occluded, side, confidence...), and a **keypoint template**: a
list of named points, and optional edges drawn between them. Without a
template, the label's keypoints are free points.

```python
from didascalie import DidascalieProject, VectorShape

with DidascalieProject("faces.dida") as project:
    face = project.get_label_by_name("face")
    project.set_label_schema(
        face.id,
        attributes=[
            {"name": "occluded", "kind": "bool"},
            {"name": "side", "kind": "choice", "options": ["left", "right"]},
        ],
        keypoints={
            "points": ["left_eye", "right_eye", "nose"],
            "edges": [[0, 2], [1, 2]],          # by index in "points"
        },
    )

    # One set of points per face; a set may leave points out
    project.add_keypoints(
        frame_id, face.id,
        {"left_eye": (30, 40), "right_eye": (70, 40), "nose": (50, 60)},
        attributes={"left_eye": {"occluded": True}},
    )

    # A label without a template: each point is a set of its own
    cell = project.get_label_by_name("cell")
    project.set_label_schema(
        cell.id, attributes=[{"name": "confidence", "kind": "number", "min": 0, "max": 1}]
    )
    project.add_keypoints(frame_id, cell.id, [(10, 12), (80, 25)], attributes={"confidence": 0.9})

    # Attributes on a vector shape
    shape = VectorShape.ellipse(50, 50, 20)
    shape.attributes = {"confidence": 0.5}
    project.add_vector_shape(frame_id, shape, cell.id)

    # Read back
    template = project.get_label_schema(face.id)["keypoints"]["points"]
    for s in project.get_keypoints(frame_id, face.id):
        print({name: (p.x, p.y) for name, p in s.named(template).items()})
```

- An attribute's `kind` is `bool`, `choice`, `multichoice`, `number` or
  `text`. The choice kinds need `options`. A number may have `min`, `max` and
  `integer`.
- `set_label_schema` replaces what the label had. Keypoints belong to the
  current user, like masks.
- `set_keypoints(frame_id, label_id, sets)` replaces a label's keypoints with
  `KeypointSet`s of `Keypoint(x, y, slot, attributes)`, and
  `delete_keypoints` removes them.

Keypoints and attributes need a version of the application that has them
(schema version 9).

### Frames That Stay in Their Files

By default images are copied into the `.dida` file. To leave them in an image
folder, set the project's `input_folder` and add frames by path.
`add_frame_reference` takes the size instead of opening the file, so it also
works for formats this package cannot decode:

```python
from pathlib import Path

from PIL import Image

from didascalie import DidascalieProject, FrameSource, ProjectConfig

folder = Path("/data/slides")
config = ProjectConfig(name="Slides", input_folder=str(folder))

with DidascalieProject.create("slides.dida", config=config) as project:
    seq = project.add_sequence("images")
    for path in sorted(folder.glob("*.png")):
        width, height = Image.open(path).size      # reads the header only
        project.add_frame_reference(seq, path.name, width, height)

    # A plane of a microscopy file (CZI, ND2, LIF, OME-TIFF...): here a z-stack
    stack = project.add_sequence("sample_01.czi")
    for z in range(12):
        project.add_frame_reference(
            stack, None, width=2048, height=2048,
            source=FrameSource(source_path="sample_01.czi", t=0, z=z, channels=[0, 1, 2]),
        )
```

- Paths are relative to `input_folder`, where the application looks for them.
- A microscopy frame is named `<file>#s<series>/t<t>/z<z>`, as the application
  names the frames it imports. `z=None` is a maximum projection over Z.
  Didascalie 1.3.0 and later convert the plane when they show the frame.
  Python cannot decode it: `get_frame_image` raises an error for such a frame.
- `import_folder(..., embed=False)` also leaves images in place, storing their
  path relative to the folder, but it opens each image to read its size.

### Convert from COCO Format

```python
from didascalie import DidascalieProject
from didascalie.converters.coco import import_coco

with DidascalieProject.create("from_coco.dida") as project:
    stats = import_coco(
        project,
        coco_json="annotations.json",
        images_folder="images/",
    )
    print(f"Imported {stats['frames']} images, {stats['annotations']} masks")
```

### Read Existing Project

```python
from didascalie import DidascalieProject

with DidascalieProject("existing.dida") as project:
    print(f"Project: {project.config.name}")
    print(f"Labels: {[l.name for l in project.get_labels()]}")
    print(f"Frames: {project.get_frame_count()}")
    
    # Iterate through all frames
    for seq, frame in project.iter_frames():
        print(f"  {seq.name}/{frame.relative_path}")
        
        # Get annotation mask
        for label in project.get_labels():
            mask = project.get_annotation(frame.id, label.id, frame.width, frame.height)
            if mask is not None and mask.max() > 0:
                print(f"    - {label.name}: {mask.sum() // 255} pixels")
```

### Export to COCO Format

```python
from didascalie import DidascalieProject
from didascalie.converters.coco import export_coco

with DidascalieProject("my_project.dida") as project:
    stats = export_coco(
        project,
        output_json="output_coco.json",
    )
    print(f"Exported {stats['images']} images, {stats['annotations']} annotations")
```

## API Reference

### DidascalieProject

The main class for working with Didascalie projects. `LabelMedProject` is kept as a
deprecated alias for backwards compatibility with code written before the rebrand.

#### Class Methods

- `create(path, name, config, overwrite)` - Create a new project
- `__init__(path, user)` - Open an existing project, as a given user if it has accounts

#### Instance Methods

**Labels:**
- `add_label(label)` - Add a label
- `get_labels()` - Get all labels
- `get_label_by_name(name)` - Get label by name
- `get_or_create_label(name, color)` - Get or create label

**Sequences:**
- `add_sequence(name, sort_order)` - Add a sequence
- `get_sequences()` - Get all sequences
- `get_or_create_sequence(name)` - Get or create sequence

**Frames:**
- `add_frame(sequence_id, image, frame_index, relative_path, embed)` - Add a frame
- `add_frame_reference(sequence_id, relative_path, width, height, frame_index, source)` - Add a frame read from a file of the image folder, without opening it; with a `FrameSource`, a plane of a microscopy file the application converts when it shows it
- `get_frames(sequence_id)` - Get frames in a sequence
- `get_frame(frame_id)` - Get one frame
- `get_frame_count()` - Get total frame count
- `get_frame_image(frame_id, input_folder, raw)` - The frame's image, as the application shows it, or its native values with `raw=True`
- `get_frame_source(frame_id)` / `get_frame_sources(sequence_id)` - Where microscopy frames come from

**Annotations:**
- `add_annotation(frame_id, label_id, mask, encoding)` - Add annotation
- `get_annotation(frame_id, label_id, width, height, raw)` - Get annotation mask
- `get_annotations_for_frame(frame_id, raw)` - Get every label's mask on a frame
- `set_frame_reviewed(frame_id, reviewed)` - Mark a frame reviewed

**Vector annotations:**
- `get_vector_shapes(frame_id, label_id)` - Shapes of a frame (of one label, or all)
- `iter_vector_shapes(label_id)` - `(frame_id, shapes)` for every frame with shapes
- `set_vector_shapes(frame_id, label_id, shapes)` - Replace a label's shapes (empty deletes)
- `add_vector_shape(frame_id, shape, label_id)` - Add one shape
- `delete_vector_shapes(frame_id, label_id)` - Delete shapes (of one label, or all)
- `get_vector_mask(frame_id, label_id, fill)` - A label's shapes rasterized

**Keypoints and label attributes:**
- `set_label_schema(label_id, attributes, keypoints)` - Declare a label's attributes and keypoint template
- `get_label_schema(label_id)` - `{"attributes": [...], "keypoints": template or None}`
- `add_keypoints(frame_id, label_id, points, attributes)` - Add a set (template) or free points
- `set_keypoints(frame_id, label_id, sets)` - Replace a label's keypoint sets (empty deletes)
- `get_keypoints(frame_id, label_id)` - Keypoint sets of a frame (of one label, or all)
- `delete_keypoints(frame_id, label_id)` - Delete keypoints (of one label, or all)

**Classifications and text:**
- `add_classification(frame_id, task_name, selected_classes, is_multilabel)` - Add classification
- `add_classification_task(name, classes, default)` - Declare a multiclass task
- `set_multilabel_task(name, classes, default)` - Declare the multilabel task
- `get_classification_tasks()` - Declared tasks and their classes
- `add_text_description(frame_id, label_name, content)` - Add a text note
- `add_text_field(name)` - Declare a text field

**Regression:**
- `add_regression_task(name, dtype, min, max)` - Declare a regression value
- `get_regression_tasks()` - Declared regression values, with type and range
- `add_regression(frame_id, task_name, value)` - Give a frame its value
- `get_regression(frame_id, task_name)` - A frame's value, or None
- `get_regressions_for_frame(frame_id)` - A frame's values by task name
- `delete_regression(frame_id, task_name)` - Remove a frame's value

**Users:**
- `get_users()` - Accounts of the project
- `set_user(user)` - Choose whose annotations are read and written
- `add_user(name, role)` - Add an account
- `enable_user_accounts(owner)` - Give a project without accounts a first administrator, as the application does
- `import_user_annotations(source, from_user, to_user, role, match_frames)` - Copy an account of another project of the same images (masks, shapes, keypoints, classifications, texts, regressions, reviews) into an account of this one; frames matched by content hash, path or position, labels by name

**Registration:**
- `add_registration(reference_frame_id, moving_frame_id, pairs, homography, transform_type)` - Store keypoint correspondences between two frames of a sequence
- `get_registrations(sequence_id)` - Registrations of a sequence

**Bulk Operations:**
- `bulk()` - Context manager: every write inside is one transaction, rolled back if it raises
- `import_folder(folder, pattern, recursive, folders_as_sequences, embed, extensions)` - Import folder
- `import_with_masks(image, masks, sequence_name, classification, text_descriptions, embed, regression)` - Import an image with masks
- `import_sequence(name, frames, embed, format, workers)` - Import a whole sequence of images or `(image, masks)` pairs
- `iter_frames()` - Iterate over all frames
- `get_statistics()` - Counts of sequences, frames, labels, annotations...

### Data Models

```python
@dataclass
class Label:
    id: Optional[int]
    name: str
    color: str  # Hex color, e.g., "#FF0000"
    is_instance: bool
    sort_order: int

@dataclass
class Sequence:
    id: Optional[int]
    name: str
    sort_order: int
    frame_count: int

@dataclass
class Frame:
    id: Optional[int]
    sequence_id: int
    frame_index: int
    relative_path: Optional[str]
    width: int
    height: int
    reviewed: bool
```

## File Format

Didascalie uses SQLite for storage. The `.dida` file contains:

- **project** - Project configuration (JSON)
- **labels** - Label definitions
- **sequences** - Image sequences/groups
- **frames** - Individual images (can be embedded or referenced)
- **annotations** - Segmentation masks (RLE encoded)
- **classifications** - Classification labels
- **regressions** - Regression values, in projects that declare some
- **keypoint_annotations** - Keypoints, added when a project first has some
- **frame_sources** - Microscopy planes that frames are read from
- **users** - Accounts, in projects saved by a version of the application that has them

### Compatibility with the application

This version reads and writes projects up to schema version 9 (keypoints and
label attributes).
A project saved by a newer application is refused with a message asking you to
upgrade this package.

Projects created here use the version 3 layout. Every release of the application
since 0.9 opens it, and the releases with user accounts upgrade it the first time
they open it.

Legacy `.labelmed` files can still be opened for backwards compatibility.

## License

MIT License

## Serving Python functions to Didascalie

`didascalie.com` lets the application call functions of yours over ZeroMQ
(needs `pyzmq` and `msgpack`): keypoint proposals for registration, and
segmentation of a frame or a whole sequence from the editor.

```python
from didascalie.com import register_kpts, register_seg, register_sequence_seg, serve

@register_seg
def vessels(image):                       # H x W x 3 uint8
    """Segments the vessels."""
    return {"vessel": model(image) > 0.5}  # {label: H x W}, C x H x W, or H x W

@register_seg
def refine(image, masks, active_label):   # extras are sent only when named
    return sam(image, masks[active_label])  # H x W: added to the active label

@register_sequence_seg
def track(frames, masks, frame_index):    # T x H x W x 3, {label: T x H x W}
    return {"cell": tracker(frames, masks["cell"][frame_index])}

@register_kpts
def match(reference, moving, existing):
    return [((rx, ry), (mx, my)), ...]

serve()  # blocks; 127.0.0.1:5556 is where Didascalie looks by default
```

A segmentation function can also ask for `labels` (the project's label names)
and `frame_name` (the frame's file path within the project), and can declare
arguments that the user sets in the editor before a run. To show a message when
the run ends, return `Result`:

```python
from didascalie.com import Boolean, Enum, Float, Result, register_seg

@register_seg(
    "unet",
    threshold=Float(0.5, min=0, max=1, label="Threshold"),
    mode=Enum(["fast", "accurate"]),
    clean=Boolean(True),
)
def unet(image, frame_name, threshold, mode, clean):
    mask = model(image, mode) > threshold
    return Result({"vessel": mask}, message=f"{frame_name}: {mask.sum()} px")
```

`Int` declares an integer argument. Segmentation functions show up in the
editor on their own while `serve()` is running. `register` is the former name of `register_kpts` and still works.
See the [Didascalie documentation](https://didascalie.readthedocs.io/experimental/)
for the full contract.
