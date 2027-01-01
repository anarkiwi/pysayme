"""Image-work advice and direct project helper summaries."""

import marshal

import pytest

from pysayme import Config, advise, load_config


def _images(body, kind):
    source = "import cv2\nimport numpy as np\ndef f(image, rects):\n    "
    source += body.replace("\n", "\n    ")
    return [a for a in advise.scan(source, "image.py", Config()) if a.kind == kind]


@pytest.mark.parametrize(
    "body",
    [
        "trial = image.copy()\ntrial[y:y+h, x:x+w] = 0\nscore = trial.sum()",
        "mask = np.zeros_like(image)\nmask[y:y+h,x:x+w] = 1\nscore = np.sum(image * mask)",
        "m = image.copy()\ncv2.rectangle(m, (x,y), (w,h), 0, -1)\nscore = cv2.sumElems(m)",
        "m = image.copy()\nm[y:y+h,x:x+w] = 0\nscore = np.count_nonzero(m)",
    ],
)
def test_rectangle_rebuild_recommends_summed_area(body):
    source = "for x, y, w, h in rects:\n    " + body.replace("\n", "\n    ")
    (item,) = _images(source, "ARRAY_RESCAN")
    assert "summed-area table" in item.action and "rectangular update" in item.why


@pytest.mark.parametrize(
    "body",
    [
        "for r in rects: score = np.sum(image[r])",
        "for r in rects: score = np.sum(image, axis=1)",
        "for image in rects: score = np.sum(image)",
        "for r in rects: image[r] = 1; score = np.sum(image)",
        "for r in rects:\n    candidate = render(r)\n    score = np.sum(candidate)",
        "for r in range(2): score = np.sum(image)",
        "for r in rects: score = other.sum()",
    ],
)
def test_no_full_array_evidence(body):
    assert not _images(body, "ARRAY_RESCAN")


def test_invariant_reduction():
    (item,) = _images("for r in rects: score = np.sum(image) + r", "ARRAY_RESCAN")
    assert "once before the loop" in item.action


@pytest.mark.parametrize(
    "body, label",
    [
        (
            "r = 50\nn = r * 2 + 1\n"
            "k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n,n))\nreturn cv2.dilate(image,k)",
            "101x101 ellipse",
        ),
        (
            "return cv2.erode(image, kernel=cv2.getStructuringElement("
            "shape=cv2.MORPH_CROSS, ksize=(101,51)))",
            "101x51 cross",
        ),
        (
            "from skimage.morphology import disk\nreturn cv2.dilate(image, disk(50))",
            "101x101 disk",
        ),
    ],
)
def test_nonrectangular_footprint(body, label):
    (item,) = _images(body, "MORPHOLOGY")
    assert label in item.why and "horizontal runs" in item.action


@pytest.mark.parametrize(
    "kernel",
    [
        "cv2.getStructuringElement(cv2.MORPH_RECT,(101,101))",
        "cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))",
        "cv2.getStructuringElement(ksize=(101,101))",
        "cv2.getStructuringElement(cv2.MORPH_ELLIPSE,size)",
        "np.ones((100,100))",
        "None",
    ],
)
def test_small_rectangular_or_unresolved_kernel(kernel):
    assert not _images(f"return cv2.dilate(image, {kernel})", "MORPHOLOGY")


def test_dynamic_dilation_with_direct_profile_edge(tmp_path):
    path = tmp_path / "image.py"
    key = (str(path), 2, "f")
    stats = {
        key: (1, 1, 1, 12, {}),
        ("~", 0, "<built-in function cv2.dilate>"): (4, 4, 2, 2, {key: (4, 4, 2, 2)}),
    }
    output = tmp_path / "out.prof"
    output.write_bytes(marshal.dumps(stats))
    source = """import cv2
def f(image, size):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, size)
    return cv2.dilate(image, kernel)
"""
    items = advise.scan(source, "image.py", Config(), profile=advise.Profile(output))
    item = next(a for a in items if a.kind == "MORPHOLOGY")
    assert "variable-size" in item.why and "2s over 4 calls" in item.why


@pytest.mark.parametrize(
    "target",
    [
        "from .helpers import bounds as box\n    return box(m)",
        "import pkg.helpers as h\n    return h.bounds(image=m)",
        "from pkg import helpers\n    return helpers.bounds(m)",
    ],
)
def test_one_project_helper(tmp_path, target):
    package = tmp_path / "pkg"
    package.mkdir()
    module = package / "work.py"
    helper = package / "helpers.py"
    imp, use = target.split("\n")
    module.write_text(f"{imp}\ndef analyse(x):\n    m = transform(x)\n{use}\n")
    helper.write_text(
        "from numpy import amin as low\ndef bounds(image): return low(image), image.max()"
    )
    key = (str(module), 2, "analyse")
    stats = {
        key: (1, 1, 0.1, 1, {}),
        ("/external/op.py", 10, "transform"): (4, 4, 0.8, 0.8, {key: (4, 4, 0.8, 0.8)}),
    }
    output = tmp_path / "out.prof"
    output.write_bytes(marshal.dumps(stats))
    config = tmp_path / "pyproject.toml"
    config.write_text('[tool.pysayme]\nroots = ["pkg"]\n')
    files = [(p, f"pkg/{p.name}", "") for p in (module, helper)]
    items = advise.advise(files, load_config(config), profile=advise.Profile(output))
    result = next(i for i in items if i.kind == "REDUCED_RESULT")
    assert "pkg/helpers.py:2" in result.why
    helper.write_text("def bounds(image): return image, image.max()")
    items = advise.advise(files, load_config(config), profile=advise.Profile(output))
    assert all(i.kind != "REDUCED_RESULT" for i in items)
