"""Profile evidence for cropping external function results."""

import pytest
from test_hotspots import NUMPY, ROTATE, _profile, _run

from pysayme import advise, load_config


@pytest.mark.parametrize("name", ["shape", "linalg.lstsq", "linalg.svd", "histogram"])
@pytest.mark.parametrize("index", ["0", ":2"])
def test_tuple_field_is_not_an_array_window(tmp_path, name, index):
    body = f"import numpy as np\nreturn np.{name}(x)[{index}]"
    edge = (NUMPY + "/lib.py", name.split(".")[-1], 0.4)
    assert not _run(tmp_path, body, [edge])


def test_slice_needs_the_default_minimum_time(tmp_path):
    assert not _run(tmp_path, "return rotate(x)[:4]", [(ROTATE, "rotate", 0.008)])
    (item,) = _run(tmp_path, "return rotate(x)[:4]", [(ROTATE, "rotate", 0.009)])
    assert item.kind == "SLICED_RESULT" and item.score == 10


def test_one_edge_with_both_full_and_cropped_uses(tmp_path):
    (item,) = _run(
        tmp_path, "return rotate(x)[:3], rotate(x)", [(ROTATE, "rotate", 0.4)]
    )
    assert item.kind == "SLICED_RESULT"
    assert "0.4s" in item.why and "2 call sites (1 cropped)" in item.why


def test_one_helper_and_multiple_cropped_sites(tmp_path):
    body = """def crop(angle, image):
    mid = image.shape[0] // 2
    return image[mid-2:mid+2, :]
a = rotate(x)
return crop(0, a), crop(1, image=rotate(x))"""
    (item,) = _run(tmp_path, body, [(ROTATE, "rotate", 0.4)])
    assert item.kind == "SLICED_RESULT"
    assert "2 call sites (2 cropped)" in item.why
    assert "0.4s" in item.why and "image[mid" in item.why


@pytest.mark.parametrize("use", ["x, x[:3]", "x[:3], x[4:]", "x[:]", "x[0]"])
def test_helper_must_only_read_a_window(tmp_path, use):
    body = f"def crop(x): return {use}\nreturn crop(rotate(x))"
    assert not _run(tmp_path, body, [(ROTATE, "rotate", 0.4)])


def test_module_helper_with_keyword_only_image(tmp_path):
    source = """def f(x):
    return crop(image=rotate(x))

def crop(*, image):
    return image[5:8, :]
"""
    config, output = _profile(tmp_path, source, [(ROTATE, "rotate", 0.4)])
    (item,) = advise.scan(
        source, "work.py", load_config(config), profile=advise.Profile(output)
    )
    assert item.kind == "SLICED_RESULT"
    assert item.line == 2 and "at line 5" in item.why


@pytest.mark.parametrize(
    "body",
    [
        "def crop(a): return a[:4]\ncrop = other\nreturn crop(rotate(x))",
        "def crop(a): return a[:4]\ndef wrap(z): return crop(z)\nreturn wrap(rotate(x))",
        "a = rotate(x)\ndef unused(): return a[:4]\nreturn 1",
    ],
)
def test_unresolved_crops(tmp_path, body):
    assert not _run(tmp_path, body, [(ROTATE, "rotate", 0.4)])


@pytest.mark.parametrize("stop", ["b.shape[1]//50", "x.shape[1]//50", "n"])
def test_prefix_window_with_dynamic_stop(tmp_path, stop):
    body = f"n = 3\nb = rotate(x)\nreturn b[:, :{stop}]"
    (item,) = _run(tmp_path, body, [(ROTATE, "rotate", 0.4)])
    assert item.kind == "SLICED_RESULT" and "window b[" in item.why


def test_full_axis_divided_by_one(tmp_path):
    body = "b = rotate(x)\nreturn b[:, :b.shape[1]//1]"
    assert not _run(tmp_path, body, [(ROTATE, "rotate", 0.4)])


@pytest.mark.parametrize(
    "lines",
    [
        "a = a[:, :n]; return a",
        "a = np.asarray(a); return a[:, :n]",
        "b = a; return b[:, :n]",
        "a = a; return a[:, :n]",
    ],
)
def test_crop_through_local_binding(tmp_path, lines):
    body = f"import numpy as np\ndef crop(a, n): {lines}\nreturn crop(rotate(x), 4)"
    (item,) = _run(tmp_path, body, [(ROTATE, "rotate", 0.4)])
    assert item.kind == "SLICED_RESULT"


@pytest.mark.parametrize(
    "lines",
    [
        "a = other; return a[:, :n]",
        "a = transform(a); return a[:, :n]",
        "consume(a); a = a[:, :n]; return a",
        "a = a if flag else other; return a[:, :n]",
    ],
)
def test_crop_needs_original_data(tmp_path, lines):
    body = f"def crop(a, n): {lines}\nreturn crop(rotate(x), 4)"
    assert not _run(tmp_path, body, [(ROTATE, "rotate", 0.4)])


def test_cheap_slice_in_long_profile(tmp_path):
    source = "def f(x): return np.sum(x, axis=0)[:3]"
    config, path = _profile(tmp_path, source, [(NUMPY + "/lib.py", "sum", 0.02)])
    files = [(tmp_path / "work.py", "work.py", "")]
    profile = advise.Profile(path)
    cfg = load_config(config)
    assert not advise.advise(files, cfg, profile=profile)
    (item,) = advise.advise(files, cfg, profile=profile, min_score=0)
    assert item.kind == "SLICED_RESULT" and "0.39% of profile" in item.why


@pytest.mark.parametrize(
    "body",
    [
        "b = rotate(x)\nn = b.shape[1]\nreturn b[:, :n]",
        "def crop(b): n = b.shape[1]; return b[:, :n]\nreturn crop(rotate(x))",
    ],
)
def test_full_axis_via_local_stop(tmp_path, body):
    assert not _run(tmp_path, body, [(ROTATE, "rotate", 0.4)])


@pytest.mark.parametrize("bound", ["b.shape[1] // 2", "calculate_width()"])
def test_partial_axis_via_local_stop(tmp_path, bound):
    body = f"b = rotate(x)\nn = {bound}\nreturn b[:, :n]"
    (item,) = _run(tmp_path, body, [(ROTATE, "rotate", 0.4)])
    assert item.kind == "SLICED_RESULT"


@pytest.mark.parametrize(
    "lines",
    [
        "b = np.rot90(rotate(x, 2))\nreturn b[:, :30]",
        "a = rotate(x, 2)\nreturn np.rot90(a, 1)[:, :30]",
        "a = rotate(x, 2)\nb = np.rot90(a)\nreturn b[:, :30]",
        "b = rotate(x, 2)\nb = np.rot90(b)\nreturn b[:, :30]",
        "def crop(b): return (1.0 * b)[:, :30]\nreturn crop(rotate(x, 2))",
        "def crop(b): b = b * 1.0; return b[:, :30]\nreturn crop(rotate(x, 2))",
    ],
)
def test_window_through_elementwise_transform(tmp_path, lines):
    body = "import numpy as np\n" + lines
    (item,) = _run(tmp_path, body, [(ROTATE, "rotate", 0.4)])
    assert item.kind == "SLICED_RESULT" and "rotate(x, 2)" in item.source


@pytest.mark.parametrize(
    "lines",
    [
        "b = rotate(x)\nreturn np.rot90(b)[:, :30], b",
        "b = np.rot90(\n    b\n)\nreturn rotate(x)",
        "return np.rot90(x, rotate(x))[:, :30]",
        "def crop(b): b = b @ x; return b[:, :30]\nreturn crop(rotate(x))",
        "def crop(b): b = b * x; return b[:, :30]\nreturn crop(rotate(x))",
    ],
)
def test_transform_needs_one_unambiguous_input(tmp_path, lines):
    assert not _run(tmp_path, "import numpy as np\n" + lines, [(ROTATE, "rotate", 0.4)])
