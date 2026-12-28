"""Function lookup and static loop cost for advice."""

import ast

from pysayme.passes import function_index


def test_nested_loop_cost_and_name_precedence():
    source = """
def outer():
    def middle():
        def worker(xs):
            return [x + 1 for x in xs]
    def sibling():
        pass

def worker(xs):
    return xs
"""
    tree = ast.parse(source)
    costs, functions = function_index(tree)
    assert costs == {"outer": True, "middle": True, "worker": True, "sibling": False}
    assert functions["worker"] is tree.body[1]


def test_async_cost_and_sync_lookup():
    source = """
def worker(xs):
    for x in xs:
        yield x

async def worker(xs):
    return xs

async def consume(xs):
    while xs:
        await xs.pop()
"""
    tree = ast.parse(source)
    costs, functions = function_index(tree)
    assert costs == {"worker": False, "consume": True}
    assert functions == {"worker": tree.body[0]}
