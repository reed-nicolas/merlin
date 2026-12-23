"""Serialize xDSL parsing shared by compiler and independent evaluators."""

from threading import RLock

from xdsl.parser import Parser


# Concurrent parsers can fail while constructing linalg regions even with
# separate contexts. Release the lock before any evaluation or subprocess.
IR_LOCK = RLock()


class _Names(dict):
    def copy(self):
        return self


class ScopedParser(Parser):
    """xDSL's parser without its copy of every visible name for each region.

    xDSL puts that copy back when the region ends. Here all regions share one table, and each drops the names that it
    defined. They are the newest ones, since xDSL refuses a second definition of a visible name.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ssa_values = _Names(self.ssa_values)

    def parse_optional_region(self, arguments=None):
        outer = len(self.ssa_values)
        region = super().parse_optional_region(arguments)
        while len(self.ssa_values) > outer:
            self.ssa_values.popitem()
        return region


def parse_module(context, text, *, parser=ScopedParser, name="<unknown>"):
    with IR_LOCK:
        return parser(context, text, name).parse_module()


def parse_operation(context, text):
    with IR_LOCK:
        return Parser(context, text).parse_operation()
