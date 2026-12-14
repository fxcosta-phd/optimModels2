from collections import OrderedDict

import  multiprocessing.pool

from optimModels._deprecation import moved_attributes

class MyTree:
    """Class to implement a generic tree."""

    def __init__(self, name='root', children=None):
        self.name = name
        self.children = []
        if children is not None:
            for child in children:
                self.add_child(child)

    def add_child(self, node):
        self.children.append(node)

def get_order_nodes(tree):
    """
    Returns the names of the leaf nodes, from left to right

    Parameters
    -----------
        tree : instance of MyTree

    """
    if not tree.children:
        return [tree.name]
    else:
        res = []
        for child in tree.children:
            res = res + get_order_nodes(child)
        return res


def merge_two_dicts(x, y):
    if x is None:
        x = OrderedDict()
    if y is None:
        y = OrderedDict()
    z = x.copy()
    z.update(y)
    return z


class NoDaemonProcess(multiprocessing.Process):
    """
    Extension of class *multiprocessing.Process* which make 'daemon' attribute always return False
    """

    def _get_daemon(self):
        return False
    def _set_daemon(self, value):
        pass
    daemon = property(_get_daemon, _set_daemon)



class NoDaemonContext(type(multiprocessing.get_context())):
    """Default multiprocessing context whose processes are never daemonic."""
    Process = NoDaemonProcess


class MyPool(multiprocessing.pool.Pool):
    """
    Pool whose workers are non-daemonic, so they can start processes themselves.

    Note : sub-class multiprocessing.pool.Pool instead of multiprocessing.Pool
    because the latter is only a wrapper function, not a proper class.
    Since Python 3.8 the Pool creates its workers through a context, so the
    non-daemonic Process class is supplied through a custom context.
    """

    def __init__(self, *args, **kwargs):
        kwargs["context"] = NoDaemonContext()
        super().__init__(*args, **kwargs)


# Names that moved to optimModels.experimental keep working from here, with a DeprecationWarning.
__getattr__ = moved_attributes(__name__, {
    "fix_exchange_reactions_model": "optimModels.experimental.stoic.utils",
})
