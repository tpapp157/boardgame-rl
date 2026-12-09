"""A writable copy of a fixture tree.

shutil.copytree keeps each folder's attributes. Some sync clients (OneDrive,
for one) mark checked-out folders read-only, and a test that then deletes or
renames inside its copy fails with "Access is denied". copy_fixture copies
the files' contents only and leaves every copied file and folder writable.
"""

import os
import shutil
import stat
from pathlib import Path


def copy_fixture(src, dst) -> Path:
    """Copy the tree src to dst (which must not exist); return dst."""
    shutil.copytree(src, dst, copy_function=shutil.copyfile)
    for d, dirs, files in os.walk(dst):
        for name in [*dirs, *files]:
            os.chmod(os.path.join(d, name), stat.S_IREAD | stat.S_IWRITE | stat.S_IEXEC)
    os.chmod(dst, stat.S_IREAD | stat.S_IWRITE | stat.S_IEXEC)
    return Path(dst)
