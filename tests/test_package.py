import re

import nanofoams


def test_version_is_pep440():
    assert re.fullmatch(
        r"\d+\.\d+\.\d+(\.dev\d+|a\d+|b\d+|rc\d+)?", nanofoams.__version__
    )
