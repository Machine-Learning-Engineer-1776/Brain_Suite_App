"""st.image calls must only use keywords that Streamlit 1.38 (and older) accept."""

import ast
import inspect
import os
import unittest

APP_PY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Streamlit", "app.py")
)


def _st_image_calls(tree):
    ## Walk the parsed app and yield each st.image(...) call.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "image"
            and isinstance(func.value, ast.Name)
            and func.value.id == "st"
        ):
            yield node


class ImageKwargTests(unittest.TestCase):
    def _tree(self):
        with open(APP_PY, encoding="utf-8") as fh:
            return ast.parse(fh.read())

    def test_st_image_does_not_pass_use_container_width(self):
        ## The live demo raised TypeError on this keyword at the synthetic-image
        ## button. Streamlit 1.38 (the repo pin) and 1.23 also reject it on
        ## st.image; it only exists on much newer Streamlit. Comments may
        ## mention the name; this check is only for the actual call.
        hits = []
        for node in _st_image_calls(self._tree()):
            for kw in node.keywords:
                if kw.arg == "use_container_width":
                    hits.append(node.lineno)
        self.assertEqual(hits, [], f"st.image still passes use_container_width at {hits}")

    def test_st_image_keywords_are_in_installed_signature(self):
        ## When Streamlit is installed, every st.image keyword in app.py must
        ## be a real parameter of that version's st.image.
        try:
            import streamlit as st
        except ImportError:
            self.skipTest("streamlit is not installed in this environment")

        allowed = set(inspect.signature(st.image).parameters)
        seen = 0
        unknown = []
        for node in _st_image_calls(self._tree()):
            seen += 1
            for kw in node.keywords:
                if kw.arg is None or kw.arg not in allowed:
                    unknown.append((node.lineno, kw.arg or "**kwargs"))
        self.assertGreaterEqual(seen, 4, "expected four st.image calls in app.py")
        self.assertEqual(
            unknown,
            [],
            f"st.image keywords not in Streamlit {st.__version__} signature: {unknown}",
        )


if __name__ == "__main__":
    unittest.main()
