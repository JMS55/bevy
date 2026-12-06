"""Install one combo variant into the checkout (same as abn.py between phases).
usage: python install.py <checkout_root> <wg84_marker> <variant>"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
root, marker, variant = sys.argv[1:4]
src = open(os.path.join(here, "abn.py")).read().split("for i in range(cycles):")[0]
sys.argv = ["abn", "x", "x", "0", "0", root, marker]
g = {"__file__": os.path.join(here, "abn.py"), "__name__": "abn"}
exec(compile(src, "abn.py", "exec"), g)
g["install"](variant)
print("installed", variant, "wg84" if os.path.exists(marker) else "wg88")
