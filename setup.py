"""Optional Cython build for Frontier-Flash (``frontier.flash._flut_eval``).

Standard ``pip install -e .`` succeeds without Cython installed; install the
``flash`` extra (``pip install -e ".[flash]"``) or run
``python setup.py build_ext --inplace`` to compile the fast mmap evaluator.
"""

from setuptools import Extension, setup

ext_modules = []
try:
    from Cython.Build import cythonize

    ext = Extension(
        "frontier.flash._flut_eval",
        sources=["frontier/flash/_flut_eval.pyx"],
        extra_compile_args=["-O3", "-fno-math-errno"],
        libraries=["m"],
    )
    ext_modules = cythonize([ext], language_level=3)
except ImportError:
    pass

setup(ext_modules=ext_modules)
