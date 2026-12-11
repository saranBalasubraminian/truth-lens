"""Phase 0 smoke test: the package imports and the core libraries are installed."""


def test_package_imports():
    import truthlens

    assert truthlens.__version__


def test_core_libraries_installed():
    import fastapi  # noqa: F401
    import joblib  # noqa: F401
    import pandas  # noqa: F401
    import sklearn  # noqa: F401
