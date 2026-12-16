"""Sphinx configuration for the Auto3D 4.0 documentation."""

from __future__ import annotations

import sys
import tomllib
from importlib.metadata import version as get_version
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Ensure in-tree package sources are importable for autodoc/autosummary.
sys.path.insert(0, str(_REPO_ROOT / "src"))

# -- Project information -----------------------------------------------------

project = "Auto3D"
copyright = "2022–2026, IsayevLab"
author = "Zhen Liu; Tetiana Zubatiuk; Adrian Roitberg; Olexandr Isayev"


def _resolve_release() -> str:
    pyproject_path = _REPO_ROOT / "pyproject.toml"
    try:
        with pyproject_path.open("rb") as fh:
            data = tomllib.load(fh)
        project_version = data.get("project", {}).get("version")
        if isinstance(project_version, str) and project_version.strip():
            return project_version.strip()
    except Exception:
        pass
    try:
        return get_version("Auto3D")
    except Exception:
        return "4.0.0"


release = _resolve_release()
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_autodoc_typehints",
    "nbsphinx",
]

templates_path = ["_templates"]

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "example/README.md",
    "example/files/**",
    "example/*.py",
    "example/.ipynb_checkpoints",
]

# -- Intersphinx -------------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
    "pydantic": ("https://pydantic.dev/docs/validation/latest/", None),
}
intersphinx_disabled_domains = ["std"]

# External links that block automated link checkers.
linkcheck_ignore: list[str] = [
    r"https://doi\.org/10\.1021/acs\.jcim\.2c00817",
    r"https://doi\.org/10\.1002/chem\.201200497",
    r"https://doi\.org/10\.1021/jp205508z",
    r"https://doi\.org/10\.1021/acs\.jctc\.0c00121",
    r"https://doi\.org/10\.1002/anie\.202516763",
    r"https://doi\.org/10\.1039/D4SC08572H",
    r"https://doi\.org/10\.26434/chemrxiv-2025-n36r6",
]

# -- Autodoc & Autosummary ---------------------------------------------------

_PYDANTIC_EXCLUDED_MEMBERS = (
    # Deprecated Pydantic v1 compatibility methods
    "construct",
    "copy",
    "dict",
    "from_orm",
    "json",
    "parse_file",
    "parse_obj",
    "parse_raw",
    "schema",
    "schema_json",
    "update_forward_refs",
    "validate",
    # Internal Pydantic v2 BaseModel machinery
    "model_computed_fields",
    "model_config",
    "model_construct",
    "model_copy",
    "model_dump",
    "model_dump_json",
    "model_extra",
    "model_fields",
    "model_fields_set",
    "model_json_schema",
    "model_parametrized_name",
    "model_post_init",
    "model_rebuild",
    "model_validate",
    "model_validate_json",
    "model_validate_strings",
)

autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "undoc-members": True,
    "show-inheritance": True,
    "exclude-members": ", ".join(_PYDANTIC_EXCLUDED_MEMBERS),
}

# Sphinx regenerates autosummary stubs into docs/source/generated/ on every build.
autosummary_generate = True
autosummary_generate_overwrite = True

# sphinx-autodoc-typehints configuration
always_use_bars_union = True
typehints_fully_qualified = False
typehints_defaults = "comma"
simplify_optional_unions = True

# Napoleon settings for Google/NumPy docstrings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True

# -- Copybutton --------------------------------------------------------------

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- nbsphinx ----------------------------------------------------------------

# Build documentation cleanly without requiring GPU hardware or model downloads.
nbsphinx_execute = "never"

# -- HTML output (Furo) ------------------------------------------------------

html_theme = "furo"
html_title = f"Auto3D {version}"

html_theme_options = {
    "source_repository": "https://github.com/isayevlab/Auto3D_pkg/",
    "source_branch": "main",
    "source_directory": "docs/source/",
    "navigation_with_keys": True,
    "top_of_page_buttons": ["view", "edit"],
    "light_css_variables": {
        "color-brand-primary": "#0f5c8c",
        "color-brand-content": "#0f5c8c",
        "color-admonition-background": "#f4f8fb",
    },
    "dark_css_variables": {
        "color-brand-primary": "#58b6eb",
        "color-brand-content": "#58b6eb",
        "color-admonition-background": "#16202a",
    },
}

# -- EPUB output -------------------------------------------------------------

epub_show_urls = "footnote"
