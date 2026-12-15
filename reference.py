"""Generate signatures from the local checkout on every documentation build."""
import inspect
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import datapilot as dp


def on_page_markdown(markdown, page, **kwargs):
    if page.file.src_uri != "api.md":
        return markdown
    for name in dp.__all__:
        if name == "__version__":
            continue
        fn = getattr(dp, name)
        token = "{{" + name + "}}"
        if token not in markdown:
            raise ValueError(f"Document dp.{name} in docs/api.md")
        signature = inspect.signature(fn)
        args = ", ".join(str(p.replace(annotation=inspect.Parameter.empty))
                         for p in signature.parameters.values())
        if len(args) > 64:
            args = "\n    " + ",\n    ".join(str(p.replace(annotation=inspect.Parameter.empty))
                for p in signature.parameters.values()) + "\n"
        markdown = markdown.replace(token, f"### {name}\n\n```python\ndp.{name}({args})\n```\n")
    return markdown
