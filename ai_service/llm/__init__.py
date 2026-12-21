"""LLM layer.

Compatibility shim: langchain-core 0.3.x (pinned by this project) reads `langchain.verbose / debug / llm_cache` when a chat model
is created, if a package called `langchain` happens to be installed. langchain 1.x removed those attributes, so a machine that
has langchain 1.x next to langchain-core 0.3.x crashes with "module 'langchain' has no attribute 'verbose'". This project does not
use the `langchain` package itself, so the missing attributes are restored here (harmless when `langchain` is not installed)."""
try:  # pragma: no cover - depends on the environment
    import langchain as _lc

    for _name, _default in (("verbose", False), ("debug", False), ("llm_cache", None)):
        if not hasattr(_lc, _name):
            setattr(_lc, _name, _default)
except ImportError:
    pass
