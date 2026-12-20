# Reproducibility dependencies

Install the constrained direct requirements with:

```bash
python -m pip install -r requirements/reproducibility.txt
python -m pip check
```

The project deliberately uses pip constraints instead of adding a second,
heavyweight environment manager. Version ranges in `pyproject.toml` keep normal
development usable. At the publication freeze, capture the exact resolved
environment with:

```bash
python -m pip freeze --all > manuscript/generated/environment.freeze.txt
```

Record that snapshot path, Python version, platform, model identifier,
provider/endpoint class, decoding settings, and cache policy in
`manuscript/model-runtime.json`. The manuscript validator treats pending
runtime metadata and a missing exact snapshot as incomplete publication state.
