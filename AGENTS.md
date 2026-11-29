# Repository layout

- Keep the recommendation command in `src/recommend.py` and feature extraction code in `src/features/`.
- Use Python namespace packages. Do not create `__init__.py` or `__main__.py` anywhere in this repository, including new directories and tests.
- Import symbols from concrete modules, such as `src.data.dataset`, `src.models.model`, and `src.metrics.regression`.
- Use explicit command modules: `python -m src.recommend` and `python -m src.data.dataset`. Keep `python src/recommend.py` supported as well.
- Configure CUDA visibility before importing PyTorch in command-line entry points.
