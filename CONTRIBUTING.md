# Contributing

Bug reports and input-type requests go through the issue templates. For code changes, branch from
`develop` and open the pull request against it (`main` holds the released version):

1. Create an environment with the dependencies from the README (conda-forge, including rasterio,
   MintPy, textual and rich) and install the package with `pip install --no-deps -e .` plus `pytest` and `ruff`.
2. Run the tests: `python -m pytest tests`. Tests run rasterio, h5py and MintPy on generated data.
3. Run `ruff check src tests` and `ruff format src tests` (line length 100). `pre-commit install`
   runs both before each commit.
4. A change that alters a written value or a metadata source needs a test and an entry in
   `CHANGELOG.md`; update `docs/metadata_sources.md` if an attribute or its source changes.

Raster values are copied as they are; only the nodata mapping is applied. A change that would
alter the values is outside the scope of this tool.
