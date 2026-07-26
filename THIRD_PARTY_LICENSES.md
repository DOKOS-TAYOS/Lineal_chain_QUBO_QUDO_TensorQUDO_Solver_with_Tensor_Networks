# Third-Party Licenses

This project’s software is MIT-licensed (see `LICENSE`). Dependencies listed
below are **not** copied into this repository; they are installed via pip and
remain under their own upstream licenses.

Sources: notebook imports, `README.md`, and `module_qudo/requirements.txt`.

## Runtime dependencies

| Package | Typical use | License (upstream) | Project |
| --- | --- | --- | --- |
| **numpy** | Arrays / numerics | BSD-3-Clause | https://pypi.org/project/numpy/ |
| **matplotlib** | Plotting (optional) | Matplotlib License (BSD-style) | https://pypi.org/project/matplotlib/ |
| **tqdm** | Progress bars | MPL-2.0 / MIT | https://pypi.org/project/tqdm/ |
| **dimod** | Benchmark solver | Apache-2.0 | https://pypi.org/project/dimod/ |
| **ortools** | Benchmark solver (CP-SAT) | Apache-2.0 | https://pypi.org/project/ortools/ |
| **streamlit** | Interactive app (`module_qudo`) | Apache-2.0 | https://pypi.org/project/streamlit/ |
| **pandas** | App data tables (`module_qudo`) | BSD-3-Clause | https://pypi.org/project/pandas/ |

Standard library modules used (e.g. `decimal`, `time`, `json`) are part of
Python and covered by the PSF License.

## Notes

- No third-party source trees are vendored in this repository.
- When redistributing binaries or installers that bundle these packages,
  include the corresponding upstream license texts and notices as required
  (especially Apache-2.0 NOTICE obligations for Streamlit, OR-Tools, and dimod).
- If you add or remove dependencies, update this file.
