# README

## Polynomial-Time Tensor Network Solver for Tridiagonal QUBO, QUDO, and Tensor QUDO Problems

This repository provides the implementation of the algorithms described in the paper:

> **"Polynomial-time Solver of Tridiagonal QUBO, QUDO and Tensor QUDO Problems with Tensor Networks"**
> by Alejandro Mata Ali, Iñigo Perez Delgado, Marina Ristol Roura, and Aitor Moreno Fdez. de Leceta
> ([arXiv:2309.10509](https://arxiv.org/abs/2309.10509))

The code implements tensor network algorithms to solve tridiagonal QUBO (Quadratic Unconstrained Binary Optimization), QUDO (Quadratic Unconstrained Discrete Optimization), and Tensor QUDO problems with nearest-neighbor interactions in a 1D chain.

An interactive version is available in the webpage https://lineal-chain-qubo-qudo-with-tensor-networks.streamlit.app/

---

## 📘 Contents

* `Tensor_QUDO_Solver_tensor_networks.ipynb`: Jupyter notebook implementing the solver algorithms, demonstrations, and benchmark experiments.
* `Polynomial_time_Solver_of_Tridiagonal_QUBO__QUDO_and_Tensor_QUDO_problems_with_Tensor_Networks.pdf`: The full paper with theoretical background and complexity analysis.

---

## 🧠 Key Features

* **Quantum-Inspired Approach**: The algorithm simulates imaginary-time evolution of a quantum state using tensor networks, allowing for efficient extraction of the optimal solution via half partial trace.
* **Support for Multiple Optimization Classes**:

  * **QUBO**: Binary variables, quadratic cost function, tridiagonal structure.
  * **QUDO**: Discrete variables of arbitrary dimension.
  * **Tensor QUDO**: Cost function defined via a position-dependent tensor.
* **Polynomial-Time Execution**:

  * QUBO: $O(N)$ complexity
  * QUDO and Tensor QUDO: $O(N D^2)$ complexity
* **Degeneracy Handling**: The algorithm is robust to degenerate ground states, and multiple optimal solutions can be extracted.
* **Explicit Equation**: Provides a closed-form tensor network contraction equation for each solution component.
* **Efficient Contractions**: Optimized contraction using MPO-like structure, including the Humbucker method for phase-cancelled state filtering.

---

## Installation and first use

This repository is frozen during manuscript review; see [maintenance](MAINTENANCE.md).
The following procedures clarify the existing implementation without changing
the algorithm, dependencies, notebooks or historical results.

[Install the application](#install-the-application) · [Local demo](#local-demo) · [Research notebook](#research-notebook) · [Readiness checks](#readiness-checks).

### Install the application

Use Git and Python 3.12 (the existing CI matrix version). Start from a parent
directory for a fresh checkout. The application's dependency declaration is
`module_qudo/requirements.txt`; do not replace it with an older list or upgrade the repository
as part of reproduction.

Windows PowerShell:

```powershell
git clone https://github.com/DOKOS-TAYOS/Lineal_chain_QUBO_QUDO_TensorQUDO_Solver_with_Tensor_Networks.git
cd Lineal_chain_QUBO_QUDO_TensorQUDO_Solver_with_Tensor_Networks
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r module_qudo/requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Linux/Bash:

```bash
git clone https://github.com/DOKOS-TAYOS/Lineal_chain_QUBO_QUDO_TensorQUDO_Solver_with_Tensor_Networks.git
cd Lineal_chain_QUBO_QUDO_TensorQUDO_Solver_with_Tensor_Networks
python3.12 -m venv .venv
.venv/bin/python -m pip install -r module_qudo/requirements.txt
.venv/bin/python -m pip check
```

Stop if installation or dependency checks fail. The following instructions
assume the checkout root. The application imports pandas as well; check the resolved dependencies if the import fails. Do not edit the frozen manifest to make this example pass.
The linked hosted demo has not been independently checked for availability.

### Local demo

With the application environment installed, launch Streamlit from the root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run module_qudo/app.py --server.address 127.0.0.1
```

```bash
.venv/bin/python -m streamlit run module_qudo/app.py --server.address 127.0.0.1
```

Open the local address printed by Streamlit (normally http://localhost:8501).
Choose the QUBO case with three variables and binary dimension. Use Generate Random Instance and then Solve. Inspect the objective value, computation time and solution table; use the existing export control if needed. The generated inputs are synthetic and the result depends on the generated instance and solver settings.
Do not treat this demonstration as proof of the paper's scaling results.
Stop the server with Ctrl+C.

### Research notebook

The notebook and the application are distinct entry points. From the
checkout root, prepare a separate notebook environment; it need not share
the application's dependencies. The original notebook uses NumPy, Decimal (standard library), Matplotlib, tqdm, OR-Tools and dimod.
These are candidate reproduction commands, not a fully locked historical
environment.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv-notebook
.\.venv-notebook\Scripts\python.exe -m pip install numpy matplotlib tqdm dimod ortools notebook
.\.venv-notebook\Scripts\python.exe -m pip check
.\.venv-notebook\Scripts\python.exe -m notebook Tensor_QUDO_Solver_tensor_networks.ipynb
```

Linux/Bash:

```bash
python3.12 -m venv .venv-notebook
.venv-notebook/bin/python -m pip install numpy matplotlib tqdm dimod ortools notebook
.venv-notebook/bin/python -m pip check
.venv-notebook/bin/python -m notebook Tensor_QUDO_Solver_tensor_networks.ipynb
```

Select the notebook environment's kernel and review the cells in order.
Start with a small example rather than a full benchmark. Preserve the
versioned notebooks, figures and results; save any new measurements in a
separate copy and fresh output location. Record the source revision, resolved
versions, inputs, parameters and seeds. Stop Jupyter with Ctrl+C.

### Readiness checks

For developers, install the existing development requirements into the
application environment and run the repository's tests:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The instructions were checked against paths, dependency declarations, app
controls and CI configuration. A fresh installation, interactive test and
full notebook reproduction have not been independently executed for this
documentation change.

---

## 📊 Experiments

The notebook includes empirical experiments to evaluate:

* Runtime scaling with number of variables $N$
* Runtime scaling with variable dimension $D$
* Performance against Google OR-Tools and D-Wave `dimod` solvers
* Dependence of solution quality on the decay parameter $\tau$

---

## 📄 Reference

If you use this code, please cite:

```
@article{mataali2023polynomial,
  title={Polynomial-time Solver of Tridiagonal QUBO, QUDO and Tensor QUDO Problems with Tensor Networks},
  author={Mata Ali, Alejandro and Perez Delgado, Iñigo and Ristol Roura, Marina and Moreno Fdez. de Leceta, Aitor},
  journal={arXiv preprint arXiv:2309.10509},
  year={2023}
}
```

---

## 📬 Contact

* Alejandro Mata Ali: [alejandro.mata.ali@gmail.com](mailto:alejandro.mata.ali@gmail.com)

---

## 🧩 Acknowledgments

This research was supported by the **Q4Real project (Quantum Computing for Real Industries)** under HAZITEK 2022, grant number ZE-2022/00033.

---

## License

Software in this repository (source code, notebook, and Streamlit app) is licensed under the [MIT License](LICENSE).

The PDF manuscript `Polynomial_time_Solver_of_Tridiagonal_QUBO__QUDO_and_Tensor_QUDO_problems_with_Tensor_Networks.pdf` is **not** under the MIT License; it remains under the authors’ copyright and applicable arXiv/publisher terms for [arXiv:2309.10509](https://arxiv.org/abs/2309.10509). See [NOTICE](NOTICE).

Third-party dependency licenses: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Citation metadata: [CITATION.cff](CITATION.cff).