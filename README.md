# optimModels
optimModels created by Sara Correia - https://pypi.org/project/optimModels/
Modified by Andre Fonseca to show over time concentrations and fluxes in simulation solution - https://github.com/andrepacofonseca/optimModels

Refactored by Felipe Costa to work with most recent Python version (Currently 3.14+).

## Scope

optimModels focuses on the simulation and strain optimization of **kinetic models**
(`load_kinetic_model`, `kinetic_simulation`, `kinetic_strain_optim`).

Support for stoichiometric (CBM), GECKO and community models is kept in
`optimModels.experimental`. It is **untested and has known bugs**. Old import
paths for it still work but are deprecated; see [MIGRATION.md](MIGRATION.md) for
how to update them.

## Installation

### Prerequisites
- **Python 3.12+**
- **Git**

### Install from GitHub
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install git+https://github.com/fxcosta-phd/optimModels2.git
```

### Local Development Installation
```bash
git clone https://github.com/fxcosta-phd/optimModels2.git
cd optimModels2

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -e ".[dev]"
pytest
```
