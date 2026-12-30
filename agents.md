# Copper - AI Agent Documentation

## Project Overview

**Copper** is a building energy simulation performance curve generator for HVAC (heating, ventilation, and air-conditioning) equipment. It uses genetic algorithms to modify existing or aggregated performance curves to match specific design characteristics including full and part load energy performance metrics.

- **Primary Language**: Python (3.10+)
- **Package Manager**: Poetry (also supports pip via requirements.txt)
- **License**: Open source (see LICENSE.md)
- **Organization**: Pacific Northwest National Laboratory (PNNL)
- **Purpose**: Generate simulation-ready performance curves for building energy modeling software (EnergyPlus, DOE-2)

## Project Structure

```
copper/
├── copper/                      # Main package directory
│   ├── __init__.py             # Package initialization, imports main classes
│   ├── chiller.py              # Chiller equipment class and calculations
│   ├── unitarydirectexpansion.py  # Unitary DX equipment (air conditioners, heat pumps)
│   ├── equipment.py            # Base equipment class
│   ├── generator.py            # Genetic algorithm curve generator
│   ├── curves.py               # Performance curve classes and operations
│   ├── library.py              # Curve library management
│   ├── schema.py               # JSON schema validation
│   ├── units.py                # Unit conversion utilities
│   ├── helpers.py              # Helper functions
│   ├── i_o_process.py          # Placeholder (no functionality yet)
│   ├── cli.py                  # Command-line interface
│   ├── constants.py            # Project constants
│   ├── exceptions.py           # Custom exceptions
│   └── data/                   # JSON libraries of performance curves
├── tests/                       # Unit tests
├── docs/                        # Documentation source
├── pyproject.toml              # Poetry configuration
└── requirements.txt            # Pip dependencies
```

## Core Concepts

### 1. Equipment Types
- **Chiller**: Water-cooled or air-cooled chillers with various compressor types
- **UnitaryDirectExpansion**: Packaged air conditioners and heat pumps

### 2. Performance Curves
Performance curves are mathematical representations of equipment efficiency at various operating conditions:
- **cap-f-t**: Capacity as a function of temperature
- **eir-f-t**: Energy Input Ratio as a function of temperature
- **eir-f-plr**: Energy Input Ratio as a function of Part Load Ratio
- **cap-f-ff**: Capacity as a function of flow fraction
- **eir-f-ff**: EIR as a function of flow fraction
- **plf-f-plr**: Part Load Fraction as a function of Part Load Ratio

### 3. Curve Types
- **linear**: 2 coefficients
- **quad** (quadratic): 3 coefficients
- **cubic**: 4 coefficients
- **bi_quad** (bi-quadratic): 6 coefficients
- **bi_cub** (bi-cubic): 10 coefficients

### 4. Generation Methods
- **best_match**: Find the single best matching curve from library. Library capacities and efficiencies are compared at the rated conditions of the equipment, then the selected curves are all scaled to 1.0 at these conditions (their shape does not change). Curves supplied with `base_curves` are not scaled
- **nearest_neighbor**: Aggregate N nearest neighbors with weighted averaging
- **weighted_average**: Weighted average of all library curves

These methods only select the starting (base) curves. The genetic algorithm is not a `method` value: it always runs afterwards to match the performance targets, unless `generate_set_of_curves(agg_only=True)` is used. Base curves can also be supplied directly with `base_curves`.

## Key Classes

### Equipment Hierarchy
```
Equipment (base class)
├── Chiller
└── UnitaryDirectExpansion
```

### Main Classes
- **Equipment**: Base class for all HVAC equipment
- **Chiller**: Chiller-specific calculations and curve generation
- **UnitaryDirectExpansion**: DX equipment calculations
- **Generator**: Genetic algorithm implementation for curve optimization
- **Curve**: Individual performance curve representation
- **SetofCurves**: Collection of curves for one piece of equipment
- **SetsofCurves**: Multiple sets for aggregation
- **Library**: Manages curve libraries (JSON files)
- **Schema**: Validates input JSON files

## Naming Conventions

### Variables
- **ref_cap**: Reference capacity
- **full_eff**: Full load efficiency
- **part_eff**: Part load efficiency (IPLV for chillers, IEER for DX)
- **eir**: Energy Input Ratio (inverse of COP)
- **cop**: Coefficient of Performance
- **plr**: Part Load Ratio
- **lwt**: Leaving Water Temperature
- **ect**: Entering Condenser Temperature
- **lct**: Leaving Condenser Temperature
- **aew**: Air Entering Wet-bulb
- **aed**: Air Entering Dry-bulb

### Efficiency Units
- **kW/ton**: Kilowatts per ton of cooling
- **cop**: Coefficient of Performance
- **eer**: Energy Efficiency Ratio
- **eir**: Energy Input Ratio

IEER and IPLV are part load metrics, not units. Express them in one of the units above (e.g., an IEER with `part_eff_unit="eer"`). `Units` returns values with an unrecognized efficiency unit unconverted, without raising an error.

### File Naming
- Test files: `test_*.py`
- Data files: `*_curves.json` for curve libraries. The curves of each entry are stored in a list (`set_of_curves`), and identified by `out_var` and `speed` ("1" if not specified). `Library` converts entries with curves stored by name (previous format) when loading them

## Common Workflows

### 1. Generate Chiller Curves
```python
from copper import Chiller, Generator

# Define chiller
chiller = Chiller(
    ref_cap=500,                    # Reference capacity
    ref_cap_unit="ton",
    full_eff=0.56,                  # Full load efficiency
    full_eff_unit="kW/ton",
    part_eff=0.52,                  # Part load efficiency (IPLV)
    part_eff_unit="kW/ton",
    compressor_type="centrifugal",
    condenser_type="water",
    compressor_speed="variable"
)

# Generate curves
gen = Generator(chiller, method="nearest_neighbor")
gen.generate_set_of_curves()
```

### 2. Generate DX Equipment Curves
```python
from copper import UnitaryDirectExpansion, Generator

# Define equipment
dx = UnitaryDirectExpansion(
    ref_net_cap=35000,              # Net cooling capacity in Watts
    ref_cap_unit="W",
    full_eff=11.55,                 # Full load EER
    full_eff_unit="eer",
    part_eff=14.8,                  # IEER
    part_eff_unit="eer",
    compressor_type="scroll"
)

# Generate curves
gen = Generator(dx, method="weighted_average")
gen.generate_set_of_curves()
```

### 3. Using CLI
```bash
copper run input.json
```

## Important Implementation Details

### Genetic Algorithm Parameters
- **pop_size**: Population size (default: 100)
- **max_gen**: Maximum generations (default: 300)
- **tol**: Tolerance for target matching (default: 0.005 for `Generator`, 0.0025 for `Equipment.generate_set_of_curves()`)
- **retain**: Fraction of best performers to retain (default: 0.2)
- **mutate**: Mutation probability (default: 0.95)
- **random_select**: Random selection probability (default: 0.1)
- **vars**: Output variables of the curves to modify, e.g. `["eir-f-t"]` (default: only `eir-f-t` for DX equipment, all curves for chillers)
- **max_restart**: Number of restarts allowed when `max_gen` is reached (default: None, no restart)
- **random_seed**: Integer seed for reproducible results (default: None)

### Chiller Models
- **ect_lwt**: DOE-2 model (Entering Condenser Temp, Leaving Water Temp)
- **lct_lwt**: Reformulated EIR model (Leaving Condenser Temp, Leaving Water Temp)

### DX Models
- **simplified_bf**: Simplified bypass factor model (currently only supported model)

### Rating Standards
- **ahri_550/590** (IP) and **ahri_551/591** (SI): Air-cooled and water-cooled chillers
- **ahri_340/360** (IP) and **ahri_341/361** (SI): Unitary air conditioners and heat pumps

## Dependencies

### Core
- **numpy**: Numerical operations
- **pandas**: Data manipulation
- **scipy**: Optimization algorithms
- **statsmodels**: Statistical modeling
- **matplotlib**: Plotting

### Domain-Specific
- **CoolProp**: Thermodynamic properties of fluids
- **click**: CLI framework
- **jsonschema**: JSON validation

## Testing

- Tests located in `tests/` directory
- Run tests: `pytest tests/`
- Test coverage: Use `coverage` package
- Each module has corresponding test file (e.g., `chiller.py` → `test_chiller.py`)

## Input/Output

### Input Formats
- **JSON**: Primary input format for CLI and programmatic use
- **Python objects**: Direct instantiation of equipment classes

### Output Formats
- **JSON**: Curve coefficients and metadata
- **CSV**: Tabular curve data
- **IDF**: EnergyPlus Input Data File format, SI units only
- **INP**: DOE-2 `CURVE-FIT` commands, IP units only. Bi-cubic curves (`eir-f-plr` of `lct_lwt` chillers) are not supported. A warning is logged for curve names longer than 32 characters

Curves are in SI units (deg. C). JSON and CSV files can be exported in IP units (`units` in `export()`, `export_units` in `generate_set_of_curves()`). The formats and units allowed are in `EXPORT_UNITS` (`constants.py`)

## Error Handling

- Extensive validation of input parameters
- Schema validation for JSON inputs
- Logging throughout (`logging` module)
- Assertions for critical parameters (compressor type, model type, etc.)

## Conventions for AI Agents

### When Modifying Code
1. **Maintain backward compatibility** - This is a library used by others
2. **Add tests** for new functionality in `tests/`
3. **Update documentation** if adding new features
4. **Follow existing patterns** - Look at similar equipment types for guidance
5. **Validate inputs** - Equipment parameters must be physically reasonable
6. **Use logging** - Don't print, use `logging.info()`, `logging.error()`, etc.

### When Adding New Equipment
1. Inherit from `Equipment` base class
2. Implement required methods: `calc_rated_eff()`, `get_rated_temperatures()`, `get_lib_and_filters()`
3. Define curve types in `get_ranges()`
4. Set the class attributes `ref_cap_var` (needed by `best_match`), `default_vars`, and `gradient_signs`
5. List the inputs that should not be read from the library in `lib_ignored_fields`; all other inputs, except the curves and the part load efficiency ones, must be in every library entry. Set `recalculate_lib_part_eff` to `False` to keep the part load efficiencies from the library
6. If needed, override `set_curve_ref_attributes()`, `get_curve_ref_values()`, and `update_curves_ref_data()`
7. Add library file in `copper/data/`
8. Update `equipment_references.json` with rating standards

Keep equipment specific logic in the equipment classes: `curves.py`, `generator.py`, and `library.py` should not check the type of equipment.

### When Debugging
1. Check `logging` output - extensive logging throughout
2. Validate JSON inputs with Schema
3. Check curve normalization at reference conditions
4. Verify unit conversions (use `Units` class)
5. Check genetic algorithm convergence (increase `max_gen` if needed)

### Common Pitfalls
- **Units**: Always use the `Units` class for conversions, never manual conversion
- **Reference conditions**: Curves must normalize to 1.0 at reference conditions
- **COP vs EIR**: Remember EIR = 1/COP
- **Gross vs Net capacity**: DX equipment has both (difference is fan power)
- **Net efficiency**: DX `full_eff` and `part_eff` are net efficiencies (indoor fan included). Chillers have no net/gross distinction. Inputs, defaults, and assumptions are documented in `docs/source/Inputs and Assumptions.rst`, update it when inputs change
- **DX efficiency units**: `full_eff_unit` and `part_eff_unit` can differ. If `part_eff_unit` is not specified, `part_eff` is assumed to be in `full_eff_unit`. This also applies to chillers
- **Missing part load efficiency**: Generating curves without `part_eff` raises a `ValueError`, unless `agg_only=True`
- **DX fan and control power**: Converted to kW when the equipment is created, `indoor_fan_power_unit` is always `kW` afterwards
- **CLI schemas**: Keep the `method` values in `copper/data/schema/` in sync with the ones supported by `Generator`
- **Curve selection units**: Target efficiencies in `misc_attr` must be in COP. `nearest_neighbor_sort()` converts the library efficiencies to COP before comparing them
- **DX library speeds**: `get_lib_and_filters()` only keeps the library equipment with the highest number of speeds (`nb_speeds`, determined when the library is loaded) that does not exceed the number of stages of the unit. Stages without curves use the ones of the closest lower stage
- **DX ratings**: Capacity modifiers apply to the gross capacity; the fan power is then subtracted to get the net capacity
- **Aggregation index**: The index of the data frame returned by `nearest_neighbor_sort()` is the index of the sets of curves, do not reset it. Curves for different speeds are aggregated separately
- **DX capacity curves**: Adding `cap-f-t` to `vars` makes it harder to match the targets. Candidates without enough capacity to be rated raise `InsufficientCapacityError` in `calc_rated_eff()`, and the generator ranks them last
- **Curve coefficients**: Use 1-based indexing (coeff1, coeff2, etc.)

## Configuration Files

- **pyproject.toml**: Poetry configuration, defines package metadata and dependencies
- **requirements.txt**: Pip-compatible dependency list

## Key Algorithms

### Genetic Algorithm Flow
1. Generate initial population by randomly modifying base curves
2. Calculate fitness: relative errors beyond the tolerance (efficiency targets, and normalization when several types of curves are modified), plus a small penalty for differences from the base curves and a large one for non-physical (zero or negative) values
3. Select best performers; the best one is always kept as is
4. Mutation and crossover to create new generation, for one randomly selected speed at a time when there are curves for several speeds; half of the mutations maintain the output of the curve at reference conditions
5. Repeat until targets are met (efficiencies, and normalization when capacity curves or several types of curves are modified) or max generations reached

### Curve Aggregation
1. Find similar equipment in library using filters
2. Calculate distance/similarity metrics
3. Weight curves by similarity
4. Aggregate coefficients using weighted average

## Documentation

- **Source**: `docs/` directory (reStructuredText)
- **Built**: `sphinx-build docs/source build` (HTML; `build/` is generated and not tracked; CI deploys it from `develop`)
- **Hosted**: https://pnnl.github.io/copper/
- **Includes**: API docs, tutorials, examples, methodology

## Web Application

- **URL**: https://copper.pnnl.gov/
- Provides GUI access to Copper functionality

---

**Last Updated**: 2026-12-28
**For Questions**: Open an issue on GitHub or see documentation at https://pnnl.github.io/copper/
