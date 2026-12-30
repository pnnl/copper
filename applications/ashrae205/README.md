# ASHRAE Standard 205 Performance Maps

This example uses Copper to generate performance curves for a unitary air conditioner, and converts them to an ASHRAE Standard 205 (RS0004) performance map.

## Setup

[Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/) are required. From the Copper repository, install [Toolkit 205](https://github.com/open205/toolkit-205), which validates and converts the performance map, then install Copper in the same environment:

```bash
git clone --recurse-submodules https://github.com/open205/toolkit-205.git ../toolkit-205
cd ../toolkit-205
uv sync
uv run doit build_schema
uv pip install ../copper psychrolib
```

## Usage

Edit the inputs at the top of `main.py`, then run it from the `toolkit-205` folder:

```bash
uv run python ../copper/applications/ashrae205/main.py
```

The script generates the performance curves, then creates and validates the performance map. The results are saved in `applications/ashrae205/output`, in JSON and XLSX formats.

## Assumptions

- The capacity and efficiencies specified are net values. The performance map contains gross values, which exclude the indoor fan.
- The sensible heat ratio is the same at all conditions.
- The curves are not extrapolated: their value at the closest limit is used for conditions beyond their range.
- The rest of the data, such as the product information and standby power, comes from `DX-Constant-Efficiency.RS0004.a205.json` and should be updated for actual products.
