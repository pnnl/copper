"""
Generate performance curves for a unitary air conditioner using Copper, and convert them
to an ASHRAE Standard 205 (RS0004) performance map.
"""

import itertools
import json
from pathlib import Path

import copper as cp
import psychrolib
import tk205

# Inputs
NAME = "unitary_air_conditioner"
NET_CAPACITY = 792  # kBtu/h
EER = 9.86  # Net full load efficiency
IEER = 12.5  # Net part load efficiency
INDOOR_FAN_POWER = 11.19  # kW
AIR_FLOW = 400  # cfm/ton
SENSIBLE_HEAT_RATIO = 0.7
COMPRESSOR_STAGES = [0.5, 1.0]  # Capacity ratios, from lowest to highest
DEGRADATION_COEFFICIENT = 0.15

# Operating conditions included in the performance map
OUTDOOR_TEMPERATURES = [10, 20, 30, 35, 40]  # deg. C
INDOOR_TEMPERATURES = [20, 25, 30]  # deg. C
RELATIVE_HUMIDITIES = [0.2, 0.4, 0.6, 0.8]
FLOW_FRACTIONS = [0.5, 0.75, 1.0]
PRESSURES = [81273, 101325]  # Pa

FOLDER = Path(__file__).resolve().parent
TEMPLATE = FOLDER / "DX-Constant-Efficiency.RS0004.a205.json"
OUTPUT_FOLDER = FOLDER / "output"

CFM_TO_M3_PER_S = 0.000471947
AIR_DENSITY = 1.204  # kg/m3, standard air
KELVIN = 273.15


def generate_curves():
    """Define the air conditioner and generate its performance curves."""
    dx = cp.UnitaryDirectExpansion(
        compressor_type="scroll",
        ref_net_cap=NET_CAPACITY,
        ref_cap_unit="kbtu/h",
        full_eff=EER,
        full_eff_unit="eer",
        part_eff=IEER,
        part_eff_unit="eer",
        indoor_fan_power=INDOOR_FAN_POWER,
        indoor_fan_power_unit="kW",
        indoor_fan_speeds=2,
        compressor_stages=COMPRESSOR_STAGES,
        degradation_coefficient=DEGRADATION_COEFFICIENT,
    )
    if not dx.generate_set_of_curves(
        method="nearest_neighbor", num_nearest_neighbors=5, tol=0.0005, random_seed=1
    ):
        raise RuntimeError("Copper could not generate curves matching the inputs.")

    # Do not use the curves beyond the conditions that they are applicable to
    ranges = dx.get_ranges()
    for curve in dx.set_of_curves:
        limits = ranges[curve.out_var]["vars_range"]
        curve.x_min, curve.x_max = limits[0]
        if len(limits) > 1:
            curve.y_min, curve.y_max = limits[1]
    return dx


def create_performance_map(dx):
    """Calculate the gross performance of the air conditioner at all conditions."""
    # Convert the net full load efficiency to a gross energy input ratio
    cop = cp.Units(dx.full_eff, dx.full_eff_unit).conversion("cop")
    gross_eir = (dx.ref_net_cap / cop - dx.indoor_fan_power) / dx.ref_gross_cap

    capacity_ton = cp.Units(dx.ref_net_cap, "kW").conversion("ton")
    mass_flow = capacity_ton * AIR_FLOW * CFM_TO_M3_PER_S * AIR_DENSITY

    stages = range(1, len(dx.compressor_stages) + 1)
    grid = {
        "outdoor_coil_entering_dry_bulb_temperature": [
            t + KELVIN for t in OUTDOOR_TEMPERATURES
        ],
        "indoor_coil_entering_relative_humidity": RELATIVE_HUMIDITIES,
        "indoor_coil_entering_dry_bulb_temperature": [
            t + KELVIN for t in INDOOR_TEMPERATURES
        ],
        "indoor_coil_air_mass_flow_rate": [f * mass_flow for f in FLOW_FRACTIONS],
        "compressor_sequence_number": list(stages),
        "ambient_absolute_air_pressure": PRESSURES,
    }
    lookup = {
        "gross_total_capacity": [],
        "gross_sensible_capacity": [],
        "gross_power": [],
        "operation_state": [],
    }

    curves = dx.get_dx_curves()
    # Same order as the grid variables
    for outdoor_db, humidity, indoor_db, flow, stage, pressure in itertools.product(
        OUTDOOR_TEMPERATURES,
        RELATIVE_HUMIDITIES,
        INDOOR_TEMPERATURES,
        FLOW_FRACTIONS,
        stages,
        PRESSURES,
    ):
        indoor_wb = psychrolib.GetTWetBulbFromRelHum(indoor_db, humidity, pressure)
        stage_curves = curves[str(stage)]
        capacity = (
            dx.ref_gross_cap
            * 1000
            * dx.compressor_stages[stage - 1]
            * stage_curves["cap-f-t"].evaluate(indoor_wb, outdoor_db)
            * stage_curves["cap-f-ff"].evaluate(flow, 0)
        )
        power = (
            capacity
            * gross_eir
            * stage_curves["eir-f-t"].evaluate(indoor_wb, outdoor_db)
            * stage_curves["eir-f-ff"].evaluate(flow, 0)
        )
        lookup["gross_total_capacity"].append(capacity)
        lookup["gross_sensible_capacity"].append(capacity * SENSIBLE_HEAT_RATIO)
        lookup["gross_power"].append(power)
        lookup["operation_state"].append("NORMAL")

    return {"grid_variables": grid, "lookup_variables": lookup}


def main():
    psychrolib.SetUnitSystem(psychrolib.SI)
    dx = generate_curves()

    data = json.loads(TEMPLATE.read_text())
    data["performance"]["cycling_degradation_coefficient"] = DEGRADATION_COEFFICIENT
    data["performance"]["performance_map_cooling"] = create_performance_map(dx)

    OUTPUT_FOLDER.mkdir(exist_ok=True)
    json_file = OUTPUT_FOLDER / f"{NAME}.json"
    json_file.write_text(json.dumps(data, indent=4))

    # An error is raised if the file is not valid
    tk205.validate(str(json_file))
    tk205.translate(str(json_file), str(json_file.with_suffix(".xlsx")))
    print(f"Performance map saved in {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
