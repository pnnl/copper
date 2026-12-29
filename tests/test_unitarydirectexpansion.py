from unittest import TestCase

import copper as cp
from copper.exceptions import InsufficientCapacityError
from copper.units import Units
import pickle as pkl
import numpy as np
import CoolProp.CoolProp as CP
import os
import copy

location = os.path.dirname(os.path.realpath(__file__))
DX_lib = os.path.join(location, "../copper/data", "unitarydirectexpansion_curves.json")


class UnitaryDirectExpansion(TestCase):
    # Load curve library
    lib = cp.Library(path=DX_lib)

    # Define equipment characteristics
    dx_unit_dft = cp.UnitaryDirectExpansion(
        compressor_type="scroll",
        condenser_type="air",
        compressor_speed="constant",
        ref_cap_unit="W",
        ref_gross_cap=471000,
        full_eff=5.89,
        full_eff_unit="cop",
        part_eff_ref_std="ahri_340/360",
        model="simplified_bf",
        sim_engine="energyplus",
        compressor_stages=[1.0],
        control_power={},
        set_of_curves=lib.get_set_of_curves_by_name("D208122216").curves,
    )

    def test_calc_eff_ect(self):
        ieer = round(
            self.dx_unit_dft.calc_rated_eff(unit="cop", output_report=False), 1
        )
        self.assertTrue(5.8 == ieer, f"{ieer} is different than 5.8")

    def test_calc_rated_eff_units(self):
        # The requested unit is used even if it is different from the full load efficiency unit
        for full_eff, full_eff_unit in [(3.5, "cop"), (11.94, "eer")]:
            dx = cp.UnitaryDirectExpansion(
                compressor_type="scroll",
                ref_gross_cap=471000,
                full_eff=full_eff,
                full_eff_unit=full_eff_unit,
                set_of_curves=self.lib.get_set_of_curves_by_name("D208122216").curves,
            )
            for eff_type in ["full", "part"]:
                cop = dx.calc_rated_eff(eff_type=eff_type, unit="cop")
                for unit in ["eer", "eir", "kW/ton"]:
                    self.assertAlmostEqual(
                        dx.calc_rated_eff(eff_type=eff_type, unit=unit),
                        cp.Units(value=cop, unit="cop").conversion(new_unit=unit),
                    )
                # IEER values are expressed in EER
                self.assertAlmostEqual(
                    dx.calc_rated_eff(eff_type=eff_type, unit="ieer"),
                    dx.calc_rated_eff(eff_type=eff_type, unit="eer"),
                )
                # Default to the full load efficiency unit when not specified
                self.assertAlmostEqual(
                    dx.calc_rated_eff(eff_type=eff_type, unit=""),
                    dx.calc_rated_eff(eff_type=eff_type, unit=full_eff_unit),
                )

    @staticmethod
    def _unit_to_generate(**kwargs):
        return cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            ref_net_cap=35000,
            full_eff=11.55,
            full_eff_unit="eer",
            part_eff=14.8,
            part_eff_unit="eer",
            **kwargs,
        )

    def test_eir_modifier_applied_once(self):
        # The EIR modifier should be proportional to the compressor and condenser power
        dx = self._unit_to_generate(
            set_of_curves=self.lib.get_set_of_curves_by_name("D208122216").curves
        )
        eir_f_t = [c for c in dx.set_of_curves if c.out_var == "eir-f-t"][0]

        def power():
            cop = dx.calc_rated_eff("full", "cop", apply_modifiers_at_full_load=True)
            curves = dx.get_dx_curves()["1"]
            cap = (
                dx.ref_gross_cap
                * curves["cap-f-t"].evaluate(dx.aew, dx.ect)
                * curves["cap-f-ff"].evaluate(1, 1)
            )
            return (cap - dx.indoor_fan_power) / cop - dx.indoor_fan_power

        initial_power = power()
        for idx in range(1, eir_f_t.nb_coeffs() + 1):
            coeff = f"coeff{idx}"
            setattr(eir_f_t, coeff, getattr(eir_f_t, coeff) * 1.1)
        self.assertAlmostEqual(power() / initial_power, 1.1, places=3)

    def test_generation_default_vars(self):
        for compressor_stages in [[], [0.5, 1.0]]:
            dx = self._unit_to_generate(compressor_stages=compressor_stages)
            set_of_curves = dx.generate_set_of_curves(
                method="weighted_average", tol=0.01, random_seed=1
            )
            self.assertIsNotNone(set_of_curves)
            for curve in set_of_curves:
                # Curves are normalized
                self.assertAlmostEqual(curve.get_out_reference(dx), 1.0, delta=0.03)
                # The energy input ratio is positive at all rating temperatures
                if curve.out_var == "eir-f-t":
                    for temperature in [18.3, 20.0, 27.5, 35.0]:
                        self.assertGreater(curve.evaluate(dx.aew, temperature), 0)

    def test_insufficient_capacity(self):
        for compressor_stages in [[], [0.5, 1.0]]:
            dx = self._unit_to_generate(compressor_stages=compressor_stages)
            gen = cp.Generator(dx, method="weighted_average")
            gen.generate_set_of_curves(agg_only=True)
            good = gen.set_of_base_curves
            bad = copy.deepcopy(good)
            for curve in bad.curves:
                if curve.out_var == "cap-f-t":
                    for idx in range(1, curve.nb_coeffs() + 1):
                        coeff = f"coeff{idx}"
                        setattr(curve, coeff, getattr(curve, coeff) * 0.3)

            # The rating calculation fails explicitly
            dx.set_of_curves = bad.curves
            with self.assertRaises(InsufficientCapacityError):
                dx.calc_rated_eff("part", "eer", apply_modifiers_at_full_load=True)

            # The generator ranks the set of curves last instead of failing
            gen.target, gen.full_eff = dx.part_eff, dx.full_eff
            self.assertFalse(gen.is_target_met())
            self.assertIs(gen.fitness_scale_grading([bad, good])[-1], bad)
            self.assertEqual(len(gen.calc_fit([bad, bad])), 2)

    def test_generation_mixed_units(self):
        # Same targets, expressed using different units
        full_eer, part_eer, tol = 11.55, 14.8, 0.01
        for full_eff_unit, part_eff_unit in [("cop", "eer"), ("eer", "cop")]:
            dx = cp.UnitaryDirectExpansion(
                compressor_type="scroll",
                ref_net_cap=35000,
                full_eff=cp.Units(full_eer, "eer").conversion(full_eff_unit),
                full_eff_unit=full_eff_unit,
                part_eff=cp.Units(part_eer, "eer").conversion(part_eff_unit),
                part_eff_unit=part_eff_unit,
            )
            set_of_curves = dx.generate_set_of_curves(
                method="weighted_average",
                tol=tol,
                vars=["eir-f-t"],
                random_seed=1,
            )
            self.assertIsNotNone(set_of_curves)
            for eff_type, target in [("full", full_eer), ("part", part_eer)]:
                eff = dx.calc_rated_eff(
                    eff_type=eff_type, unit="cop", apply_modifiers_at_full_load=True
                )
                eff = cp.Units(eff, "cop").conversion("eer")
                self.assertLessEqual(abs(eff / target - 1), tol + 1e-6)

    def test_curve_selection_units(self):
        """The curves selected should be the closest ones, regardless of the efficiency units."""
        eer_per_cop = 3.412141633
        eff_inputs = [
            {
                "full_eff": 11.55,
                "full_eff_unit": "eer",
                "part_eff": 14.8,
                "part_eff_unit": "eer",
            },
            {
                "full_eff": 11.55 / eer_per_cop,
                "full_eff_unit": "cop",
                "part_eff": 14.8 / eer_per_cop,
                "part_eff_unit": "cop",
            },
            {
                "full_eff": 11.55 / eer_per_cop,
                "full_eff_unit": "cop",
                "part_eff": 14.8,
                "part_eff_unit": "ieer",
            },
            # No part load efficiency unit: same unit as the full load efficiency
            {"full_eff": 11.55, "full_eff_unit": "eer", "part_eff": 14.8},
        ]

        selections = []
        for eff_input in eff_inputs:
            dx = cp.UnitaryDirectExpansion(
                compressor_type="scroll",
                condenser_type="air",
                compressor_speed="constant",
                ref_cap_unit="W",
                ref_net_cap=35000,
                part_eff_ref_std="ahri_340/360",
                model="simplified_bf",
                sim_engine="energyplus",
                **eff_input,
            )
            seed_curves = dx.get_seed_curves()
            df, _ = seed_curves.nearest_neighbor_sort(target_attr=dx.misc_attr, N=10)
            selections.append(df)

            # Library efficiencies are in EER, the target and
            # the selected units should be in COP
            self.assertAlmostEqual(dx.misc_attr["full_eff"], 11.55 / eer_per_cop)
            self.assertAlmostEqual(dx.misc_attr["part_eff"], 14.8 / eer_per_cop)
            self.assertLess(df["full_eff"].max(), 5.0)

        for df in selections[1:]:
            self.assertEqual(list(df["name"]), list(selections[0]["name"]))

        # The selected units should be closer to the target than the other ones
        df, _ = seed_curves.nearest_neighbor_sort(target_attr=dx.misc_attr)
        others = df[~df["name"].isin(selections[0]["name"])]
        for eff in ["full_eff", "part_eff"]:
            target = dx.misc_attr[eff]
            self.assertLess(
                (selections[0][eff] - target).abs().mean(),
                (others[eff] - target).abs().mean(),
            )

    def test_aggregation_reference_values(self):
        """The library curves should be normalized at rated conditions during the aggregation."""
        dx = cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            ref_net_cap=35000,
            full_eff=11.55,
            full_eff_unit="eer",
            part_eff=14.8,
            part_eff_unit="eer",
        )
        seed_curves = dx.get_seed_curves()
        seed_curves.get_aggregated_set_of_curves(
            ranges=dx.ranges, misc_attr=dx.misc_attr, method="weighted_average"
        )
        for set_of_curves in seed_curves.sets_of_curves:
            for curve in set_of_curves.curves:
                if "f-t" in curve.out_var:
                    ref_values = (dx.aew, dx.ect)
                else:
                    ref_values = (1.0, 0.0)
                self.assertEqual((curve.ref_x, curve.ref_y), ref_values)

        # Curves for the different speeds use the same reference values
        curve = cp.Curve(eqp=dx, c_type="bi_quad")
        curve.out_var = "eir-f-t_2"
        self.assertEqual(dx.get_curve_ref_values(curve), [dx.aew, dx.ect])

    def test_library_speed_filter(self):
        """The library equipment should not have more speeds than the unit."""
        # The library includes equipment with 1, 3, 4, 5, and 7 speeds
        for nb_stages, nb_speeds in [(1, 1), (2, 1), (3, 3), (4, 4), (5, 5), (6, 5)]:
            stages = [(i + 1) / nb_stages for i in range(nb_stages)]
            for method in ["best_match", "nearest_neighbor", "weighted_average"]:
                with self.subTest(nb_stages=nb_stages, method=method):
                    dx = self._unit_to_generate(compressor_stages=stages)
                    gen = cp.Generator(dx, method=method)
                    base_curves = gen.generate_set_of_curves(agg_only=True)[0].curves
                    speeds = {
                        int(c.speed) for c in base_curves if c.out_var == "eir-f-t"
                    }
                    self.assertEqual(speeds, set(range(1, nb_speeds + 1)))
                    for curve in base_curves:
                        self.assertAlmostEqual(
                            float(curve.get_out_reference(dx)), 1.0, places=3
                        )

    def test_generation_multi_speed_library_curves(self):
        """The targets should be met when each stage has its own curves."""
        dx = cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            ref_net_cap=200000,
            full_eff=10,
            full_eff_unit="eer",
            part_eff=13.5,
            part_eff_unit="eer",
            compressor_stages=[0.2, 0.4, 0.6, 0.8, 1.0],
        )
        gen = cp.Generator(dx, method="best_match", random_seed=1)
        curves = gen.generate_set_of_curves()
        self.assertIsNotNone(curves)
        for curve in curves:
            if curve.out_var == "eir-f-t":
                self.assertLess(abs(curve.get_out_reference(dx) - 1), 0.0051)

    def test_stages_without_curves(self):
        """Stages without curves should use the curves of the closest lower stage."""
        dx = self._unit_to_generate(compressor_stages=[0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
        cp.Generator(dx, method="best_match").generate_set_of_curves(agg_only=True)
        curves = dx.get_dx_curves()
        self.assertEqual(int(curves["5"]["eir-f-t"].speed), 5)
        self.assertIs(curves["6"]["eir-f-t"], curves["5"]["eir-f-t"])

    def test_capacity_modifier_applied_once(self):
        """The efficiency at rated conditions is an input, it should not change with the capacity modifier."""
        dx = self._unit_to_generate(
            compressor_stages=[1.0], degradation_coefficient=0.0
        )
        cp.Generator(dx, method="best_match").generate_set_of_curves(agg_only=True)
        for curve in dx.set_of_curves:
            if curve.out_var == "cap-f-t":
                curve.scale(0.95)
        self.assertAlmostEqual(
            dx.calc_rated_eff("full", "eer", apply_modifiers_at_full_load=True),
            Units(dx.full_eff, dx.full_eff_unit).conversion("eer"),
            places=6,
        )

    def test_check_net_gross_capacity(self):
        # Check that the difference between the gross and net capacity is the indoor fan power
        assert round(
            cp.Units(
                value=self.dx_unit_dft.ref_gross_cap - self.dx_unit_dft.ref_net_cap,
                unit=self.dx_unit_dft.ref_cap_unit,
            ).conversion(new_unit="kW"),
            3,
        ) == round(self.dx_unit_dft.indoor_fan_power, 3)

        # Same check but with "ton" based capacity
        dx_unit_alt = cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            condenser_type="air",
            compressor_speed="constant",
            ref_cap_unit="ton",
            ref_gross_cap=2.5,
            full_eff=5.89,
            full_eff_unit="cop",
            part_eff_ref_std="ahri_340/360",
            model="simplified_bf",
            sim_engine="energyplus",
            set_of_curves=self.lib.get_set_of_curves_by_name("D208122216").curves,
        )
        assert round(
            cp.Units(
                value=dx_unit_alt.ref_gross_cap - dx_unit_alt.ref_net_cap,
                unit=dx_unit_alt.ref_cap_unit,
            ).conversion(new_unit="kW"),
            3,
        ) == round(dx_unit_alt.indoor_fan_power, 3)

    def test_indoor_fan_power_unit(self):
        # The results should not depend on the unit used to specify the fan power
        for capacity in [
            {"ref_net_cap": 35.0, "ref_cap_unit": "kW"},
            {"ref_gross_cap": 36.5, "ref_cap_unit": "kW"},
            {"ref_net_cap": 120.0, "ref_cap_unit": "kbtu/h"},
        ]:
            units = {}
            for power, unit in [(1.5, "kW"), (1500.0, "W")]:
                dx = cp.UnitaryDirectExpansion(
                    compressor_type="scroll",
                    full_eff=11.5,
                    full_eff_unit="eer",
                    part_eff=14.0,
                    part_eff_unit="eer",
                    indoor_fan_power=power,
                    indoor_fan_power_unit=unit,
                    **capacity,
                )
                dx.generate_set_of_curves(method="nearest_neighbor", agg_only=True)
                units[unit] = dx
            with self.subTest(capacity=capacity):
                for dx in units.values():
                    self.assertAlmostEqual(dx.ref_gross_cap - dx.ref_net_cap, 1.5)
                    self.assertAlmostEqual(dx.indoor_fan_power, 1.5)
                    self.assertEqual(dx.indoor_fan_power_unit, "kW")
                self.assertAlmostEqual(
                    units["W"].calc_rated_eff("full", "eer"), 11.5, places=4
                )
                self.assertAlmostEqual(
                    units["W"].calc_rated_eff("part", "eer"),
                    units["kW"].calc_rated_eff("part", "eer"),
                )

    def test_control_power_input_not_modified(self):
        # The same input can be used to define several units
        control_power = {"1": 50.0}
        for _ in range(2):
            dx = cp.UnitaryDirectExpansion(
                compressor_type="scroll",
                full_eff=11.5,
                full_eff_unit="eer",
                ref_net_cap=35000,
                control_power=control_power,
                control_power_unit="W",
            )
            self.assertAlmostEqual(dx.control_power["1"], 0.05)
        self.assertEqual(control_power, {"1": 50.0})

    def test_default_fan_power_capacity_units(self):
        # The default fan power should not depend on the unit of the gross capacity
        for unit in ["ton", "kW", "W", "kbtu/h", "btu/h"]:
            with self.subTest(unit=unit):
                dx = cp.UnitaryDirectExpansion(
                    compressor_type="scroll",
                    full_eff=11.5,
                    full_eff_unit="eer",
                    ref_gross_cap=Units(35.0, "kW").conversion(unit),
                    ref_cap_unit=unit,
                )
                net_cap_ton = Units(dx.ref_net_cap, "kW").conversion("ton")
                self.assertAlmostEqual(dx.ref_gross_cap, 35.0)
                self.assertAlmostEqual(
                    dx.indoor_fan_power, net_cap_ton * 400 * 0.365 / 1000
                )

    def test_fan_flow_fraction(self):
        dx = cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            full_eff=11.5,
            full_eff_unit="eer",
            ref_net_cap=35.0,
            ref_cap_unit="kW",
            indoor_fan_power=1.0,
            compressor_stages=[0.33, 0.66, 1.0],
            indoor_fan_speeds=3,
            indoor_fan_speeds_mapping={
                "1": {
                    "fan_flow_fraction": 0.5,
                    "fan_power_fraction": 0.2,
                    "compressor_stage": 1,
                },
                "2": {
                    "fan_flow_fraction": 0.75,
                    "fan_power_fraction": 0.45,
                    "compressor_stage": 2,
                },
                "3": {
                    "fan_flow_fraction": 1.0,
                    "fan_power_fraction": 1.0,
                    "compressor_stage": 3,
                },
            },
        )
        for stage, power, flow in [
            (1, 0.2, 0.5),
            (1.5, 0.325, 0.625),
            (2, 0.45, 0.75),
            (3, 1.0, 1.0),
        ]:
            with self.subTest(stage=stage):
                fan_power, flow_fraction = dx.calc_fan_power(stage, True)
                self.assertAlmostEqual(fan_power, power)
                self.assertAlmostEqual(flow_fraction, flow)

    def test_check_lib_ieer(self):
        # Get all curves from the library
        filters = [("eqp_type", "UnitaryDirectExpansion")]
        curves = self.lib.find_set_of_curves_from_lib(
            filters=filters, part_eff_flag=True
        )

        for i in range(len(curves)):
            # Get equipment from curves from the library
            eqp = curves[i].eqp

            # Assign a default PLF curve
            plf_f_plr = cp.Curve(eqp=eqp, c_type="linear")
            plf_f_plr.out_var = "plf-f-plr"
            plf_f_plr.type = "linear"
            plf_f_plr.coeff1 = 1 - eqp.degradation_coefficient * 1  # TODO: to revise
            plf_f_plr.coeff2 = eqp.degradation_coefficient * 1
            plf_f_plr.x_min = 0
            plf_f_plr.x_max = 1
            plf_f_plr.out_min = 0
            plf_f_plr.out_max = 1

            # Re-assigne curve to equipment
            eqp.set_of_curves = curves[i].curves
            eqp.set_of_curves.append(plf_f_plr)

            if eqp.ref_net_cap > 19.0:  # 90.1 requires two-speed fan above 65 kBtu/h
                eqp.indoor_fan_speeds = 2
                eqp.compressor_stages = [0.5, 1.0]
                eqp.stages = 2
                new_curves = copy.deepcopy(eqp.set_of_curves)
                for c in new_curves:
                    c.speed = 2
                eqp.set_of_curves += new_curves

            # Check that the IEER is always better than full load EER
            assert round(eqp.full_eff, 2) < round(
                eqp.calc_rated_eff(eff_type="part", unit="eer"), 2
            )

    def test_multi_speed(self):
        # Two-speed fan unit
        dx_unit_two_speed = self.dx_unit_dft
        dx_unit_two_speed.compressor_stages = [0.5, 1.0]
        dx_unit_two_speed.indoor_fan_speeds = 2
        assert (
            dx_unit_two_speed.calc_fan_power(compressor_stage=1)
            / dx_unit_two_speed.indoor_fan_power
            == 0.4
        )
        assert (
            dx_unit_two_speed.calc_fan_power(compressor_stage=2)
            / dx_unit_two_speed.indoor_fan_power
            == 1.0
        )
        assert (
            dx_unit_two_speed.calc_fan_power(compressor_stage=1.5)
            / dx_unit_two_speed.indoor_fan_power
            == 0.7
        )

        # Define equipment characteristics
        # Four-speed fan
        dx_unit_four_speed = self.dx_unit_dft
        dx_unit_four_speed.indoor_fan_speeds = 4
        dx_unit_four_speed.compressor_stages = [0.25, 0.5, 0.75, 1.0]
        dx_unit_four_speed.indoor_fan_speeds_mapping = {
            "1": {
                "fan_flow_fraction": 0.2,
                "fan_power_fraction": 0.15,
                "compressor_stage": 1,
            },
            "2": {
                "fan_flow_fraction": 0.45,
                "fan_power_fraction": 0.4,
                "compressor_stage": 2,
            },
            "3": {
                "fan_flow_fraction": 0.75,
                "fan_power_fraction": 0.7,
                "compressor_stage": 3,
            },
            "4": {
                "fan_flow_fraction": 1.0,
                "fan_power_fraction": 1.0,
                "compressor_stage": 4,
            },
        }
        assert (
            dx_unit_four_speed.calc_fan_power(compressor_stage=1)
            / dx_unit_four_speed.indoor_fan_power
            == 0.15
        )
        assert (
            dx_unit_four_speed.calc_fan_power(compressor_stage=2)
            / dx_unit_four_speed.indoor_fan_power
            == 0.4
        )
        assert (
            dx_unit_four_speed.calc_fan_power(compressor_stage=3)
            / dx_unit_four_speed.indoor_fan_power
            == 0.7
        )
        assert (
            round(
                dx_unit_four_speed.calc_fan_power(compressor_stage=4)
                / dx_unit_four_speed.indoor_fan_power,
                2,
            )
            == 1.0
        )
        assert (
            round(
                dx_unit_four_speed.calc_fan_power(compressor_stage=3.5)
                / dx_unit_four_speed.indoor_fan_power,
                2,
            )
            == 0.85
        )

    def test_multi_speed_with_curve(self):
        # Two-speed fan unit
        dx_unit_multi_speed = self.dx_unit_dft
        dx_unit_multi_speed.indoor_fan_curve = True
        dx_unit_multi_speed.indoor_fan_speeds = 2
        dx_unit_multi_speed.minimum_fan_power_fraction = 0.3
        assert (
            dx_unit_multi_speed.calc_fan_power(compressor_stage=1, flow_fraction=0.5)
            / dx_unit_multi_speed.indoor_fan_power
            == dx_unit_multi_speed.minimum_fan_power_fraction
        )
        assert (
            round(
                dx_unit_multi_speed.calc_fan_power(
                    compressor_stage=1, flow_fraction=1.0
                )
                / dx_unit_multi_speed.indoor_fan_power,
                2,
            )
            == 1.0
        )
        assert (
            dx_unit_multi_speed.calc_fan_power(compressor_stage=1, flow_fraction=0.75)
            / dx_unit_multi_speed.indoor_fan_power
            < 0.7
        )

    def test_generation(self):
        # Define equipment characteristics
        dx_unit = self.dx_unit_dft

        # Define targeted efficiency
        dx_unit.part_eff = 8.5

        # Define the base curves to be use as the starting point in the generation process
        base_curves = cp.SetofCurves()
        base_curves.curves = dx_unit.set_of_curves
        base_curves.eqp = dx_unit

        # Generate the curves
        set_of_curves = dx_unit.generate_set_of_curves(
            base_curves=[base_curves],
            tol=0.01,
            verbose=True,
            vars=["eir-f-t"],
            max_gen=300,
            max_restart=3,
        )

        # Check that all curves have been generated
        assert len(set_of_curves) == 5

    def test_generation_best_match(self):
        # Define equipment characteristics
        dx = cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            condenser_type="air",
            compressor_speed="constant",
            ref_cap_unit="ton",
            ref_gross_cap=8,
            full_eff=11.55,
            full_eff_unit="eer",
            part_eff=14.8,
            part_eff_ref_std="ahri_340/360",
            model="simplified_bf",
            sim_engine="energyplus",
        )
        # Generate the curves
        set_of_curves = dx.generate_set_of_curves(
            tol=0.05,
            verbose=True,
            method="best_match",
            num_nearest_neighbors=5,
            random_seed=1,
            vars=["eir-f-t"],
        )

        # Check that all curves have been generated
        assert len(set_of_curves) == 5

    def test_lib_default_props_dx(self):
        assert (
            self.lib.find_set_of_curves_from_lib()[0].eqp.__dict__["part_eff_ref_std"]
            == "ahri_340/360"
        )

    def test_model_type_error(self):
        lib = cp.Library(path=DX_lib)
        with self.assertLogs(level="ERROR") as log:
            with self.assertRaises(ValueError) as cm:
                DX = cp.UnitaryDirectExpansion(
                    compressor_type="scroll",
                    condenser_type="air",
                    compressor_speed="constant",
                    ref_gross_cap=471000,
                    full_eff=5.89,
                    full_eff_unit="cop",
                    part_eff_ref_std="ahri_340/360",
                    model="simplified",
                    sim_engine="energyplus",
                    set_of_curves=lib.get_set_of_curves_by_name("D208122216").curves,
                )
            self.assertEqual(str(cm.exception), "Model must be 'simplified_bf'")
        self.assertIn("ERROR", log.output[0])
        self.assertIn("Model must be 'simplified_bf'", log.output[0])

    def test_both_capacity_inputs_provided(self):
        lib = cp.Library(path=DX_lib)
        with self.assertLogs(level="ERROR") as log:
            with self.assertRaises(ValueError) as cm:
                DX = cp.UnitaryDirectExpansion(
                    compressor_type="scroll",
                    condenser_type="air",
                    compressor_speed="constant",
                    ref_gross_cap=471000,
                    ref_net_cap=471000,
                    full_eff=5.89,
                    full_eff_unit="cop",
                    part_eff_ref_std="ahri_340/360",
                    model="simplified_bf",
                    sim_engine="energyplus",
                    set_of_curves=lib.get_set_of_curves_by_name("D208122216").curves,
                )
            self.assertEqual(
                str(cm.exception), "Input must be one and only one capacity input"
            )
        self.assertIn("ERROR", log.output[0])
        self.assertIn("Input must be one and only one capacity input", log.output[0])

    def test_get_ranges(self):
        ranges = self.dx_unit_dft.get_ranges()
        assert isinstance(ranges, dict)
        assert len(ranges) == 5

    def test_degradation(self):
        self.dx_unit_dft.degradation_coefficient = 0
        self.dx_unit_dft.add_cycling_degradation_curve(overwrite=True)
        assert len(self.dx_unit_dft.set_of_curves) == 5
        assert self.dx_unit_dft.get_dx_curves()["1"]["plf-f-plr"].coeff1 == 1.0

    def test_NN_wght_avg(self):
        # Define equipment
        dx = cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            condenser_type="air",
            compressor_speed="constant",
            ref_cap_unit="ton",
            ref_gross_cap=8,
            full_eff=11.55,
            full_eff_unit="eer",
            part_eff=14.8,
            part_eff_ref_std="ahri_340/360",
            model="simplified_bf",
            sim_engine="energyplus",
            indoor_fan_speeds=2,
            compressor_stages=[0.5, 1.0],
            indoor_fan_speeds_mapping={
                "1": {
                    "fan_flow_fraction": 0.66,
                    "fan_power_fraction": 0.4,
                    "compressor_stage": 1,
                },
                "2": {
                    "fan_flow_fraction": 1.0,
                    "fan_power_fraction": 1.0,
                    "compressor_stage": 2,
                },
            },
            indoor_fan_power=cp.Units(value=8, unit="ton").conversion(new_unit="W")
            * 0.05
            / 1000,
            indoor_fan_power_unit="kW",
        )

        # Generate the curves
        set_of_curves = dx.generate_set_of_curves(
            method="nearest_neighbor",
            tol=0.01,
            num_nearest_neighbors=5,
            verbose=True,
            vars=["eir-f-t", "plf-f-plr"],
            random_seed=1,
        )

        # Check that all curves have been generated
        assert len(set_of_curves) == 6

        # Check normalization
        assert abs(set_of_curves[0].evaluate(19.44, 35) - 1.0) < 0.01
        assert round(set_of_curves[1].evaluate(19.44, 35), 2) == 1.0
        assert round(set_of_curves[2].evaluate(1.0, 0), 2) == 1.0
        assert round(set_of_curves[3].evaluate(1.0, 0), 2) == 1.0
        assert round(set_of_curves[4].evaluate(1.0, 0), 2) == 1.0

    def test_get_ms_curves(self):
        self.dx_unit_dft.stages = 2
        new_curve = cp.Curve(eqp=self.dx_unit_dft, c_type="quad")
        new_curve.speed = "2"
        new_curve.out_var = "eir-f-t"
        self.dx_unit_dft.set_of_curves.append(new_curve)
        assert len(self.dx_unit_dft.get_dx_curves(copy_all_stages=False)["2"]) == 1

    def test_ms_generation_vs_fan(self):
        ms_dx_unit = cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            condenser_type="air",
            compressor_speed="constant",
            ref_cap_unit="ton",
            ref_gross_cap=8,
            full_eff=11.5,
            full_eff_unit="eer",
            part_eff=12.8,
            part_eff_ref_std="ahri_340/360",
            model="simplified_bf",
            sim_engine="energyplus",
            indoor_fan_speeds=1,
            compressor_stages=[0.33, 0.67, 1.0],
            indoor_fan_curve=True,
            indoor_fan_power=8 * 400 * 0.3 / 1000,
            indoor_fan_power_unit="kW",
        )
        set_of_curves = ms_dx_unit.generate_set_of_curves(
            method="nearest_neighbor",
            tol=0.01,
            num_nearest_neighbors=5,
            verbose=True,
            vars=["eir-f-t"],
            random_seed=1,
        )
        assert len(set_of_curves) > 0

    def test_ms_generation_ms_fan(self):
        ms_dx_unit = cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            condenser_type="air",
            compressor_speed="constant",
            ref_cap_unit="ton",
            ref_gross_cap=15,
            full_eff=11.2,
            full_eff_unit="eer",
            part_eff=14.8,
            part_eff_ref_std="ahri_340/360",
            model="simplified_bf",
            sim_engine="energyplus",
            indoor_fan_speeds=5,
            compressor_stages=[0.2, 0.4, 0.6, 0.8, 1.0],
            indoor_fan_speeds_mapping={
                "1": {
                    "fan_flow_fraction": 0.2,
                    "fan_power_fraction": 0.1,
                    "compressor_stage": 1,
                },
                "2": {
                    "fan_flow_fraction": 0.4,
                    "fan_power_fraction": 0.16,
                    "compressor_stage": 2,
                },
                "3": {
                    "fan_flow_fraction": 0.6,
                    "fan_power_fraction": 0.36,
                    "compressor_stage": 3,
                },
                "4": {
                    "fan_flow_fraction": 0.8,
                    "fan_power_fraction": 0.64,
                    "compressor_stage": 4,
                },
                "5": {
                    "fan_flow_fraction": 1.0,
                    "fan_power_fraction": 1.0,
                    "compressor_stage": 5,
                },
            },
            indoor_fan_curve=False,
            indoor_fan_power=15 * 400 * 0.3 / 1000,
            indoor_fan_power_unit="kW",
        )
        set_of_curves = ms_dx_unit.generate_set_of_curves(
            method="nearest_neighbor",
            tol=0.01,
            num_nearest_neighbors=5,
            verbose=True,
            vars=["eir-f-t"],
            random_seed=1,
        )
        assert len(set_of_curves) > 0

    def test_ahri_340_360_example_g4_3(self):
        ahri_example_lib = cp.Library(
            path=os.path.join(location, "./data", "ahri_example.json")
        )
        dx_unit_new = cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            condenser_type="air",
            compressor_speed="constant",
            ref_cap_unit="btu/h",
            ref_net_cap=115493,
            full_eff=11.09,
            full_eff_unit="eer",
            part_eff_ref_std="ahri_340/360",
            model="simplified_bf",
            sim_engine="energyplus",
            indoor_fan_power=1.050,
            indoor_fan_power_unit="kW",
            set_of_curves=ahri_example_lib.get_set_of_curves_by_name(
                "AHRI 340/360 Example G4.3"
            ).curves,
            compressor_stages=[0.5],
            control_power={
                "1": 150,
                "2": 100,
            },
            control_power_unit="W",
            indoor_fan_speeds=2,
            indoor_fan_speeds_mapping={
                "1": {
                    "fan_flow_fraction": 0.66,
                    "fan_power_fraction": 0.262 / 1.05,
                    "compressor_stage": 1,
                },
                "2": {
                    "fan_flow_fraction": 1.0,
                    "fan_power_fraction": 1.0,
                    "compressor_stage": 2,
                },
            },
        )
        output_report = False
        ieer = dx_unit_new.calc_rated_eff(
            unit="eer", output_report=output_report, apply_modifiers_at_full_load=False
        )
        if output_report:
            print(ieer)
        assert 13.01 * (1 - 0.001) <= ieer <= 13.01 * 1.001

    def test_negative_values_generation(self):
        # Define equipment characteristics
        dx_unit = cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            condenser_type="air",
            ref_cap_unit="kbtu/h",
            ref_gross_cap=40,
            full_eff=12.965599999999998,
            full_eff_unit="eer",
            part_eff=14.330400000000001,
            part_eff_ref_std="ahri_340/360",
            model="simplified_bf",
            sim_engine="energyplus",
            indoor_fan_speeds=1,
            indoor_fan_power=0.7537333374023437,
            indoor_fan_power_unit="kW",
        )

        # Generate the curves
        set_of_curves = dx_unit.generate_set_of_curves(
            method="nearest_neighbor",
            tol=0.01,
            num_nearest_neighbors=5,
            verbose=True,
            vars=["eir-f-t"],
            random_seed=10,
        )

        for curve in set_of_curves:
            assert curve.evaluate(curve.ref_x, curve.ref_y) >= 0


class UnitaryDirectExpansionDefaultCurves(TestCase):
    """Each unit needs its own set_of_curves list.

    add_cycling_degradation_curve mutates self.set_of_curves in place, so a
    list used as the default argument is shared by every unit built without
    an explicit set_of_curves, and the first unit's curve is reused by all
    the others no matter what degradation coefficient they were given.
    """

    @staticmethod
    def _unit(degradation_coefficient):
        return cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            condenser_type="air",
            compressor_speed="constant",
            ref_cap_unit="W",
            ref_gross_cap=471000,
            full_eff=5.89,
            full_eff_unit="cop",
            part_eff_ref_std="ahri_340/360",
            model="simplified_bf",
            sim_engine="energyplus",
            compressor_stages=[1.0],
            control_power={},
            degradation_coefficient=degradation_coefficient,
        )

    def test_curves_are_not_shared_between_units(self):
        first = self._unit(0.10)
        second = self._unit(0.50)

        self.assertIsNot(first.set_of_curves, second.set_of_curves)

    def test_degradation_coefficient_is_respected(self):
        first = self._unit(0.10)
        second = self._unit(0.50)

        for unit, coefficient in ((first, 0.10), (second, 0.50)):
            curves = [c for c in unit.set_of_curves if c.out_var == "plf-f-plr"]
            self.assertEqual(len(curves), 1)
            self.assertAlmostEqual(curves[0].coeff1, 1 - coefficient)
            self.assertAlmostEqual(curves[0].coeff2, coefficient)

    def test_explicit_curves_are_still_used(self):
        curves = self.lib.get_set_of_curves_by_name("D208122216").curves
        unit = cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            condenser_type="air",
            compressor_speed="constant",
            ref_cap_unit="W",
            ref_gross_cap=471000,
            full_eff=5.89,
            full_eff_unit="cop",
            part_eff_ref_std="ahri_340/360",
            model="simplified_bf",
            sim_engine="energyplus",
            compressor_stages=[1.0],
            control_power={},
            set_of_curves=curves,
        )

        self.assertIs(unit.set_of_curves, curves)

    lib = cp.Library(path=DX_lib)
