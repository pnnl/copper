from unittest import TestCase
from unittest.mock import patch

import copper as cp
import copy
import csv
import json
import matplotlib.pyplot as plt
import numpy as np
import CoolProp.CoolProp as CP
import os
import re
import tempfile
import pandas as pd

location = os.path.dirname(os.path.realpath(__file__))
chiller_lib = os.path.join(location, "../copper/data", "chiller_curves.json")
dx_lib = os.path.join(location, "../copper/data", "unitarydirectexpansion_curves.json")


def to_deg_f(temp):
    return cp.Units(temp, "degC").conversion("degF")


def parse_doe2_curves(content):
    """Parse the CURVE-FIT commands of a DOE-2 input file."""
    curves = {}
    for name, curve_type, coeffs in re.findall(
        r'"([^"]+)" = CURVE-FIT\s+TYPE\s+= (\S+)\s+INPUT-TYPE\s+= COEFFICIENTS\s+'
        r"COEF\s+= \(([^)]*)\)\s+\.\.",
        content,
    ):
        curves[name] = (curve_type, [float(c) for c in coeffs.split(",")])
    return curves


class TestCurves(TestCase):
    def test_curves(self):
        lib = cp.Library(path=chiller_lib)

        # Curve lookup by name
        c_name = "27"
        self.assertTrue(len([lib.get_set_of_curves_by_name(c_name)]))
        with self.assertRaises(ValueError):
            lib.get_set_of_curves_by_name(c_name + "s")

        # Equipment lookup
        self.assertTrue(
            len(lib.find_equipment(filters=[("eqp_type", "Chiller")]).keys())
        )
        self.assertFalse(len(lib.find_equipment(filters=[("eqp_type", "vrf")]).keys()))

        # Set of curves lookup using filter
        filters = [
            ("eqp_type", "Chiller"),
            ("sim_engine", "energyplus"),
            ("model", "ect_lwt"),
            ("condenser_type", "air"),
            ("source", "2"),
        ]

        set_of_curvess = lib.find_set_of_curves_from_lib(filters=filters)
        self.assertTrue(len(set_of_curvess) == 111)

        # Plot curves
        out_vars = ["eir-f-t", "cap-f-t", "eir-f-plr"]

        fig, axes = plt.subplots(nrows=1, ncols=len(out_vars), figsize=(25, 5))

        plot_res = []
        for c_set in set_of_curvess:
            plot_res.append(c_set.plot(out_var=out_vars, norm=True, axes=axes))
        self.assertTrue(all(plot_res))

        # Evaluate curve values
        chlr = cp.Chiller(
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="variable",
            ref_cap=256800,
            ref_cap_unit="W",
            full_eff=3.355,
            full_eff_unit="cop",
            model="ect_lwt",
            sim_engine="energyplus",
        )
        set_of_curves = lib.get_set_of_curves_by_name(c_name)
        self.assertTrue(round(set_of_curves.curves[0].evaluate(6.67, 35), 2) == 0.96)

        # Export curves
        set_of_curves.name = set_of_curves.name.replace("/", "_")
        set_of_curves.eqp = chlr
        set_of_curves_name = "super_set_of_curves"
        for fmt in ["idf", "json", "csv"]:
            set_of_curves.export("./", fmt, set_of_curves_name)
            self.assertTrue(os.path.isfile(f"./{set_of_curves_name}.{fmt}"))
            exported_curves = open(f"./{set_of_curves_name}.{fmt}", "r").read()
            self.assertTrue(len(re.findall("eir-f-t", exported_curves)) > 0)
            self.assertTrue(len(re.findall("eir-f-plr", exported_curves)) > 0)
            self.assertTrue(len(re.findall("cap-f-t", exported_curves)) > 0)

    def test_curve_conversion(self):
        # Define equipment
        lib = cp.Library(path=chiller_lib, rating_std="ahri_550/590")
        chlr = cp.Chiller(
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
            ref_cap=471000,
            ref_cap_unit="W",
            full_eff=5.89,
            full_eff_unit="cop",
            part_eff_ref_std="ahri_551/591",
            model="ect_lwt",
            sim_engine="energyplus",
            set_of_curves=lib.get_set_of_curves_by_name("6").curves,
        )

        # Define curve
        c = cp.Curve(eqp=chlr, c_type="bi_quad")
        c.coeff1 = 0.8205623152958919
        c.coeff2 = 0.015666171280029038
        c.coeff3 = -0.0009618860655775869
        c.coeff4 = 0.00999598253118077
        c.coeff5 = -0.00029391662581783687
        c.coeff6 = 0.0003883447155134793
        c.x_min = 4.0
        c.x_max = 15.6
        c.y_min = 10.0
        c.y_max = 40.0
        c.out_var = "cap-f-t"

        # Convert curves coefficient to IP
        c.convert_coefficients_to_ip()

        # Verify curve coefficients
        assert round(c.coeff1, 3) == 0.090
        assert round(c.coeff2, 3) == 0.024
        assert round(c.coeff3, 3) == 0.000
        assert round(c.coeff4, 3) == 0.008
        assert round(c.coeff5, 3) == -0.000
        assert round(c.coeff6, 3) == 0.000

        assert c.x_min == 39.2
        assert c.y_min == 50.0
        assert c.x_max == 60.08
        assert c.y_max == 104

    def _get_chiller_curves(self):
        # Aggregated curves do not have practical limits
        chlr = cp.Chiller(
            ref_cap=300,
            ref_cap_unit="ton",
            full_eff=0.61,
            full_eff_unit="kW/ton",
            part_eff=0.52,
            part_eff_unit="kW/ton",
            compressor_type="screw",
            condenser_type="water",
            compressor_speed="constant",
        )
        set_of_curves = chlr.generate_set_of_curves(
            method="nearest_neighbor", agg_only=True
        )[0]
        return chlr, set_of_curves

    def test_ip_conversion_library(self):
        """The output of the curves should be the same after converting them to IP units."""
        nb_curves = 0
        for lib_path in [chiller_lib, dx_lib]:
            lib = cp.Library(path=lib_path)
            for name, props in lib.content().items():
                # Heat recovery chillers are not supported
                if props["condenser_type"] == "hr_scroll":
                    continue
                for curve in lib.get_set_of_curves_by_name(name).curves:
                    curve_ip = copy.copy(curve)
                    curve_ip.convert_coefficients_to_ip()
                    self.assertEqual(curve_ip.units, "ip")
                    two_vars = curve.type in ["bi_quad", "bi_cub"]
                    x_is_temp = "-f-t" in curve.out_var or two_vars
                    y_is_temp = "-f-t" in curve.out_var
                    for x in [2.0, 7.0, 25.0, 45.0] if x_is_temp else [0.1, 0.5, 1.0]:
                        for y in [10.0, 30.0, 50.0] if y_is_temp else [0.1, 0.5, 1.0]:
                            self.assertAlmostEqual(
                                curve_ip.evaluate(
                                    to_deg_f(x) if x_is_temp else x,
                                    to_deg_f(y) if y_is_temp else y,
                                ),
                                curve.evaluate(x, y),
                                places=8,
                                msg=f"{name} {curve.out_var}",
                            )
                    nb_curves += 1
        self.assertGreater(nb_curves, 1800)

    def test_ip_conversion_generated_curves(self):
        chlr, set_of_curves = self._get_chiller_curves()
        for curve in set_of_curves.curves:
            with self.subTest(out_var=curve.out_var):
                curve_ip = copy.copy(curve)
                curve_ip.convert_coefficients_to_ip()
                # Reference values are converted too
                self.assertAlmostEqual(
                    curve_ip.evaluate(curve_ip.ref_x, curve_ip.ref_y),
                    curve.evaluate(curve.ref_x, curve.ref_y),
                )
                self.assertAlmostEqual(curve_ip.ref_lwt, 44.0)
                self.assertAlmostEqual(curve_ip.ref_ect, 85.0)
                self.assertAlmostEqual(curve_ip.ref_lct, 94.3)
                # About 3 gpm/ton
                self.assertAlmostEqual(
                    curve_ip.ref_cond_fluid_flow,
                    cp.Units(curve.ref_cond_fluid_flow, "m3/s").conversion("gpm"),
                )
                self.assertTrue(2.5 < curve_ip.ref_cond_fluid_flow / 300 < 3.5)
                # Curves already in IP units are not modified
                converted = dict(vars(curve_ip))
                curve_ip.convert_coefficients_to_ip()
                self.assertEqual(vars(curve_ip), converted)

    def test_export_units(self):
        chlr, set_of_curves = self._get_chiller_curves()
        original = [dict(vars(c)) for c in set_of_curves.curves]
        expected = {}
        for curve in set_of_curves.curves:
            curve_ip = copy.copy(curve)
            curve_ip.convert_coefficients_to_ip()
            expected[curve.out_var] = {"si": curve, "ip": curve_ip}
        with tempfile.TemporaryDirectory() as folder:
            for args, units in [
                ({}, "si"),
                ({"units": "si"}, "si"),
                ({"units": "ip"}, "ip"),
            ]:
                with self.subTest(args=args):
                    name = "_".join(["curves", *args.values()])
                    for fmt in ["json", "csv"]:
                        self.assertTrue(
                            set_of_curves.export(folder, fmt=fmt, name=name, **args)
                        )
                    with open(os.path.join(folder, f"{name}.json")) as f:
                        exported = json.load(f)[name]
                    self.assertEqual(len(exported), 3)
                    for c in exported:
                        curve = expected[c["out_var"]][units]
                        self.assertEqual(c["units"], units)
                        self.assertEqual(c["coeff1"], curve.coeff1)
                        self.assertEqual(c["ref_lwt"], curve.ref_lwt)
                    with open(os.path.join(folder, f"{name}.csv")) as f:
                        rows = list(csv.reader(f))
                    self.assertEqual(len(rows), 3)
                    for row in rows:
                        self.assertEqual(row[2], units)
                        self.assertEqual(float(row[8]), expected[row[1]][units].coeff1)

            # EnergyPlus uses SI units, DOE-2 uses IP units
            for fmt, units in [("idf", "ip"), ("inp", "si"), ("json", "metric")]:
                with self.subTest(fmt=fmt, units=units):
                    with self.assertRaisesRegex(ValueError, "units"):
                        set_of_curves.export(folder, fmt=fmt, name="bad", units=units)
                    self.assertFalse(os.path.exists(os.path.join(folder, f"bad.{fmt}")))

        # Curves are not modified when they are exported
        self.assertEqual([vars(c) for c in set_of_curves.curves], original)

    def test_export_doe2(self):
        chlr, set_of_curves = self._get_chiller_curves()
        with tempfile.TemporaryDirectory() as folder:
            set_of_curves.export(folder, fmt="inp", name="Chiller")
            with open(os.path.join(folder, "Chiller.inp")) as f:
                content = f.read()
        curves = parse_doe2_curves(content)
        self.assertEqual(
            {name: curve_type for name, (curve_type, _) in curves.items()},
            {
                "Chiller_eir-f-t": "BI-QUADRATIC",
                "Chiller_cap-f-t": "BI-QUADRATIC",
                "Chiller_eir-f-plr": "QUADRATIC",
            },
        )
        # Z = C1 + C2 X + C3 X^2 + C4 Y + C5 Y^2 + C6 X Y, in deg. F
        for curve in set_of_curves.curves:
            coeffs = curves[f"Chiller_{curve.out_var}"][1]
            if curve.out_var == "eir-f-plr":
                points = [(x, 0.0, x, 0.0) for x in [0.25, 0.5, 1.0]]
            else:
                points = [
                    (to_deg_f(x), to_deg_f(y), x, y)
                    for x in [5.0, 6.67, 10.0]
                    for y in [18.0, 29.4, 35.0]
                ]
            for x, y, x_si, y_si in points:
                terms = [1, x, x**2, y, y**2, x * y]
                self.assertAlmostEqual(
                    sum(c * term for c, term in zip(coeffs, terms)),
                    curve.evaluate(x_si, y_si),
                    places=5,
                )

    def test_export_doe2_format(self):
        chlr, _ = self._get_chiller_curves()
        curve = cp.Curve(eqp=chlr, c_type="bi_quad")
        curve.out_var, curve.units = "eir-f-t", "ip"
        for i, coeff in enumerate(
            [0.9452633, -0.0094199, 0.000227, 0.0004805, -0.0000045, -0.0000599]
        ):
            setattr(curve, f"coeff{i + 1}", coeff)
        set_of_curves = cp.SetofCurves()
        set_of_curves.curves = [curve]
        with tempfile.TemporaryDirectory() as folder:
            set_of_curves.export(folder, fmt="inp", name="DX")
            with open(os.path.join(folder, "DX.inp")) as f:
                content = f.read()
        self.assertEqual(
            content,
            """"DX_eir-f-t" = CURVE-FIT
   TYPE             = BI-QUADRATIC
   INPUT-TYPE       = COEFFICIENTS
   COEF             = ( 0.9452633000, -0.0094199000, 0.0002270000,
                        0.0004805000, -0.0000045000, -0.0000599000 )
   ..
""",
        )

    def test_export_doe2_multi_speed(self):
        # Each curve should have a unique name
        lib = cp.Library(path=dx_lib)
        name = max(lib.data, key=lambda n: len(lib.data[n]["set_of_curves"]))
        set_of_curves = lib.get_set_of_curves_by_name(name)
        with tempfile.TemporaryDirectory() as folder:
            set_of_curves.export(folder, fmt="inp", name="DX")
            with open(os.path.join(folder, "DX.inp")) as f:
                curves = parse_doe2_curves(f.read())
        self.assertEqual(len(curves), len(set_of_curves.curves))
        self.assertIn("DX_eir-f-t", curves)
        self.assertIn("DX_eir-f-t_2", curves)

    def test_export_doe2_name_length(self):
        # Names are limited to 32 characters in DOE-2, the longest suffix is `_eir-f-plr`
        _, set_of_curves = self._get_chiller_curves()
        with tempfile.TemporaryDirectory() as folder:
            with self.assertNoLogs(level="WARNING"):
                set_of_curves.export(folder, fmt="inp", name="a" * 22)
                # The limit only applies to DOE-2
                set_of_curves.export(folder, fmt="json", name="b" * 40)
            with self.assertLogs(level="WARNING") as logs:
                set_of_curves.export(folder, fmt="inp", name="c" * 23)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("32 characters", logs.output[0])
            self.assertIn("c" * 23 + "_eir-f-plr", logs.output[0])
            self.assertNotIn("c" * 23 + "_eir-f-t", logs.output[0])
            # The curves are still exported, with their full name
            with open(os.path.join(folder, "c" * 23 + ".inp")) as f:
                self.assertIn("c" * 23 + "_eir-f-plr", parse_doe2_curves(f.read()))

    def test_export_doe2_unsupported_type(self):
        lib = cp.Library(path=chiller_lib)
        name = next(n for n, p in lib.data.items() if p["model"] == "lct_lwt")
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "bi_cub"):
                lib.get_set_of_curves_by_name(name).export(folder, "inp", "lct")
            self.assertEqual(os.listdir(folder), [])

    def test_generation_export_units(self):
        args = {"method": "nearest_neighbor", "vars": ["eir-f-plr"], "tol": 0.005}
        chlr, _ = self._get_chiller_curves()
        with tempfile.TemporaryDirectory() as folder:
            for fmt, units in [("inp", None), ("json", "ip")]:
                self.assertTrue(
                    chlr.generate_set_of_curves(
                        **args,
                        random_seed=1,
                        export_path=folder,
                        export_format=fmt,
                        export_name="curves",
                        export_units=units,
                    )
                )
            with open(os.path.join(folder, "curves.json")) as f:
                self.assertEqual({c["units"] for c in json.load(f)["curves"]}, {"ip"})
            with open(os.path.join(folder, "curves.inp")) as f:
                self.assertEqual(len(parse_doe2_curves(f.read())), 3)
            # Invalid inputs are identified before generating curves
            with patch.object(cp.Generator, "generate_set_of_curves") as generate:
                with self.assertRaisesRegex(ValueError, "units"):
                    chlr.generate_set_of_curves(
                        **args,
                        export_path=folder,
                        export_format="idf",
                        export_units="ip",
                    )
                generate.assert_not_called()

    def test_agg(self):
        filters = [
            ("eqp_type", "Chiller"),
            ("sim_engine", "energyplus"),
            ("model", "ect_lwt"),
            ("condenser_type", "water"),
        ]

        # Run unittest with a centrifugal chiller
        lib = cp.Library(path=chiller_lib)
        ep_wtr_screw = lib.find_set_of_curves_from_lib(
            filters=filters + [("source", "2"), ("compressor_type", "screw")]
        )
        ep_wtr_scroll = lib.find_set_of_curves_from_lib(
            filters=filters + [("source", "2"), ("compressor_type", "scroll")]
        )
        centrifugal_chlr = ep_wtr_screw + ep_wtr_scroll

        sets = centrifugal_chlr
        chlr = cp.Chiller(
            ref_cap=200,
            ref_cap_unit="ton",
            full_eff=5.0,
            full_eff_unit="cop",
            compressor_type="aggregated",
            condenser_type="water",
            compressor_speed="aggregated",
        )
        water_cooled_curves = cp.SetsofCurves(sets=sets, eqp=chlr)
        # remove sets
        for cset in sets:
            cset.remove_curve("eir-f-plr-dt")

        ranges = {
            "eir-f-t": {
                "vars_range": [(4, 10), (10.0, 40.0)],
                "normalization": (6.67, 29.44),
            },
            "cap-f-t": {
                "vars_range": [(4, 10), (10.0, 40.0)],
                "normalization": (6.67, 29.44),
            },
            "eir-f-plr": {"vars_range": [(0.0, 1.0)], "normalization": (1.0)},
        }

        misc_attr = {
            "model": "ect_lwt",
            "ref_cap": 200,
            "ref_cap_unit": "",
            "full_eff": 5.0,
            "full_eff_unit": "",
            "compressor_type": "aggregated",
            "condenser_type": "water",
            "compressor_speed": "aggregated",
            "sim_engine": "energyplus",
            "min_plr": 0.1,
            "min_unloading": 0.1,
            "max_plr": 1,
            "name": "Aggregated set of curves",
            "validity": 3,
            "source": "Aggregation",
        }

        # checking with an empty target, we expect a Value Error
        with self.assertRaises(ValueError):
            _, _ = water_cooled_curves.nearest_neighbor_sort()

        # checking with bad target variables that are not present in library
        with self.assertRaises(AssertionError):
            _, _ = water_cooled_curves.nearest_neighbor_sort(
                target_attr=misc_attr, vars=["bad_targets", "wrong_targets"]
            )

        # first look at the test with weighted average
        df, best_idx = water_cooled_curves.nearest_neighbor_sort(target_attr=misc_attr)
        self.assertEqual(best_idx, 8)  # the best index for this test is 8
        self.assertEqual(np.round(df.loc[best_idx, "score"], 3), 0.068)

        # look at the nearest neighbor-implementation with N nearest neighbor, N=7
        df, best_idx = water_cooled_curves.nearest_neighbor_sort(
            target_attr=misc_attr, N=7
        )
        score = df.loc[[best_idx], ["score"]]["score"].values[0]
        self.assertEqual(best_idx, 8)  # the best index for this test is STILL 8
        self.assertEqual(np.round(score, 3), 0.159)

    def test_evaluate_regression(self):
        chlr = cp.Chiller(
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
            ref_cap=471000,
            ref_cap_unit="W",
            full_eff=5.89,
            full_eff_unit="cop",
            part_eff_ref_std="ahri_551/591",
            model="ect_lwt",
            sim_engine="energyplus",
        )
        curve = cp.Curve(eqp=chlr, c_type="linear")
        curve.coeff1 = 1
        curve.coeff2 = 1
        curve.coeff3 = 1
        self.assertEqual(curve.evaluate(2, 2), 1 + 1 * 2)

        # Linear regression
        data = [
            [0, 0, 0, 0, 0, 1],
            [1, 1, 0, 0, 0, 4],
        ]
        df = pd.DataFrame(data, columns=["X1", "X1^2", "X2", "X2^2", "X1*X2", "Y"])
        curve.regression(df, ["linear", "quad"])
        self.assertEqual(curve.type, "linear")
        self.assertEqual(round(curve.coeff1, 2), 1.00)
        self.assertEqual(round(curve.coeff2, 2), 3.00)

        # Quadratic regression
        data = [
            [0, 0, 0, 0, 0, 1],
            [0.5, 0.25, 0, 0, 0, 1.6],
            [1, 1, 0, 0, 0, 4],
        ]
        df = pd.DataFrame(data, columns=["X1", "X1^2", "X2", "X2^2", "X1*X2", "Y"])
        curve.regression(df, ["linear", "quad"])
        self.assertEqual(curve.type, "quad")
        self.assertEqual(round(curve.coeff1, 2), 1.0)
        self.assertEqual(round(curve.coeff2, 2), -0.6)
        self.assertEqual(round(curve.coeff3, 2), 3.6)

    def test_flow_calcs_after_agg(self):
        # Load library
        lib = cp.Library(path=chiller_lib)

        # Determine aggregated curve
        ranges = {
            "eir-f-t": {
                "vars_range": [(4, 10), (15.0, 50.0)],
                "normalization": (6.67, 34.44),
            },
            "cap-f-t": {
                "vars_range": [(4, 10), (15.0, 50.0)],
                "normalization": (6.67, 34.44),
            },
            "eir-f-plr": {
                "vars_range": [(15.0, 50.0), (0.0, 1.0)],
                "normalization": (34.44, 1.0),
            },
        }

        misc_attr = {
            "model": "lct_lwt",
            "ref_cap": 100,
            "ref_cap_unit": "",
            "full_eff": 12.0 / 0.72 / 3.412,
            "part_eff": 12.0 / 0.56 / 3.412,
            "ref_eff_unit": "",
            "compressor_type": "aggregated",
            "condenser_type": "water",
            "compressor_speed": "constant",
            "sim_engine": "energyplus",
            "min_plr": 0.1,
            "min_unloading": 0.1,
            "max_plr": 1,
            "name": "Aggregated set of curves",
            "validity": 3,
            "source": "Aggregation",
        }

        # define chiller before passing as argument
        # Define target chiller
        chlr = cp.Chiller(
            compressor_type="scroll, screw, recip",
            condenser_type="water",
            compressor_speed="constant",
            ref_cap=150,
            ref_cap_unit="ton",
            full_eff=0.75,
            full_eff_unit="kW/ton",
            full_eff_alt=0.719,
            full_eff_unit_alt="kW/ton",
            part_eff=0.56,
            part_eff_unit="kW/ton",
            part_eff_ref_std="ahri_550/590",
            part_eff_alt=0.559,
            part_eff_unit_alt="kW/ton",
            part_eff_ref_std_alt="ahri_551/591",
            model="lct_lwt",
            sim_engine="energyplus",
        )

        filters = [
            ("eqp_type", "Chiller"),
            ("model", "lct_lwt"),
            ("condenser_type", "water"),
            ("sim_engine", "energyplus"),
        ]

        sets = lib.find_set_of_curves_from_lib(
            filters=filters + [("compressor_type", "centrifugal")], part_eff_flag=True
        )

        curves = cp.SetsofCurves(sets=sets, eqp=chlr)

        base_curve = curves.get_aggregated_set_of_curves(
            ranges=ranges, misc_attr=misc_attr, method="weighted_average", N=10
        )

        base_curve.eqp = chlr

        # Calculate condenser flow
        chlr.set_of_curves = base_curve.curves
        m = chlr.get_ref_cond_flow_rate()

        # Check that the correct condenser flow is calculated
        self.assertTrue(round(m, 3) == 0.030, f"Calculated condenser flow {m} m3/s")

        # Determine the specific heat capacity of water [kJ/kg.K]
        c_p = (
            CP.PropsSI(
                "C",
                "P",
                101325,
                "T",
                0.5 * (chlr.ref_ect + chlr.ref_lct) + 273.15,
                "Water",
            )
            / 1000
        )

        cop = cp.Units(chlr.full_eff, "kW/ton").conversion("cop")

        # Determine the density of water [kg/m3]
        rho = CP.PropsSI(
            "D", "P", 101325, "T", 0.5 * (chlr.ref_ect + chlr.ref_lct) + 273.15, "Water"
        )

        args = [
            chlr.ref_lwt,
            base_curve.curves[1],  # cap-f-t
            base_curve.curves[0],  # eir-f-t
            base_curve.curves[2],  # eir-f-plr
            1,
            -999,
            cop,
            chlr.ref_ect,
            m * rho,
            c_p,
        ]

        lct = chlr.get_lct(chlr.ref_ect, args)

        # Check that the correct LCT is calculated
        self.assertTrue(
            round(lct, 2) == round(chlr.ref_lct, 2),
            f"Calculated LCT: {lct}. It must be the same as the reference LCT which is {round(chlr.ref_lct, 2)}",
        )

    def test_aggregation_uses_selected_curves(self):
        """The aggregated outputs should be the ones of the selected sets of curves."""
        chlr = cp.Chiller(
            ref_cap=300,
            ref_cap_unit="ton",
            full_eff=0.6,
            full_eff_unit="kW/ton",
            part_eff=0.5,
            part_eff_unit="kW/ton",
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
        )
        seed_curves = chlr.get_seed_curves()
        # Some library entries do not have an efficiency and are not considered
        self.assertTrue(
            any(s.eqp.full_eff is None for s in seed_curves.sets_of_curves)
            or any(s.eqp.ref_cap is None for s in seed_curves.sets_of_curves)
        )
        df, best_idx = seed_curves.nearest_neighbor_sort(
            target_attr=dict(chlr.misc_attr), N=1
        )
        best_match = seed_curves.sets_of_curves[best_idx]
        self.assertEqual(best_match.name, df.loc[best_idx, "name"])

        # With one neighbor, the curves should be the ones obtained using the closest chiller only
        curves = []
        for sets in [seed_curves.sets_of_curves, [best_match]]:
            curves.append(
                cp.SetsofCurves(eqp=chlr, sets=sets)
                .get_aggregated_set_of_curves(
                    ranges=chlr.ranges,
                    misc_attr=dict(chlr.misc_attr),
                    method="NN_weighted_average",
                    N=1,
                )
                .list_to_dict()
            )
        for out_var in ["eir-f-t", "cap-f-t"]:
            self.assertAlmostEqual(
                curves[0][out_var].evaluate(6.67, 20),
                curves[1][out_var].evaluate(6.67, 20),
                places=3,
            )

    def test_aggregation_unique_points(self):
        """Rounding differences should not lead to points being used more than once."""
        chlr = cp.Chiller(
            ref_cap=1250,
            ref_cap_unit="kW",
            full_eff=5.2,
            full_eff_unit="cop",
            part_eff=7.4,
            part_eff_unit="cop",
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
        )
        seed_curves = chlr.get_seed_curves()
        calc_weighted_average = seed_curves.calc_weighted_average
        nb_points = {}
        regression = cp.Curve.regression

        def add_rounding_differences(scores, vals):
            outputs = calc_weighted_average(scores, vals)
            return [y * (1 + (i % 3) * 1e-15) for i, y in enumerate(outputs)]

        def count_points(curve, data, curve_types):
            nb_points.setdefault(curve.out_var, len(data))
            regression(curve, data, curve_types)

        with patch.object(
            seed_curves, "calc_weighted_average", add_rounding_differences
        ), patch.object(cp.Curve, "regression", count_points):
            seed_curves.get_aggregated_set_of_curves(
                ranges=chlr.ranges, misc_attr=chlr.misc_attr, method="weighted_average"
            )
        self.assertEqual(nb_points["eir-f-plr"], 20)
        self.assertEqual(nb_points["eir-f-t"], 400)

    def test_softmax(self):
        """The scores should be valid even when all the distances are large."""
        curves = cp.SetsofCurves(
            eqp=cp.Chiller(1, "ton", 1, "cop", "", "water", ""), sets=[]
        )
        scores = curves.softmax(np.array([-30000.0, -30001.0]))
        self.assertAlmostEqual(scores.sum(), 1.0)
        self.assertAlmostEqual(scores[0] / scores[1], np.e)
