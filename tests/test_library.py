from unittest import TestCase

import copper as cp
import copy
import inspect
import json
import os
import tempfile

location = os.path.dirname(os.path.realpath(__file__))
chiller_lib = os.path.join(location, "../copper/data", "chiller_curves.json")
dx_lib = os.path.join(location, "../copper/data", "unitarydirectexpansion_curves.json")


class TestLibrary(TestCase):
    def test_part_load_efficiency_calcs(self):
        """
        Test part load calculations when the library is loaded.
        """

        # Load library
        lib = cp.Library(path=chiller_lib)
        self.assertTrue(lib.content()["6"]["part_eff"] > 0)

        # Check calculation for the chiller EIR model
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

        assert round(chlr.calc_rated_eff("part", "cop"), 2) == 5.44  # IPLV.SI

        # Check calculation for the chiller EIR model
        chlr = cp.Chiller(
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
            ref_cap=471000,
            ref_cap_unit="W",
            full_eff=5.89,
            full_eff_unit="cop",
            part_eff_ref_std="ahri_550/590",
            model="ect_lwt",
            sim_engine="energyplus",
            set_of_curves=lib.get_set_of_curves_by_name("6").curves,
        )

        assert round(chlr.calc_rated_eff("part", "cop"), 2) == 5.47  # IPLV.IP

        # Check calculation for the reformulated chiller EIR model
        chlr = cp.Chiller(
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
            ref_cap=471000,
            ref_cap_unit="W",
            full_eff=5.89,
            full_eff_unit="cop",
            part_eff_ref_std="ahri_551/591",
            model="lct_lwt",
            sim_engine="energyplus",
            set_of_curves=lib.get_set_of_curves_by_name("337").curves,
        )

        assert round(chlr.calc_rated_eff("part", "cop"), 2) == 8.22  # IPLV.SI

        # Check calculation for the reformulated chiller EIR model
        chlr = cp.Chiller(
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
            ref_cap=471000,
            ref_cap_unit="W",
            full_eff=5.89,
            full_eff_unit="cop",
            part_eff_ref_std="ahri_550/590",
            model="lct_lwt",
            sim_engine="energyplus",
            set_of_curves=lib.get_set_of_curves_by_name("337").curves,
        )

        assert round(chlr.calc_rated_eff("part", "cop"), 2) == 8.19  # IPLV.IP

    def test_equipment_fields(self):
        """
        Test that the fields from the library are correctly passed to the equipment.
        """
        for lib in [cp.Library(path=chiller_lib), cp.Library(path=dx_lib)]:
            data = next(iter(lib.content().values()))
            eqp_class = lib.get_eqp_class(data)
            all_args = inspect.signature(eqp_class.__init__).parameters
            eqp_args = lib.get_eqp_args(data)

            # Ignored fields should be actual inputs of the equipment
            for field in eqp_class.lib_ignored_fields:
                self.assertIn(field, all_args)
                self.assertNotIn(field, eqp_args)

            # Required inputs should be retrieved from the library
            for name, arg in all_args.items():
                if name != "self" and arg.default is inspect.Parameter.empty:
                    self.assertEqual(eqp_args[name], data[name])

    def test_unitary_dx_library_part_load_efficiency(self):
        """
        Test that the part load efficiencies of unitary DX equipment are the ones from the library.
        """
        lib = cp.Library(path=dx_lib)
        with open(dx_lib) as f:
            data = json.load(f)
        for name, props in lib.content().items():
            self.assertEqual(props["part_eff"], data[name]["part_eff"])
            self.assertEqual(props["part_eff_unit"], "eer")

    def test_find_base_curves_single_match(self):
        """
        Test that base curves are found when only one library entry matches the filters.
        """
        lib = cp.Library(path=chiller_lib)
        lib.data = {"6": lib.data["6"]}
        chlr = cp.Chiller(
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
            ref_cap=300,
            ref_cap_unit="ton",
            full_eff=0.6,
            full_eff_unit="kW/ton",
        )

        base_curves = lib.find_base_curves([("eqp_type", "Chiller")], chlr)
        self.assertEqual(base_curves.name, "6")
        self.assertEqual(len(base_curves.curves), 3)

        # No match
        with self.assertRaises(ValueError):
            lib.find_base_curves([("eqp_type", "vrf")], chlr)

    def test_library_format(self):
        """
        Test that the curves are stored in lists, with only one curve per output variable and speed.
        """
        for lib_path in [chiller_lib, dx_lib]:
            with open(lib_path) as f:
                data = json.load(f)
            for name, props in data.items():
                with self.subTest(lib=os.path.basename(lib_path), name=name):
                    self.assertIsInstance(props["set_of_curves"], list)
                    curves = [
                        (c["out_var"], str(c.get("speed", 1)))
                        for c in props["set_of_curves"]
                    ]
                    self.assertEqual(len(curves), len(set(curves)))

    def test_keyed_curves(self):
        """
        Test that libraries with curves stored by name (previous format) can still be used.
        """

        def get_curves(lib, name):
            return [
                {att: val for att, val in vars(c).items() if att != "eqp"}
                for c in lib.get_set_of_curves_by_name(name).curves
            ]

        for lib_path in [chiller_lib, dx_lib]:
            with open(lib_path) as f:
                data = json.load(f)
            # Use the entry with the highest number of curves
            name = max(data, key=lambda n: len(data[n]["set_of_curves"]))
            lib = cp.Library(path=lib_path)
            keyed_curves = {}
            for curve in copy.deepcopy(data[name]["set_of_curves"]):
                speed = str(curve.get("speed", 1))
                if speed == "1":
                    # The name of the curve is used when `out_var` is not specified
                    keyed_curves[curve.pop("out_var")] = curve
                else:
                    keyed_curves[f"{curve['out_var']}_{speed}"] = curve
            data[name]["set_of_curves"] = keyed_curves
            with tempfile.TemporaryDirectory() as folder:
                keyed_lib_path = os.path.join(folder, "keyed_curves.json")
                with open(keyed_lib_path, "w") as f:
                    json.dump({name: data[name]}, f)
                keyed_lib = cp.Library(path=keyed_lib_path)
            with self.subTest(lib=os.path.basename(lib_path)):
                self.assertEqual(get_curves(keyed_lib, name), get_curves(lib, name))
                self.assertEqual(keyed_lib.data[name], lib.data[name])

    def test_best_match_rated_conditions(self):
        """
        Test that potential matches are compared at the rated conditions of the equipment.
        """
        chlr = cp.Chiller(
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
            ref_cap=300,
            ref_cap_unit="ton",
            full_eff=6.0,
            full_eff_unit="cop",
        )
        lib = cp.Library(path=chiller_lib)

        def add_entry(name, cap_modifier, eir_modifier, ref_cap, full_eff):
            # Create an entry with specific modifiers at rated conditions
            entry = copy.deepcopy(lib.data["6"])
            entry.update(ref_cap=ref_cap, ref_cap_unit="ton", full_eff=full_eff)
            entry["full_eff_unit"] = "cop"
            for out_var, modifier in [
                ("cap-f-t", cap_modifier),
                ("eir-f-t", eir_modifier),
                ("eir-f-plr", 1.0),
            ]:
                curve_data = next(
                    c for c in entry["set_of_curves"] if c["out_var"] == out_var
                )
                curve = lib.get_curve(curve_data, chlr)
                curve.out_min, curve.out_max = None, None
                curve.scale(modifier / curve.get_out_reference(chlr))
                for name_att in curve_data:
                    if hasattr(curve, name_att) and (
                        "coeff" in name_att or name_att in ["out_min", "out_max"]
                    ):
                        curve_data[name_att] = getattr(curve, name_att)
            return {name: entry}

        matches = {
            # Same reference values as the chiller, but different rated values
            **add_entry("reference", 0.8, 1.25, 300, 6.0),
            # Same rated values as the chiller: 375 x 0.8 = 300 tons, 7.5 / 1.25 = 6.0
            **add_entry("rated", 0.8, 1.25, 375, 7.5),
        }
        self.assertEqual(lib.get_best_match(chlr, matches), "rated")
