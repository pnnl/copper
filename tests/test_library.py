from unittest import TestCase

import copper as cp
import copy
import inspect
import json
import os

location = os.path.dirname(os.path.realpath(__file__))
chiller_lib = os.path.join(location, "../copper/data", "chiller_curves.json")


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
        dx_lib = cp.Library(
            path=os.path.join(
                location, "../copper/data", "unitarydirectexpansion_curves.json"
            )
        )
        for lib in [cp.Library(path=chiller_lib), dx_lib]:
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
        dx_lib_path = os.path.join(
            location, "../copper/data", "unitarydirectexpansion_curves.json"
        )
        lib = cp.Library(path=dx_lib_path)
        with open(dx_lib_path) as f:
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
                curve = lib.get_curve(out_var, entry, chlr)
                curve.out_min, curve.out_max = None, None
                curve.scale(modifier / curve.get_out_reference(chlr))
                for name_att in entry["set_of_curves"][out_var]:
                    if hasattr(curve, name_att) and (
                        "coeff" in name_att or name_att in ["out_min", "out_max"]
                    ):
                        entry["set_of_curves"][out_var][name_att] = getattr(
                            curve, name_att
                        )
            return {name: entry}

        matches = {
            # Same reference values as the chiller, but different rated values
            **add_entry("reference", 0.8, 1.25, 300, 6.0),
            # Same rated values as the chiller: 375 x 0.8 = 300 tons, 7.5 / 1.25 = 6.0
            **add_entry("rated", 0.8, 1.25, 375, 7.5),
        }
        self.assertEqual(lib.get_best_match(chlr, matches), "rated")
