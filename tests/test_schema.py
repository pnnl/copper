import json, jsonschema, os
import copper as cp
from unittest import TestCase


class TestCurves(TestCase):
    def test_good_schema(self):
        input_file = json.load(open("./tests/data/cli_input_file_valid.json", "r"))
        assert cp.Schema(input=input_file).validate()

    def test_good_schema_additional_properties_dx(self):
        input_file = json.load(open("./tests/data/cli_input_file_dx_valid.json", "r"))
        assert cp.Schema(input=input_file).validate()

    def test_bad_schema_additional_properties(self):
        input_file = json.load(open("./tests/data/cli_input_file.json", "r"))
        assert cp.Schema(input=input_file).validate() == False

    def test_bad_schema_additional_properties_dx(self):
        input_file = json.load(open("./tests/data/cli_input_file_dx.json", "r"))
        assert cp.Schema(input=input_file).validate() == False

    def test_bad_schema(self):
        input_file = json.load(open("./tests/data/cli_input_file.json", "r"))
        input_file["actions"][0]["function_call"]["vars"] = 42.0
        with self.assertLogs() as captured:
            assert cp.Schema(input=input_file).validate() == False
            self.assertTrue(
                captured[0][0].msg
                == "Validation of the input file failed. Please review the input file schema."
            )

    def test_generation_methods(self):
        # The methods accepted should be the ones supported by the generator
        for file in ["cli_input_file_valid.json", "cli_input_file_dx_valid.json"]:
            for method, valid in [
                ("best_match", True),
                ("nearest_neighbor", True),
                ("weighted_average", True),
                ("average", False),
                ("median", False),
            ]:
                with self.subTest(file=file, method=method):
                    input_file = json.load(open(f"./tests/data/{file}", "r"))
                    for action in input_file["actions"]:
                        action["function_call"]["method"] = method
                    self.assertEqual(cp.Schema(input=input_file).validate(), valid)

    def test_dx_capacity_inputs(self):
        # One and only one capacity should be specified
        for capacities, valid in [
            ({"ref_net_cap": 35.0}, True),
            ({"ref_gross_cap": 36.5}, True),
            ({"ref_net_cap": 35.0, "ref_gross_cap": 36.5}, False),
            ({}, False),
        ]:
            with self.subTest(capacities=capacities):
                input_file = json.load(
                    open("./tests/data/cli_input_file_dx_valid.json", "r")
                )
                for action in input_file["actions"]:
                    action["equipment"].pop("ref_net_cap", None)
                    action["equipment"].pop("ref_gross_cap", None)
                    action["equipment"].update(capacities)
                self.assertEqual(cp.Schema(input=input_file).validate(), valid)

    def test_export_inputs(self):
        for file in ["cli_input_file_valid.json", "cli_input_file_dx_valid.json"]:
            for inputs, valid in [
                ({"export_format": "inp"}, True),
                ({"export_format": "json", "export_units": "ip"}, True),
                ({"export_format": "csv", "export_units": "si"}, True),
                ({"export_format": "json", "export_units": "metric"}, False),
            ]:
                with self.subTest(file=file, inputs=inputs):
                    input_file = json.load(open(f"./tests/data/{file}", "r"))
                    for action in input_file["actions"]:
                        action["function_call"].update(inputs)
                    self.assertEqual(cp.Schema(input=input_file).validate(), valid)
