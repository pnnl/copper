from unittest import TestCase
from unittest.mock import patch
import copper as cp


class TestAlgorithm(TestCase):
    def test_quickstart_guide(self):
        chlr = cp.Chiller(
            ref_cap=300,
            ref_cap_unit="ton",
            full_eff=0.610,
            full_eff_unit="kW/ton",
            part_eff=0.520,
            part_eff_unit="kW/ton",
            sim_engine="energyplus",
            model="ect_lwt",
            compressor_type="screw",
            condenser_type="water",
            compressor_speed="constant",
        )

        set_of_curves = chlr.generate_set_of_curves(
            vars=["eir-f-plr"], method="nearest_neighbor", tol=0.005
        )

        full_eff = chlr.calc_rated_eff(eff_type="full")
        part_eff = chlr.calc_rated_eff(eff_type="part")

        self.assertTrue(full_eff < 0.61 * (1 + 0.005), full_eff)
        self.assertTrue(full_eff > 0.61 * (1 - 0.005), full_eff)
        self.assertTrue(part_eff < 0.52 * (1 + 0.005), part_eff)
        self.assertTrue(part_eff > 0.52 * (1 - 0.005), part_eff)

    def test_tutorial_si(self):
        full_eff_target = 5.2
        part_eff_target = 7.4

        chlr = cp.Chiller(
            ref_cap=1250,
            ref_cap_unit="kW",
            full_eff=full_eff_target,
            full_eff_unit="cop",
            part_eff=part_eff_target,
            part_eff_unit="cop",
            sim_engine="energyplus",
            model="ect_lwt",
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
        )

        tol = 0.005

        set_of_curves = chlr.generate_set_of_curves(
            vars=["eir-f-plr"], method="nearest_neighbor", tol=tol
        )

        full_eff = chlr.calc_rated_eff(eff_type="full", unit=chlr.full_eff_unit)
        part_eff = chlr.calc_rated_eff(eff_type="part", unit=chlr.part_eff_unit)

        self.assertTrue(full_eff < full_eff_target * (1 + tol), full_eff)
        self.assertTrue(full_eff > full_eff_target * (1 - tol), full_eff)
        self.assertTrue(part_eff < part_eff_target * (1 + tol), part_eff)
        self.assertTrue(part_eff > part_eff_target * (1 - tol), part_eff)

    def test_max_restart(self):
        full_eff_target = 5.2
        part_eff_target = 7.4

        chlr = cp.Chiller(
            ref_cap=1250,
            ref_cap_unit="kW",
            full_eff=full_eff_target,
            full_eff_unit="cop",
            part_eff=part_eff_target,
            part_eff_unit="cop",
            sim_engine="energyplus",
            model="ect_lwt",
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
        )

        tol = 0.005

        set_of_curves = chlr.generate_set_of_curves(
            vars=["eir-f-plr"],
            method="nearest_neighbor",
            tol=tol,
            max_restart=1,
            max_gen=1,
        )

        self.assertTrue(set_of_curves is None)

    def test_random_init(self):
        full_eff_target = 0.650
        part_eff_target = 0.480

        chlr = cp.Chiller(
            ref_cap=300,
            ref_cap_unit="ton",
            full_eff=full_eff_target,
            full_eff_unit="kW/ton",
            part_eff=part_eff_target,
            part_eff_unit="kW/ton",
            sim_engine="energyplus",
            model="ect_lwt",
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
        )

        ga_1 = cp.Generator(chr, random_seed=1)
        ga_1_vals = [ga_1.get_random() for i in range(5)]

        ga_2 = cp.Generator(chr, random_seed=1)
        ga_2_vals = [ga_2.get_random() for i in range(5)]

        ga_3 = cp.Generator(chr)
        ga_3_vals = [ga_3.get_random() for i in range(5)]

        self.assertTrue(ga_1_vals == ga_2_vals)
        self.assertTrue(ga_1_vals != ga_3_vals)

    def test_gradients(self):
        chlr = cp.Chiller(
            ref_cap=300,
            ref_cap_unit="ton",
            full_eff=0.650,
            full_eff_unit="kW/ton",
            part_eff=0.48,
            part_eff_unit="kW/ton",
            sim_engine="energyplus",
            model="ect_lwt",
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="constant",
        )

        algo = cp.Generator(equipment=chlr, vars=["eir-f-plr"], method="best_match")
        algo.generate_set_of_curves()

        grad_val = algo.check_gradients()
        self.assertTrue(grad_val == True)

    def test_double_targets(self):
        full_eff_target = 1.188
        full_eff_target_alt = 1.178
        part_eff_target = 0.876
        part_eff_target_alt = 0.869

        chlr = cp.Chiller(
            compressor_type="scroll",
            condenser_type="water",
            compressor_speed="constant",
            ref_cap=100,
            ref_cap_unit="ton",
            full_eff=full_eff_target,
            full_eff_unit="kW/ton",
            full_eff_alt=full_eff_target_alt,
            full_eff_unit_alt="kW/ton",
            part_eff=part_eff_target,
            part_eff_unit="kW/ton",
            part_eff_ref_std="ahri_550/590",
            part_eff_alt=part_eff_target_alt,
            part_eff_unit_alt="kW/ton",
            part_eff_ref_std_alt="ahri_551/591",
            model="ect_lwt",
            sim_engine="energyplus",
        )

        tol = 0.1

        set_of_curves = chlr.generate_set_of_curves(
            vars=["eir-f-plr"], method="best_match", tol=tol
        )

        full_eff = chlr.calc_rated_eff(eff_type="full")
        part_eff = chlr.calc_rated_eff(eff_type="part")
        full_eff_alt = chlr.calc_rated_eff(eff_type="full", alt=True)
        part_eff_alt = chlr.calc_rated_eff(eff_type="part", alt=True)

        self.assertTrue(full_eff < full_eff_target * (1 + tol), full_eff)
        self.assertTrue(full_eff > full_eff_target * (1 - tol), full_eff)
        self.assertTrue(part_eff < part_eff_target * (1 + tol), part_eff)
        self.assertTrue(part_eff > part_eff_target * (1 - tol), part_eff)
        self.assertTrue(full_eff_alt < full_eff_target_alt * (1 + tol), full_eff_alt)
        self.assertTrue(full_eff_alt > full_eff_target_alt * (1 - tol), full_eff_alt)
        self.assertTrue(part_eff_alt < part_eff_target_alt * (1 + tol), part_eff_alt)
        self.assertTrue(part_eff_alt > part_eff_target_alt * (1 - tol), part_eff_alt)

    def test_single_target_lct(self):
        full_eff_target = 1.188
        part_eff_target = 0.876

        chlr = cp.Chiller(
            compressor_type="scroll",
            condenser_type="water",
            compressor_speed="constant",
            ref_cap=100,
            ref_cap_unit="ton",
            full_eff=full_eff_target,
            full_eff_unit="kW/ton",
            part_eff=part_eff_target,
            part_eff_unit="kW/ton",
            part_eff_ref_std="ahri_550/590",
            model="lct_lwt",
            sim_engine="energyplus",
        )

        tol = 0.03

        set_of_curves = chlr.generate_set_of_curves(
            vars=["eir-f-t", "eir-f-plr"], method="best_match", tol=tol
        )

        full_eff = chlr.calc_rated_eff(eff_type="full")
        part_eff = chlr.calc_rated_eff(eff_type="part")

        self.assertTrue(full_eff < full_eff_target * (1 + tol), full_eff)
        self.assertTrue(full_eff > full_eff_target * (1 - tol), full_eff)
        self.assertTrue(part_eff < part_eff_target * (1 + tol), part_eff)
        self.assertTrue(part_eff > part_eff_target * (1 - tol), part_eff)

    def test_double_targets_lct(self):
        full_eff_target = 1.188
        full_eff_target_alt = 1.178
        part_eff_target = 0.876
        part_eff_target_alt = 0.869

        chlr = cp.Chiller(
            compressor_type="scroll",
            condenser_type="water",
            compressor_speed="constant",
            ref_cap=100,
            ref_cap_unit="ton",
            full_eff=full_eff_target,
            full_eff_unit="kW/ton",
            full_eff_alt=full_eff_target_alt,
            full_eff_unit_alt="kW/ton",
            part_eff=part_eff_target,
            part_eff_unit="kW/ton",
            part_eff_ref_std="ahri_550/590",
            part_eff_alt=part_eff_target_alt,
            part_eff_unit_alt="kW/ton",
            part_eff_ref_std_alt="ahri_551/591",
            model="lct_lwt",
            sim_engine="energyplus",
        )

        tol = 0.1

        set_of_curves = chlr.generate_set_of_curves(
            vars=["eir-f-t", "eir-f-plr"], method="best_match", tol=tol
        )

        full_eff = chlr.calc_rated_eff(eff_type="full")
        part_eff = chlr.calc_rated_eff(eff_type="part")
        full_eff_alt = chlr.calc_rated_eff(eff_type="full", alt=True)
        part_eff_alt = chlr.calc_rated_eff(eff_type="part", alt=True)

        self.assertTrue(full_eff < full_eff_target * (1 + tol), full_eff)
        self.assertTrue(full_eff > full_eff_target * (1 - tol), full_eff)
        self.assertTrue(part_eff < part_eff_target * (1 + tol), part_eff)
        self.assertTrue(part_eff > part_eff_target * (1 - tol), part_eff)
        self.assertTrue(full_eff_alt < full_eff_target_alt * (1 + tol), full_eff_alt)
        self.assertTrue(full_eff_alt > full_eff_target_alt * (1 - tol), full_eff_alt)
        self.assertTrue(part_eff_alt < part_eff_target_alt * (1 + tol), part_eff_alt)
        self.assertTrue(part_eff_alt > part_eff_target_alt * (1 - tol), part_eff_alt)

    def test_generator_nn(self):
        # define parameters for chiller class
        primary_std = "ahri_550/590"
        secondary_std = "ahri_551/591"
        out_var = ["eir-f-plr"]

        # specify target efficiencies
        full_eff_target = 0.634
        full_eff_target_alt = 0.634
        part_eff_target = 0.596
        part_eff_target_alt = 0.596

        chlr = cp.Chiller(
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="any",
            ref_cap=225,
            ref_cap_unit="ton",
            full_eff=full_eff_target,
            full_eff_unit="kW/ton",
            full_eff_alt=full_eff_target_alt,
            full_eff_unit_alt="kW/ton",
            part_eff=part_eff_target,
            part_eff_unit="kW/ton",
            part_eff_ref_std=primary_std,
            part_eff_alt=part_eff_target_alt,
            part_eff_unit_alt="kW/ton",
            part_eff_ref_std_alt=secondary_std,
            model="ect_lwt",
            sim_engine="energyplus",
        )

        tol = 0.03
        method = "nearest_neighbor"

        chlr_curves_set = chlr.generate_set_of_curves(
            vars=out_var, tol=tol, method=method
        )

        full_eff = chlr.calc_rated_eff(eff_type="full")
        part_eff = chlr.calc_rated_eff(eff_type="part")
        full_eff_alt = chlr.calc_rated_eff(eff_type="full", alt=True)
        part_eff_alt = chlr.calc_rated_eff(eff_type="part", alt=True)

        self.assertTrue(full_eff < full_eff_target * (1 + tol), full_eff)
        self.assertTrue(full_eff > full_eff_target * (1 - tol), full_eff)
        self.assertTrue(part_eff < part_eff_target * (1 + tol), part_eff)
        self.assertTrue(part_eff > part_eff_target * (1 - tol), part_eff)
        self.assertTrue(full_eff_alt < full_eff_target_alt * (1 + tol), full_eff_alt)
        self.assertTrue(full_eff_alt > full_eff_target_alt * (1 - tol), full_eff_alt)
        self.assertTrue(part_eff_alt < part_eff_target_alt * (1 + tol), part_eff_alt)
        self.assertTrue(part_eff_alt > part_eff_target_alt * (1 - tol), part_eff_alt)

    @staticmethod
    def _get_generator():
        chlr = cp.Chiller(
            ref_cap=300,
            ref_cap_unit="ton",
            full_eff=0.610,
            full_eff_unit="kW/ton",
            part_eff=0.520,
            part_eff_unit="kW/ton",
            compressor_type="screw",
            condenser_type="water",
            compressor_speed="constant",
        )
        gen = cp.Generator(chlr, method="nearest_neighbor", random_seed=1)
        gen.generate_set_of_curves(agg_only=True)
        return gen

    def test_individuals_are_independent(self):
        gen = self._get_generator()
        base = gen.set_of_base_curves
        base_values = gen.identify_individual(base)

        # New individuals do not modify the ones they are created from
        individual = gen.individual([base])
        individual_values = gen.identify_individual(individual)
        mutated = gen.perform_mutation(individual)
        self.assertEqual(gen.identify_individual(base), base_values)
        self.assertEqual(gen.identify_individual(individual), individual_values)
        self.assertNotEqual(individual_values, base_values)
        self.assertNotEqual(gen.identify_individual(mutated), individual_values)

        # The equipment is not copied
        for set_of_curves in [individual, mutated]:
            for curve, base_curve in zip(set_of_curves.curves, base.curves):
                self.assertIsNot(curve, base_curve)
                self.assertIs(curve.eqp, base_curve.eqp)

    def test_individuals_are_rated_once(self):
        gen = self._get_generator()
        first = gen.individual([gen.set_of_base_curves])
        second = gen.perform_mutation(first)
        pop = [first, second, first.copy_curves()]
        with patch.object(gen, "calc_rating", wraps=gen.calc_rating) as calc_rating:
            fitnesses = gen.calc_fit(pop)
            # Full and part load ratings for two unique individuals
            self.assertEqual(calc_rating.call_count, 4)
            self.assertEqual(fitnesses[0], fitnesses[2])

            # Already rated
            self.assertEqual(gen.calc_fit(pop), fitnesses)
            self.assertEqual(calc_rating.call_count, 4)

            # Modified individuals are rated again
            first.curves[0].coeff1 += 0.01
            gen.calc_fit(pop)
            self.assertEqual(calc_rating.call_count, 6)

    def _crossover(self, equipment, vars):
        """Crossover two parents for which all coefficients are respectively 1.0 and 2.0"""
        gen = cp.Generator(
            equipment, method="nearest_neighbor", vars=vars, random_seed=1
        )
        gen.generate_set_of_curves(agg_only=True)
        parents = []
        for value in [1.0, 2.0]:
            parent = cp.SetofCurves()
            parent.eqp = equipment
            for base_curve in gen.set_of_base_curves.curves:
                curve = cp.Curve(eqp=equipment, c_type=base_curve.type)
                curve.out_var = base_curve.out_var
                for i in range(1, curve.nb_coeffs() + 1):
                    setattr(curve, f"coeff{i}", value)
                parent.curves.append(curve)
            parents.append(parent)
        gen.pop = [None] * 10
        gen.perform_crossover(list(parents))
        self.assertEqual(len(gen.pop), 10)

        # Parents are not modified
        for parent, value in zip(gen.pop[:2], [1.0, 2.0]):
            for curve in parent.curves:
                self.assertEqual(set(self._coeffs(curve)), {value})
        return gen.pop[2:]

    @staticmethod
    def _coeffs(curve):
        return [getattr(curve, f"coeff{i}") for i in range(1, curve.nb_coeffs() + 1)]

    def test_crossover(self):
        chlr = cp.Chiller(
            ref_cap=300,
            ref_cap_unit="ton",
            full_eff=0.610,
            full_eff_unit="kW/ton",
            part_eff=0.520,
            part_eff_unit="kW/ton",
            compressor_type="screw",
            condenser_type="water",
            compressor_speed="constant",
        )
        for child in self._crossover(chlr, ["eir-f-t", "eir-f-plr"]):
            for curve in child.curves:
                coeffs = self._coeffs(curve)
                if curve.out_var == "cap-f-t":
                    # Not part of the variables to modify
                    self.assertEqual(len(set(coeffs)), 1)
                else:
                    # Coefficients come from both parents
                    self.assertEqual(set(coeffs), {1.0, 2.0})
                    self.assertNotEqual(coeffs[0], coeffs[1])

    def test_crossover_part_load_fraction(self):
        dx = cp.UnitaryDirectExpansion(
            compressor_type="scroll",
            ref_net_cap=35000,
            full_eff=11.55,
            full_eff_unit="eer",
            part_eff=14.8,
            part_eff_unit="eer",
        )
        for child in self._crossover(dx, ["eir-f-t", "plf-f-plr"]):
            for curve in child.curves:
                expected = 2 if curve.out_var == "eir-f-t" else 1
                self.assertEqual(len(set(self._coeffs(curve))), expected)
