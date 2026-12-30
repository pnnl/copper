from unittest import TestCase
from unittest.mock import patch
import copper as cp


class TestAlgorithm(TestCase):
    def test_no_matching_curves_for_aggregation(self):
        chlr = cp.Chiller(
            ref_cap=300,
            ref_cap_unit="ton",
            full_eff=0.610,
            full_eff_unit="kW/ton",
            part_eff=0.520,
            part_eff_unit="kW/ton",
            compressor_type="scroll",
            condenser_type="water",
            compressor_speed="variable",
        )

        # Keep the no-match case independent of future library additions.
        with patch.object(chlr, "get_curves_from_lib", return_value=[]):
            for method in ("nearest_neighbor", "weighted_average"):
                with self.subTest(method=method):
                    with self.assertRaisesRegex(ValueError, "No matching curve sets"):
                        chlr.generate_set_of_curves(method=method, agg_only=True)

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

    def test_best_match_normalization(self):
        """Library curves should be scaled to 1.0 at rated conditions without changing their shape."""
        for ref_cap, model in [(100, "ect_lwt"), (1000, "ect_lwt"), (1000, "lct_lwt")]:
            with self.subTest(ref_cap=ref_cap, model=model):
                chlr = cp.Chiller(
                    ref_cap=ref_cap,
                    ref_cap_unit="ton",
                    full_eff=0.56,
                    full_eff_unit="kW/ton",
                    part_eff=0.48,
                    part_eff_unit="kW/ton",
                    compressor_type="centrifugal",
                    condenser_type="water",
                    compressor_speed="constant",
                    model=model,
                )
                gen = cp.Generator(chlr, method="best_match")
                base_curves = gen.generate_set_of_curves(agg_only=True)[0]
                lib, _ = chlr.get_lib_and_filters()
                lib_curves = lib.get_set_of_curves_by_name(base_curves.name)

                for curve, lib_curve in zip(base_curves.curves, lib_curves.curves):
                    self.assertAlmostEqual(curve.get_out_reference(chlr), 1.0)
                    factor = 1 / lib_curve.get_out_reference(chlr)
                    self.assertAlmostEqual(curve.coeff2, lib_curve.coeff2 * factor)
                    if curve.out_var == "eir-f-plr" and lib_curve.out_max == 1.0:
                        self.assertEqual(curve.out_max, 1.0)

                # The full load efficiency should be the one of the chiller
                self.assertAlmostEqual(chlr.calc_rated_eff("full"), 0.56, places=3)

    def test_best_match_single_curve_normalized(self):
        """Curves should be normalized when only one type of curve is modified."""
        chlr = cp.Chiller(
            ref_cap=1000,
            ref_cap_unit="ton",
            full_eff=0.55,
            full_eff_unit="kW/ton",
            part_eff=0.45,
            part_eff_unit="kW/ton",
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="variable",
        )
        gen = cp.Generator(chlr, method="best_match", vars=["eir-f-plr"], random_seed=1)
        curves = gen.generate_set_of_curves()
        self.assertIsNotNone(curves)
        for curve in curves:
            self.assertLess(abs(curve.get_out_reference(chlr) - 1), 0.0075)

    def test_unmet_targets_message(self):
        """A message with the closest solution should be logged if no solution is found."""
        chlr = cp.Chiller(
            ref_cap=100,
            ref_cap_unit="ton",
            full_eff=0.7,
            full_eff_unit="kW/ton",
            part_eff=0.58,
            part_eff_unit="kW/ton",
            compressor_type="centrifugal",
            condenser_type="water",
            compressor_speed="variable",
        )
        gen = cp.Generator(
            chlr, method="best_match", vars=["cap-f-t"], random_seed=1, max_gen=2
        )
        with self.assertLogs(level="WARNING") as captured:
            self.assertIsNone(gen.generate_set_of_curves())
        self.assertIn("Closest solution", captured.output[-1])
        self.assertIn("Modified curves: cap-f-t", captured.output[-1])
        self.assertIn("consider adding other output variables", captured.output[-1])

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

    def test_error_fitness(self):
        gen = self._get_generator()
        # Differences between errors within the tolerance are negligible
        within = gen.determine_error_fitness(1 + 0.5 * gen.tol, 1.0)
        self.assertLess(within, 0.01 * gen.tol)
        # Meeting all targets is better than perfectly meeting one and missing another
        balanced = 2 * within
        unbalanced = gen.determine_error_fitness(
            1.0, 1.0
        ) + gen.determine_error_fitness(1 + 2 * gen.tol, 1.0)
        self.assertLess(balanced, unbalanced)
        # Errors are relative to the target
        self.assertAlmostEqual(
            gen.determine_error_fitness(1.1, 1.0), gen.determine_error_fitness(11, 10)
        )

    def test_curve_change_fitness(self):
        gen = self._get_generator()
        base = gen.set_of_base_curves
        self.assertEqual(gen.determine_curve_change_fitness(base), 0.0)

        # The fitness increases with the difference from the base set of curves
        fitnesses = []
        for change in [0.1, 0.2]:
            changed = base.copy_curves()
            changed.curves[0].coeff1 += change
            fitnesses.append(gen.determine_curve_change_fitness(changed))
        self.assertGreater(fitnesses[0], 0.0)
        self.assertGreater(fitnesses[1], fitnesses[0])

        # Curves with negative values are heavily penalized
        negative = base.copy_curves()
        negative.curves[0].coeff1 -= 2.0
        self.assertGreater(gen.determine_curve_change_fitness(negative), 1.0)

    def test_mutation_maintains_reference(self):
        gen = self._get_generator()
        gen.vars = ["eir-f-t"]
        base = gen.set_of_base_curves
        idx = [c.out_var for c in base.curves].index("eir-f-t")
        initial = base.curves[idx].get_out_reference(gen.equipment)
        for probability, maintained in [(1.0, True), (0.0, False)]:
            with patch("copper.generator.MAINTAIN_REFERENCE_PROBABILITY", probability):
                outputs = [
                    gen.perform_mutation(base)
                    .curves[idx]
                    .get_out_reference(gen.equipment)
                    for _ in range(20)
                ]
            max_change = max(abs(output - initial) for output in outputs)
            self.assertEqual(max_change < 1e-9, maintained)

    def test_best_performer_is_kept(self):
        gen = self._get_generator()
        gen.target, gen.target_alt = gen.equipment.part_eff, 0
        gen.pop = gen.generate_population([gen.set_of_base_curves])
        best_fitness = min(gen.calc_fit(gen.pop))
        for _ in range(10):
            gen.evolve_population(gen.pop)
            self.assertEqual(len(gen.pop), gen.pop_size)
            fitness = min(gen.calc_fit(gen.pop))
            self.assertLessEqual(fitness, best_fitness)
            best_fitness = fitness

    def test_two_targets(self):
        for seed in [1, 2, 3]:
            chlr = cp.Chiller(
                ref_cap=300,
                ref_cap_unit="ton",
                full_eff=0.65,
                full_eff_unit="kW/ton",
                part_eff=0.48,
                part_eff_unit="kW/ton",
                full_eff_alt=0.63,
                full_eff_unit_alt="kW/ton",
                part_eff_alt=0.47,
                part_eff_unit_alt="kW/ton",
                part_eff_ref_std_alt="ahri_551/591",
                compressor_type="screw",
                condenser_type="water",
                compressor_speed="constant",
            )
            set_of_curves = chlr.generate_set_of_curves(
                vars=["eir-f-t", "eir-f-plr"],
                method="nearest_neighbor",
                tol=0.005,
                random_seed=seed,
            )
            self.assertIsNotNone(set_of_curves)

    def test_individual_number_of_attempts(self):
        gen = self._get_generator()
        base = gen.set_of_base_curves
        nb_coeffs = sum(curve.nb_coeffs() for curve in base.curves)
        with patch.object(gen, "get_random", wraps=gen.get_random) as get_random:
            for _ in range(500):
                get_random.reset_mock()
                individual = gen.individual([base])
                self.assertLess(get_random.call_count, 10 * nb_coeffs)
                for curve in individual.curves:
                    self.assertGreaterEqual(curve.get_out_reference(gen.equipment), 0)

        # Coefficients are not modified if no suitable value can be found
        with patch.object(gen, "get_random", return_value=-1e6):
            individual = gen.individual([base])
        self.assertEqual(
            gen.identify_individual(individual), gen.identify_individual(base)
        )

    def test_small_population(self):
        gen = self._get_generator()
        for pop_size in [2, 3, 5]:
            gen = cp.Generator(
                gen.equipment,
                method="nearest_neighbor",
                pop_size=pop_size,
                max_gen=5,
                tol=1e-9,
                random_seed=1,
            )
            # Completes without meeting the target
            self.assertIsNone(gen.generate_set_of_curves())

    def test_default_vars_normalization(self):
        # All curves are modified by default, they should all be normalized
        for model in ["ect_lwt", "lct_lwt"]:
            chlr = cp.Chiller(
                ref_cap=500,
                ref_cap_unit="ton",
                full_eff=0.56,
                full_eff_unit="kW/ton",
                part_eff=0.48,
                part_eff_unit="kW/ton",
                compressor_type="centrifugal",
                condenser_type="water",
                compressor_speed="variable",
                model=model,
            )
            tol = 0.005
            set_of_curves = chlr.generate_set_of_curves(
                method="nearest_neighbor", tol=tol, random_seed=1
            )
            self.assertEqual(len(set_of_curves), 3)
            for curve in set_of_curves:
                self.assertLessEqual(abs(curve.get_out_reference(chlr) - 1), tol)

    def test_normalization_errors(self):
        gen = self._get_generator()
        curves = gen.set_of_base_curves.copy_curves()
        for curve in curves.curves:
            curve.coeff1 += 0.1
        for vars, nb_errors in [
            ("", 3),
            (["eir-f-t", "eir-f-plr"], 2),
            (["cap-f-t"], 1),
            # Constrained by the full load efficiency target
            (["eir-f-t"], 0),
        ]:
            gen.vars = vars
            errors = gen.get_normalization_errors(curves.curves)
            self.assertEqual(len(errors), nb_errors)
            for error in errors:
                self.assertAlmostEqual(error, 0.1, places=2)
            self.assertEqual(
                gen.determine_normalization_fitness(curves) > 0, bool(errors)
            )

    def test_missing_part_load_efficiency(self):
        chiller = {
            "ref_cap": 300,
            "ref_cap_unit": "ton",
            "full_eff": 0.61,
            "full_eff_unit": "kW/ton",
            "compressor_type": "screw",
            "condenser_type": "water",
            "compressor_speed": "constant",
        }
        dx = {
            "ref_net_cap": 35000,
            "full_eff": 11.5,
            "full_eff_unit": "eer",
            "compressor_type": "scroll",
        }
        for eqp_class, args in [
            (cp.Chiller, chiller),
            (cp.Chiller, {**chiller, "part_eff": 0, "part_eff_unit": "kW/ton"}),
            (cp.UnitaryDirectExpansion, dx),
        ]:
            for method in ["best_match", "nearest_neighbor"]:
                with self.subTest(eqp=eqp_class.__name__, args=args, method=method):
                    # The part load efficiency is a target of the genetic algorithm
                    with self.assertRaisesRegex(ValueError, "part_eff"):
                        eqp_class(**args).generate_set_of_curves(
                            method=method, max_gen=2, random_seed=1
                        )
                    # It is not needed to only get the base curves
                    self.assertTrue(
                        eqp_class(**args).generate_set_of_curves(
                            method=method, agg_only=True
                        )
                    )

    def test_missing_part_load_efficiency_unit(self):
        # The unit of the full load efficiency is used, as for unitary DX equipment
        coeffs = []
        for unit in ["cop", ""]:
            chlr = cp.Chiller(
                ref_cap=300,
                ref_cap_unit="ton",
                full_eff=5.77,
                full_eff_unit="cop",
                part_eff=6.76,
                part_eff_unit=unit,
                compressor_type="screw",
                condenser_type="water",
                compressor_speed="constant",
            )
            curves = chlr.generate_set_of_curves(
                vars=["eir-f-plr"],
                method="nearest_neighbor",
                tol=0.005,
                random_seed=1,
            )
            self.assertAlmostEqual(
                chlr.calc_rated_eff("part", unit="cop"), 6.76, delta=6.76 * 0.005
            )
            coeffs.append([c.coeff1 for c in curves])
        self.assertEqual(coeffs[0], coeffs[1])
