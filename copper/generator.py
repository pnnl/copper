"""
generator.py
====================================
The generator module of Copper deals with generating performance curves.
It currently uses a genetic algorithm to find sets of curves that match user equipment definitions.
"""

import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import copy
import random
import logging

from copper.library import *
from copper.curves import *
from copper.constants import (
    CURVE_CHANGE_WEIGHT,
    MAINTAIN_REFERENCE_PROBABILITY,
    MAX_COEFFICIENT_ATTEMPTS,
    MAX_FITNESS,
    NON_PHYSICAL_PENALTY,
    TOLERANCE_FRACTION,
    WITHIN_TOLERANCE_WEIGHT,
)
from copper.exceptions import InsufficientCapacityError

location = os.path.dirname(os.path.realpath(__file__))
chiller_lib = os.path.join(location, "data", "chiller_curves.json")


class Generator:
    def __init__(
        self,
        equipment,
        method="best_match",
        pop_size=100,
        tol=0.005,
        max_gen=300,
        vars="",
        sFac=0.5,
        retain=0.2,
        random_select=0.1,
        mutate=0.95,
        bounds=(6, 10),
        base_curves=[],
        random_seed=None,
        num_nearest_neighbors=10,
        max_restart=None,
    ):
        self.equipment = equipment
        self.method = method
        self.pop_size = pop_size
        self.tol = tol
        self.max_gen = max_gen
        self.max_restart = max_restart
        if len(vars) == 0:
            vars = list(getattr(equipment, "default_vars", []))
        self.vars = vars
        self.sFac = sFac
        self.retain = retain
        self.random_select = random_select
        self.mutate = mutate
        self.bounds = bounds
        self.base_curves = base_curves
        self.scores = {}
        self.base_curves_outputs = None

        self.num_nearest_neighbors = num_nearest_neighbors

        if isinstance(random_seed, int):
            random.seed(random_seed)

    def generate_set_of_curves(self, verbose=False, agg_only=False):
        """Generate set of curves using genetic algorithm.

        :param str verbose: Output results at each generation.
        :return: Set of curves
        :rtype: SetofCurves

        """
        self.target = self.equipment.part_eff
        self.full_eff = self.equipment.full_eff
        self.target_alt = self.equipment.part_eff_alt
        self.full_eff_alt = self.equipment.full_eff_alt

        if not agg_only and not self.target:
            message = "The part load efficiency (`part_eff`) of the equipment is needed to generate curves, except when `agg_only` is used."
            logging.error(message)
            raise ValueError(message)

        is_library_match = False
        if len(self.base_curves) == 0:
            if self.method == "best_match":
                is_library_match = True
                lib, filters = self.equipment.get_lib_and_filters()
                self.base_curves = [lib.find_base_curves(filters, self.equipment)]
            else:
                seed_curves = self.equipment.get_seed_curves()
                ranges, misc_attr = self.equipment.ranges, self.equipment.misc_attr
                if self.method == "nearest_neighbor":
                    self.base_curve = seed_curves.get_aggregated_set_of_curves(
                        ranges=ranges,
                        misc_attr=misc_attr,
                        method="NN_weighted_average",
                        N=self.num_nearest_neighbors,
                    )
                    self.base_curves = [self.base_curve]
                    self.df, _ = seed_curves.nearest_neighbor_sort(
                        target_attr=misc_attr, N=self.num_nearest_neighbors
                    )
                elif self.method == "weighted_average":
                    self.base_curve = seed_curves.get_aggregated_set_of_curves(
                        ranges=ranges, misc_attr=misc_attr, method="weighted_average"
                    )
                    self.base_curves = [self.base_curve]
                    self.df, _ = seed_curves.nearest_neighbor_sort(
                        target_attr=misc_attr
                    )
                else:
                    logging.error(
                        f"{self.method} is not a valid aggregation method. Choices are `best_match`, `nearest_neighbor`, and `weighted_average`."
                    )
                    raise ValueError("Generator failed.")
        if len(self.base_curves) == 0:
            logging.error(
                "The base set of curves needed by the generator could not be generated. Please check input and library entries."
            )
            raise ValueError("Generator failed.")
        self.set_of_base_curves = self.base_curves[0]
        self.set_of_base_curves.eqp = self.equipment
        self.set_of_base_curves.eqp.set_of_curves = self.set_of_base_curves.curves
        if is_library_match:
            # Curves from the library can be relative to other conditions than the rated
            # conditions, which are the ones used to define the equipment
            self.set_of_base_curves.normalize_at_rated_conditions(self.equipment)
            # The reference data from the library is the one of the matched equipment
            self.equipment.update_curves_ref_data(self.set_of_base_curves.curves)
        self.base_curves_outputs = None
        self.base_curves_data = {}
        for curve in self.set_of_base_curves.curves:
            self.base_curves_data[
                curve.out_var
            ] = self.set_of_base_curves.get_data_for_plotting(curve, False)

        # Return if aggregation is only needed
        if agg_only:
            return self.base_curves
        else:
            # Run generator
            res = self.run_ga(curves=self.base_curves, verbose=verbose)
            if res is None:
                return
            else:
                return self.equipment.set_of_curves

    def run_ga(self, curves, verbose=False):
        """Run genetic algorithm.

        :param copper.curves.SetofCurves curves: Initial set of curves to be modified by the algorithm
        :param str verbose: Output results at each generation.
        :return: Final population of sets of curves
        :rtype: list

        """

        self.pop = []
        gen = 0
        restart = 0
        self.equipment.curves = curves
        self.scores = {}

        while not self.is_target_met():
            self.pop = self.generate_population(curves)
            while not self.is_target_met():
                if gen >= self.max_gen:
                    break
                self.evolve_population(self.pop)
                gen += 1
                if verbose:
                    if self.target_alt > 0:
                        part_rating_alt = round(
                            self.calc_rating(
                                eff_type="part",
                                unit=self.equipment.part_eff_unit_alt,
                                alt=True,
                                apply_modifiers_at_full_load=True,
                            ),
                            4,
                        )
                    else:
                        part_rating_alt = "n/a"
                    if self.full_eff_alt > 0:
                        full_rating_alt = round(
                            self.calc_rating(
                                eff_type="full",
                                unit=self.equipment.full_eff_unit_alt,
                                alt=True,
                                apply_modifiers_at_full_load=True,
                            ),
                            4,
                        )
                    else:
                        full_rating_alt = "n/a"
                    part_eff = round(
                        self.calc_rating(
                            eff_type="part",
                            unit=self.equipment.part_eff_unit,
                            apply_modifiers_at_full_load=True,
                        ),
                        4,
                    )
                    full_eff = round(
                        self.calc_rating(
                            eff_type="full",
                            unit=self.equipment.full_eff_unit,
                            apply_modifiers_at_full_load=True,
                        ),
                        4,
                    )
                    logging.info(
                        f"GEN: {gen}, part load efficiency: {part_eff} {(self.equipment.part_eff_unit or self.equipment.full_eff_unit).upper()}, full load efficiency: {full_eff} {self.equipment.full_eff_unit.upper()}"
                    )
                max_gen = gen

            if not self.is_target_met():
                if self.max_restart is not None:
                    if restart < self.max_restart:
                        logging.warning(
                            f"Target not met after {self.max_gen} generations; Restarting the generator."
                        )
                        gen = 0
                        restart += 1
                        part_eff = round(
                            self.calc_rating(
                                eff_type="part",
                                unit=self.equipment.part_eff_unit,
                                apply_modifiers_at_full_load=True,
                            ),
                            4,
                        )
                        full_eff = round(
                            self.calc_rating(
                                eff_type="full",
                                unit=self.equipment.full_eff_unit,
                                apply_modifiers_at_full_load=True,
                            ),
                            4,
                        )
                        logging.info(
                            f"GEN: {gen}, part load efficiency: {part_eff} {(self.equipment.part_eff_unit or self.equipment.full_eff_unit).upper()}, full load efficiency: {full_eff} {self.equipment.full_eff_unit.upper()}"
                        )
                    else:
                        logging.critical(
                            f"Target not met after {self.max_restart} restart; No solution was found."
                        )
                        self.log_unmet_targets()
                        return
                else:
                    logging.critical(
                        f"Target not met after {self.max_gen} generations; No solution was found."
                    )
                    self.log_unmet_targets()
                    return

        logging.info("Target met after {} generations.".format(gen))
        return self.pop

    def log_unmet_targets(self):
        """Log the ratings of the best set of curves, and the curves that were modified, when no solution was found."""
        ratings = []
        for eff_type, target, unit in [
            ("full", self.full_eff, self.equipment.full_eff_unit),
            ("part", self.target, self.equipment.part_eff_unit),
        ]:
            rating = self.calc_rating(
                eff_type=eff_type, unit=unit, apply_modifiers_at_full_load=True
            )
            ratings.append(
                f"{eff_type} load efficiency: {rating:.4f} (target: {target:.4f})"
            )
        curves = self.equipment.set_of_curves
        modified = sorted({c.out_var for c in curves if self.is_modified(c)})
        message = f"Closest solution: {', '.join(ratings)}. Modified curves: {', '.join(modified)}."
        if len(modified) < len({c.out_var for c in curves}):
            message += " Modifying these curves only might not be sufficient to meet the targets, consider adding other output variables to `vars`."
        logging.warning(message)

    def calc_rating(self, **kwargs):
        """Calculate the rated efficiency of the equipment with its current set of curves.

        :param kwargs: Arguments passed to the `calc_rated_eff` method of the equipment
        :return: Rated efficiency, infinity if the curves do not provide enough capacity for the equipment to be rated
        :rtype: float

        """
        try:
            return self.equipment.calc_rated_eff(**kwargs)
        except InsufficientCapacityError:
            return float("inf")

    def is_target_met(self):
        """Check if the objective of the optimization through the algorithm have been met.

        :return: Verification result
        :rtype: bool

        """
        if self.equipment.set_of_curves == "":
            return False

        part_rating = self.calc_rating(
            eff_type="part",
            unit=self.equipment.part_eff_unit,
            apply_modifiers_at_full_load=True,
        )
        full_rating = self.calc_rating(
            eff_type="full",
            unit=self.equipment.full_eff_unit,
            apply_modifiers_at_full_load=True,
        )
        part_rating_alt = 0
        if self.target_alt > 0:
            part_rating_alt = self.calc_rating(
                eff_type="part",
                unit=self.equipment.part_eff_unit_alt,
                alt=True,
                apply_modifiers_at_full_load=True,
            )
        full_rating_alt = 0
        if self.full_eff_alt > 0:
            full_rating_alt = self.calc_rating(
                eff_type="full",
                unit=self.equipment.full_eff_unit_alt,
                alt=True,
                apply_modifiers_at_full_load=True,
            )

        # Curves should be normalized
        normalization_errors = self.get_normalization_errors(
            self.equipment.set_of_curves
        )

        if (
            (part_rating <= self.target * (1 + self.tol))
            and (part_rating >= self.target * (1 - self.tol))
            and (part_rating_alt <= self.target_alt * (1 + self.tol))
            and (part_rating_alt >= self.target_alt * (1 - self.tol))
            and (full_rating <= self.full_eff * (1 + self.tol))
            and (full_rating >= self.full_eff * (1 - self.tol))
            and (full_rating_alt <= self.full_eff_alt * (1 + self.tol))
            and (full_rating_alt >= self.full_eff_alt * (1 - self.tol))
            and all(error <= self.tol for error in normalization_errors)
            # and self.check_gradients()
        ):
            return True
        else:
            return False

    def check_gradients(self):
        """Check if the objective of the gradient of the three curves are monotonic and have the sign we expect.

        :return: Verification result
        :rtype: bool

        """
        # The expected gradients are not defined for all types of equipment
        gradient_signs = self.equipment.gradient_signs
        if len(gradient_signs) == 0 or self.equipment.set_of_curves == "":
            return False

        grad_list = []
        for c in self.equipment.set_of_curves:
            if c.out_var not in gradient_signs:
                raise ValueError("this curve output has not been implemented")

            x, y = self.set_of_base_curves.get_data_for_plotting(c, False)
            grad_list.append(
                self.compute_grad(x=x, y=y, sign_val=gradient_signs[c.out_var])
            )

        return bool(np.all(np.asarray(grad_list)))

    def compute_grad(self, x, y, sign_val, threshold=1e-5):
        """Check, for a single curve, if the gradient has the sign we expect. called by check_gradients.

        :return: Verification result
        :rtype: bool

        """
        grad = np.around(
            np.gradient(y, x), 2
        )  # add a small number to get rid of very small negative values
        grad[
            np.abs(grad) <= threshold
        ] = 0  # making sure that small gradients are set to zero to avoid
        sign = np.sign(grad)

        if np.all(np.asarray(y) == 0):  # all values are false
            return False
        elif np.all(
            sign != -sign_val
        ):  # include 0 and +1/-1 gradients. but not gradients of the opposite sign
            return True
        else:
            return False

    def generate_population(self, curves):
        """Generate population of sets of curves.

        :param copper.curves.SetofCurves curves: Initial set of curves to be modified by the algorithm
        :return: Verification result
        :rtype: bool

        """
        pop = []
        for _ in range(self.pop_size):
            pop.append(self.individual(curves))
        return pop

    def get_random(self):
        """Generate random number between two bounds.

        :return: Randomly generated value
        :rtype: float

        """
        while True:
            val = float(
                random.randrange(-99999, 99999)
                / 10 ** (random.randint(self.bounds[0], self.bounds[1]))
            )
            if val != 0:
                return val

    def individual(self, curves):
        """Create new individual.

        :param copper.curves.SetofCurves curves: Initial set of curves to be modified by the algorithm
        :return: New set of curves randomly modified
        :rtype: SetofCurves

        """
        new_curves = curves[0].copy_curves()
        for i, curve in enumerate(new_curves.curves):
            # Modify degradation coefficient instead of curve coefficients
            # for equipment using part load fraction degradation curve
            # such as unitary DX equipment
            if curve.out_var == "plf-f-plr" and "plf-f-plr" in self.vars:
                # Randomly choose another degradation coefficient (between 0 and 0.5)
                self.equipment.degradation_coefficient = (
                    random.randrange(25, 125, 1) / 500.0
                )
                setattr(
                    curve,
                    "coeff1",
                    1 - self.equipment.degradation_coefficient,
                )
                setattr(
                    curve,
                    "coeff2",
                    self.equipment.degradation_coefficient,
                )
            elif self.is_modified(curve):
                for idx in range(1, curve.nb_coeffs() + 1):
                    name = "coeff{}".format(idx)
                    coeff = getattr(curve, name)
                    # Always start from the initial coefficient, accumulating random values
                    # until the output is not negative could take an unlimited number of
                    # attempts
                    for _ in range(MAX_COEFFICIENT_ATTEMPTS):
                        setattr(curve, name, coeff + self.get_random())
                        if curve.get_out_reference(self.equipment) >= 0:
                            break
                    else:
                        setattr(curve, name, coeff)
        return new_curves

    def identify_individual(self, set_of_curves):
        """Get an identifier for an individual, individuals with the same identifier have the same ratings.

        :param copper.curves.SetofCurves set_of_curves: Set of curves
        :return: Values of all the attributes of the curves, except the equipment
        :rtype: tuple

        """
        return tuple(
            tuple(value for name, value in vars(curve).items() if name != "eqp")
            for curve in set_of_curves.curves
        )

    def calc_fit(self, pop):
        """Calculate fitness of each individual in a population.

        :param list pop: Population
        :return: Fitness score of each individual
        :rtype: list

        """
        # Rate each unique individual once, most individuals are either identical to others
        # or were already rated as part of the previous call
        previous_scores = self.scores
        self.scores = {}
        keys = [self.identify_individual(curves) for curves in pop]
        for key, curves in zip(keys, pop):
            if key not in self.scores:
                if key in previous_scores:
                    self.scores[key] = previous_scores[key]
                else:
                    fitness = (
                        self.determine_part_load_fitness(curves)
                        + self.determine_full_load_fitness(curves)
                        + self.determine_normalization_fitness(curves)
                        + self.determine_curve_change_fitness(curves)
                    )
                    # Also handles individuals for which the fitness is not a number
                    self.scores[key] = fitness if fitness < MAX_FITNESS else MAX_FITNESS

        return [self.scores[key] for key in keys]

    def determine_error_fitness(self, value, target):
        """Determine a fitness score based on the relative error between a value and its target.
        There is almost no benefit in reducing an error that is already within the tolerance. Otherwise, individuals that perfectly meet some of the targets are favored over the ones that are close to meeting all of them.

        :param float value: Value
        :param float target: Target
        :return: Fitness score
        :rtype: float

        """
        error = abs(value - target)
        if target != 0:
            error /= abs(target)
        return (
            max(0.0, error - TOLERANCE_FRACTION * self.tol)
            + WITHIN_TOLERANCE_WEIGHT * error
        )

    def fitness_scale_grading(self, pop, scaling=True):
        """Calculate fitness, scale, and grade for a population.

        :param list pop: Population of individual, i.e. list of curves
        :param bool scaling: Linearly scale fitness scores
        :return: List sets of curves graded by fitness scores
        :rtype: list

        """
        # Determine fitness
        overall_fitnesses = self.calc_fit(pop)

        # Scaling
        pop_scaled = self.scale_fitnesses(overall_fitnesses, pop, scaling)

        # Grading
        pop_graded = self.grade_population(pop_scaled)

        return pop_graded

    def evolve_population(self, pop):
        """Evolve population to create a new generation.

        :param list pop: Population of individual, i.e. list of curves

        """
        # Fitness, Scaling, Grading
        pop_graded = self.fitness_scale_grading(pop)

        # Retain best performers as parents
        # At least two parents are needed for the crossover: this one and the best performer
        retain_length = max(1, int(len(pop_graded) * self.retain))
        parents = pop_graded[:retain_length]

        # Randomly add other individuals to
        # promote genetic diversity
        for individual in pop_graded[retain_length:]:
            if self.random_select > random.random():
                parents.append(individual)

        # Mutate some individuals
        for idx, individual in enumerate(parents):
            if self.mutate > random.random():
                parents[idx] = self.perform_mutation(individual)

        # Keep the best performer as is
        parents.append(pop_graded[0])

        # Crossover parents to create children
        self.perform_crossover(parents)
        self.identify_best_performer()

    def determine_part_load_fitness(self, set_of_curves):
        """Determine the part load fitness of a set of curves

        :param copper.curves.SetofCurves set_of_curves: Set of curves
        :return: Fitness score
        :rtype: float

        """
        # Temporary assign curve to equipment
        self.equipment.set_of_curves = set_of_curves.curves
        part_eff_score = self.determine_error_fitness(
            self.calc_rating(
                eff_type="part",
                unit=self.equipment.part_eff_unit,
                apply_modifiers_at_full_load=True,
            ),
            self.target,
        )
        if self.target_alt > 0:
            part_eff_score += self.determine_error_fitness(
                self.calc_rating(
                    eff_type="part",
                    unit=self.equipment.part_eff_unit_alt,
                    alt=True,
                    apply_modifiers_at_full_load=True,
                ),
                self.target_alt,
            )
        return part_eff_score

    def determine_full_load_fitness(self, set_of_curves):
        """Determine the full load fitness of a set of curves

        :param copper.curves.SetofCurves set_of_curves: Set of curves
        :return: Fitness score
        :rtype: float

        """
        # Temporary assign curve to equipment
        self.equipment.set_of_curves = set_of_curves.curves
        full_eff_score = self.determine_error_fitness(
            self.calc_rating(
                eff_type="full",
                unit=self.equipment.full_eff_unit,
                apply_modifiers_at_full_load=True,
            ),
            self.equipment.full_eff,
        )
        if self.equipment.full_eff_alt > 0:
            full_eff_score += self.determine_error_fitness(
                self.calc_rating(
                    eff_type="full",
                    unit=self.equipment.full_eff_unit_alt,
                    alt=True,
                    apply_modifiers_at_full_load=True,
                ),
                self.equipment.full_eff_alt,
            )
        return full_eff_score

    def determine_normalization_fitness(self, set_of_curves):
        """Determine the normalization fitness of a set of curves (e.g. are they normalized at rated/reference conditions?)

        :param copper.curves.SetofCurves set_of_curves: Set of curves
        :return: Fitness score
        :rtype: float

        """
        return sum(
            self.determine_error_fitness(1.0 + error, 1.0)
            for error in self.get_normalization_errors(set_of_curves.curves)
        )

    def get_normalization_errors(self, curves):
        """Get the normalization error of the curves that are modified by the algorithm. When only one curve is modified, and it is not a capacity curve, its normalization is already constrained by the full load efficiency target.

        :param list curves: List of curves
        :return: Absolute difference between the output of each curve at reference conditions and 1.0
        :rtype: list

        """
        modified_curves = [curve for curve in curves if self.is_modified(curve)]
        if len(modified_curves) == 1 and "cap" not in modified_curves[0].out_var:
            return []
        return [
            abs(1.0 - curve.get_out_reference(self.equipment))
            for curve in modified_curves
        ]

    def is_modified(self, curve):
        """Check if a curve is modified by the algorithm.

        :param copper.curves.Curve curve: Curve
        :return: True if the curve is modified by the algorithm
        :rtype: bool

        """
        return len(self.vars) == 0 or curve.out_var in self.vars

    def get_base_curves_outputs(self):
        """Get the outputs of the base set of curves over the applicable ranges of their independent variables.

        :return: For each curve, list of tuples made of the independent variables and the corresponding output
        :rtype: list

        """
        ranges = self.equipment.get_ranges()
        base_curves_outputs = []
        for curve in self.set_of_base_curves.curves:
            outputs = []
            if self.is_modified(curve):
                points = [
                    np.linspace(var_min, var_max, 5).tolist()
                    for var_min, var_max in ranges[curve.out_var]["vars_range"]
                ]
                if len(points) == 1:
                    points.append([0.0])
                outputs = [
                    (x, y, curve.evaluate(x, y)) for x in points[0] for y in points[1]
                ]
            base_curves_outputs.append(outputs)
        return base_curves_outputs

    def determine_curve_change_fitness(self, set_of_curves):
        """Determine the fitness of a set of curves based on how different it is from the base set of curves. The ratings only depend on a few operating conditions, this prevents the curves from being unrealistic at other conditions.

        :param copper.curves.SetofCurves set_of_curves: Set of curves
        :return: Fitness score
        :rtype: float

        """
        if self.base_curves_outputs is None:
            self.base_curves_outputs = self.get_base_curves_outputs()

        max_change = 0.0
        physical = True
        for curve, base_outputs in zip(set_of_curves.curves, self.base_curves_outputs):
            for x, y, base_output in base_outputs:
                output = curve.evaluate(x, y)
                max_change = max(max_change, abs(output - base_output))
                if output <= 0 < base_output:
                    physical = False
        return CURVE_CHANGE_WEIGHT * max_change + (
            0.0 if physical else NON_PHYSICAL_PENALTY
        )

    def scale_fitnesses(self, fitnesses, pop, scaling=True):
        """Scale the fitness scores to prevent best performers from dragging the whole population to a local extremum.

        :param list fitnesses: List of fitness for each set of curves
        :param list pop: List of sets of curves
        :param bool scaling: Specifies whether of not to linearly scale the fitnesses
        :return: List of tuples representing the fitness of a set of curves and the set of curves
        :rtype: list

        """
        # linear scaling: a + b * f
        # Based on "Scaling in Genetic Algorithms", Sushil J. Louis
        # https://www.cse.unr.edu/~sushil/class/gas/notes/scaling/index.html
        if scaling:
            max_f = max(fitnesses)
            min_f = min(fitnesses)
            avg_f = sum(fitnesses) / len(fitnesses)
            if min_f > (self.sFac * avg_f - max_f) / (self.sFac - 1.0):
                d = max_f - avg_f
                if d == 0:
                    a = 1
                    b = 0
                else:
                    a = (self.sFac - 1.0) * avg_f
                    b = avg_f * (max_f - (self.sFac * avg_f)) / d
            else:
                d = avg_f - min_f
                if d == 0:
                    a = 1
                    b = 0
                else:
                    a = avg_f / d
                    b = -min_f * avg_f
        else:
            a = 1
            b = 0

        pop_scaled = [
            (a * score + b, set_of_curves)
            for score, set_of_curves in zip(*[fitnesses, pop])
        ]
        return pop_scaled

    def grade_population(self, pop_scaled):
        """Grade population.

        :param list pop_scaled: List of tuples representing the fitness of a set of curves and the set of curves
        :return: List of set of curves graded from the best to the worst
        :rtype: list

        """
        pop_sorted = sorted(pop_scaled, key=lambda tup: tup[0])
        pop_graded = [item[1] for item in pop_sorted]
        return pop_graded

    def select_speeds(self, set_of_curves):
        """Randomly select the speed for which curves are modified. Modifying the curves of all speeds at once makes it unlikely to improve one of them without degrading the others.

        :param copper.curves.SetofCurves set_of_curves: Set of curves
        :return: Speeds for which the curves should be modified
        :rtype: list

        """
        speeds = sorted(
            {str(c.speed) for c in set_of_curves.curves if self.is_modified(c)}
        )
        # No random selection if there is only one speed
        return [random.choice(speeds)] if len(speeds) > 1 else speeds

    def perform_mutation(self, individual):
        """Mutate individual.

        :param copper.curves.SetofCurves individual: Set of curves
        :return: Modified indivudal
        :rtype: SetofCurves

        """
        new_individual = individual.copy_curves()
        speeds = self.select_speeds(new_individual)
        for i, curve in enumerate(new_individual.curves):
            # Modify degradation coefficient instead of curve coefficients
            # for equipment using part load fraction degradation curve
            # such as unitary DX equipment
            if curve.out_var == "plf-f-plr" and "plf-f-plr" in self.vars:
                # Randomly choose another degradation coefficient (between 0.05 and 0.5)
                self.equipment.degradation_coefficient = (
                    random.randrange(25, 125, 1) / 500.0
                )
                setattr(
                    curve,
                    "coeff1",
                    1 - self.equipment.degradation_coefficient,
                )
                setattr(
                    curve,
                    "coeff2",
                    self.equipment.degradation_coefficient,
                )
            elif self.is_modified(curve) and str(curve.speed) in speeds:
                idx = random.randint(1, curve.nb_coeffs())
                reference_output = curve.get_out_reference(self.equipment)
                setattr(
                    curve,
                    "coeff{}".format(idx),
                    getattr(curve, "coeff{}".format(idx)) + self.get_random(),
                )
                # Adjust the constant to change the shape of the curve without changing
                # its output at reference conditions
                if random.random() < MAINTAIN_REFERENCE_PROBABILITY:
                    curve.coeff1 += reference_output - curve.get_out_reference(
                        self.equipment
                    )
        return new_individual

    def perform_crossover(self, parents):
        """Crossover best individuals. Children are copies of a parent (male) for which some groups of curve coefficients are replaced by the ones of another parent (female).

        :param list parents: List of best performing individuals of the generation

        """
        parents_length = len(parents)
        desired_length = len(self.pop) - parents_length
        children = []
        while len(children) < desired_length:
            male = random.randint(0, parents_length - 1)
            female = random.randint(0, parents_length - 1)
            # Can't crossover with the same element
            if male != female:
                male = parents[male]
                female = parents[female]
                child = SetofCurves()
                child.eqp = self.equipment
                curves = []
                speeds = self.select_speeds(male)
                # male and female curves are structured the same way
                for idx, c in enumerate(male.curves):
                    # Copy as male
                    n_child_curves = copy.copy(c)
                    # The coefficients of part load fraction curves depend on each other
                    # (see `perform_mutation`) so they should not be mixed
                    if (
                        c.out_var != "plf-f-plr"
                        and self.is_modified(c)
                        and str(c.speed) in speeds
                    ):
                        if c.type == "quad":
                            positions = [[1], [2, 3]]  # cst  # x^?
                        elif c.type == "linear":
                            positions = [[1], [2]]  # cst
                        elif c.type == "cubic":
                            positions = [[1], [2, 3, 4]]  # cst  # x^?
                        elif c.type == "bi_quad":
                            positions = [
                                [1],  # cst
                                [2, 3],  # x^?
                                [4, 5],  # y^?
                                [6],
                            ]  # x*y
                        elif c.type == "bi_cub":
                            positions = [
                                [1],  # cst
                                [2, 3, 7],  # x^?
                                [4, 5, 8],  # y^?
                                [6],  # x*y
                                [9],  # x^2*y
                                [10],
                            ]  # x*y^2
                        else:
                            raise ValueError("Type of curve not yet implemented.")
                        # Alternate between female and male
                        for position in positions[::2]:
                            for s_p in position:
                                setattr(
                                    n_child_curves,
                                    "coeff{}".format(s_p),
                                    getattr(female.curves[idx], "coeff{}".format(s_p)),
                                )
                    curves.append(n_child_curves)
                child.curves = curves
                children.append(child)
        parents.extend(children)
        self.pop = parents

    def identify_best_performer(self):
        """Assign the best individual to the equipment."""
        # Re-compute fitness, scaling and grading
        pop_graded = self.fitness_scale_grading(self.pop, scaling=True)

        # Assign the equipment with the best fitness
        self.equipment.set_of_curves = pop_graded[0].curves
