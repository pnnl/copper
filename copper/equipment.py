"""
equipment.py
====================================
This is the equipment module of Copper. The module includes function that can be used by all types of equipment included in Copper.
"""

from copper.units import *
from copper.generator import *


class Equipment:
    # Name of the attribute (and library field) corresponding to the reference capacity
    ref_cap_var = None

    # Output variables of the curves modified by the generator by default, all of them if empty
    default_vars = []

    # Expected sign of the gradient of the curves for each output variable
    gradient_signs = {}

    # Input fields of the equipment that are not read from the library, their default values are used
    lib_ignored_fields = []

    # Indicate if the part load efficiency from the library is replaced by a calculated one
    recalculate_lib_part_eff = True

    def __init__(self):
        self.plotting_range = {}
        self.type = None
        self.full_eff_alt = None
        self.full_eff_unit_alt = None
        self.full_eff = None
        self.full_eff_unit = None

    def convert_to_deg_c(value, unit="degF"):
        """Helper function to convert equipment data to degree F.

        :param float value: Value to convert to degree C
        :return: Value converted to degree C
        :rtype: float
        """
        if unit == "degF":
            curr_value = Units(value, unit)
            return curr_value.conversion("degC")
        else:
            return value

    def get_ref_values(self, out_var):
        """Get equipment reference/rated independent variables values (temperature and part load ratio) for an output variable (e.g., eir-f-t, eir-f-plr, cap-f-t).

        :param str out_var: Output variable
        :return: List of reference values
        :rtype: list

        """
        if "x2_norm" in list(self.plotting_range[out_var].keys()):
            return [
                self.plotting_range[out_var]["x1_norm"],
                self.plotting_range[out_var]["x2_norm"],
            ]
        else:
            return [self.plotting_range[out_var]["x1_norm"], 0.0]

    def set_curve_ref_attributes(self, curve):
        """Assign equipment specific reference attributes to a new curve. Equipment that need such attributes should override this method.

        :param copper.curves.Curve curve: Curve associated with the equipment

        """
        pass

    def get_curve_ref_values(self, curve):
        """Get the values of the independent variables at which a curve of the equipment was normalized.

        :param copper.curves.Curve curve: Curve associated with the equipment
        :return: List of reference values
        :rtype: list

        """
        # Curves for the different speeds of an equipment (e.g., eir-f-t_2) use the same reference values
        return self.get_ref_values(curve.out_var.split("_")[0])

    def update_curves_ref_data(self, curves):
        """Update the reference data of curves which were not originally defined for the equipment (e.g., aggregated curves). Equipment that need such data should override this method.

        :param list curves: List of curves

        """
        pass

    def get_eir_ref(self, alt):
        """Get the reference EIR (energy input ratio) of equipment.

        :param bool alt: Specify if the alternative equipment efficiency should be used to calculate the EIR
        :return: Reference EIR
        :rtype: float

        """
        # Retrieve equipment efficiency and unit
        if alt:
            ref_eff = self.full_eff_alt
            ref_eff_unit = self.full_eff_unit_alt
        else:
            ref_eff = self.full_eff
            ref_eff_unit = self.full_eff_unit
        eff = Units(ref_eff, ref_eff_unit)
        return eff.conversion("eir")

    def generate_set_of_curves(
        self,
        method="best_match",
        pop_size=100,
        tol=0.0025,
        max_gen=300,
        vars="",
        sFac=0.5,
        retain=0.2,
        random_select=0.1,
        mutate=0.95,
        bounds=(6, 10),
        base_curves=[],
        random_seed=None,
        verbose=False,
        export_path="",
        export_format="json",
        export_name="",
        num_nearest_neighbors=10,
        max_restart=None,
        agg_only=False,
        export_units=None,
    ):
        """Generate a set of curves for a particular equipment.

        :param str method: Method used to generate the set of curves: `best_match`, `nearest_neighbor`, or `weighted_average`
        :param int pop_size: Population size used by the genetic algorithm
        :param float tol: Tolerance used by the genetic algorithm to determine if the proposed solution is acceptable
                          The lower, the more stringent
        :param int max_gen: Maximum number of generation
        :param list() vars: List of variable to run the algorithm on, by default: `eir-f-t` for unitary DX equipment, all variables for other equipment
        :param float sFac: Linear fitness normalization factor, the higher the more aggressive the normalization will be
        :param float retain: Probability of retaining an individual in the next generation
        :param float random_select: Probability of randomly selecting an individual to be part of the next generation
        :param float mutate: Probability of an individual to be mutated in the next generation
        :param tuple() bounds: Random modification bounds
        :param int random_seed: Integer that is used to initialize the random number generator, this should be used when identical results are needed from one run to another
        :param str export_path: Path of the folder where the curves should be exported, they are not exported by default
        :param str export_format: Format of the exported file: `json`, `csv`, `idf` (EnergyPlus), or `inp` (DOE-2)
        :param str export_name: Name of the exported file and curves
        :param str export_units: Units of the exported curves: `si` or `ip`, by default: `ip` for `inp`, `si` for other formats
        :return: Set of curves object generated by the genetic algorithm that matches the  definition
        :rtype: SetofCurves

        """

        if len(export_path):
            SetofCurves.check_export_units(export_format, export_units)

        ga = Generator(
            self,
            method,
            pop_size,
            tol,
            max_gen,
            vars,
            sFac,
            retain,
            random_select,
            mutate,
            bounds,
            base_curves,
            random_seed,
            num_nearest_neighbors,
            max_restart,
        )
        set_of_curves = ga.generate_set_of_curves(verbose=verbose, agg_only=agg_only)

        if len(export_path):
            set_of_curves_obj = SetofCurves()
            set_of_curves_obj.curves = set_of_curves
            set_of_curves_obj.eqp = self
            set_of_curves_obj.export(
                path=export_path,
                fmt=export_format,
                name=export_name,
                units=export_units,
            )
            return True
        else:
            return set_of_curves
