"""
curves.py
====================================
The curves module of Copper handles all operations and manipulation related to curves, set of curves, and sets of curves.
"""

import copy, warnings, json, os

warnings.simplefilter(action="ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statistics
import itertools
import logging
from copper.constants import (
    CURVE_TERMS,
    DOE2_CURVE_TYPES,
    DOE2_MAX_NAME_LENGTH,
    EXPORT_UNITS,
)
from copper.units import *


class SetsofCurves:
    def __init__(self, eqp, sets):
        self.eqp = eqp
        self.eqp_type = eqp.type
        self.sets_of_curves = sets

    def get_aggregated_set_of_curves(
        self, method="weighted_average", N=None, ranges={}, misc_attr={}
    ):
        """Determine sets of curves based on aggregation.

        :param str method: Type of aggregation, currently supported: 'average', 'median', 'weighted_average', and 'NN_weighted_average' as in nearest neighbor weighted average.
        :param int N: Number of neighbor used to the aggregation, only used when the method is 'NN_weighted_average'.
        :param dict ranges: Dictionary that defines the ranges of values for each independent variable used to calculate aggregated dependent variable values.
        :param dict misc_attr: Dictionary that provides values for the aggregated set of curves.
        :return: Aggregated set of curves
        :rtype: SetofCurves

        """
        if not self.sets_of_curves:
            raise ValueError(
                f"No matching curve sets available for {self.eqp_type} aggregation. "
                "Check the equipment filters and available library entries."
            )

        # Check that all curves are/have:
        # - the same output variables
        # - of the same type
        # - defined for the same type of units

        "first entry -> refsetofcurves"
        ref_setofcurves = self.sets_of_curves[0].list_to_dict()
        avail_types = {}
        for set_of_curves in self.sets_of_curves:
            if set(ref_setofcurves.keys()) != set_of_curves.list_to_dict().keys():
                raise ValueError(
                    "The output variables in each set of curves are not consistently the same, aggregated set of curves cannot currently be determined."
                )
            # Retrieve type curve types used for each output variables
            for c in set_of_curves.curves:
                if c.out_var in avail_types.keys():
                    avail_types[c.out_var].append(c.type)
                else:
                    avail_types[c.out_var] = [c.type]
                if not c.out_var in list(ranges.keys()):
                    raise ValueError(
                        "Ranges provided do not cover some of the output variables. Ranges: {}, output variables not found in ranges {}.".format(
                            list(ranges.keys()), c.out_var
                        )
                    )
                if c.units != ref_setofcurves[c.out_var].units:
                    raise ValueError(
                        "Curve unit mismatch, aggregated set of curves cannot currently be determined."
                    )

        input_values = {}
        # Determine values of independent variables using the user-specified ranges
        for c in self.sets_of_curves[0].curves:
            input_values[c.out_var] = []
            for vars_rng in ranges[c.out_var]["vars_range"]:
                min_val, max_val = vars_rng
                input_values[c.out_var].append(np.linspace(min_val, max_val, 20))
            # Add 0s for second independent variables for univariate curves
            if len(input_values[c.out_var]) == 1:
                input_values[c.out_var].append(np.linspace(0.0, 0.0, 20))

        output_values = {}
        # Calculate values of dependent variables using the user-specified ranges
        for idx, set_of_curves in enumerate(self.sets_of_curves):
            for c in set_of_curves.curves:
                if not "normalization" in ranges[c.out_var].keys():
                    raise ValueError(
                        "Normalization point not provided, the curve cannot be created."
                    )

                c.ref_x, c.ref_y = c.eqp.get_curve_ref_values(c)

                norm = ranges[c.out_var]["normalization"]
                if isinstance(norm, float):
                    ref_x = norm
                    ref_y = 0
                else:
                    ref_x, ref_y = norm

                output_value = [
                    c.evaluate(x, y)
                    * c.evaluate(ref_x, ref_y)
                    / c.evaluate(c.ref_x, c.ref_y)
                    for x, y in list(
                        itertools.product(
                            input_values[c.out_var][0], input_values[c.out_var][1]
                        )
                    )
                ]
                # Curves for different speeds are aggregated separately. Values are associated
                # with the index of the set of curves they come from
                output_values.setdefault((c.out_var, str(c.speed)), {})[
                    idx
                ] = output_value

        # Create new set of curves and assign its attributes based on user defined inputs
        agg_set_of_curves = SetofCurves()
        for att, att_val in misc_attr.items():
            setattr(agg_set_of_curves, att, att_val)

        # Determine aggregated values for dependent variables
        for (var, speed), vals in output_values.items():
            if method == "average":
                y_s = [list(map(lambda x: sum(x) / len(x), zip(*vals.values())))]
            elif method == "median":
                y_s = [list(map(lambda x: statistics.median(x), zip(*vals.values())))]
            elif method == "weighted_average":
                df, _ = self.nearest_neighbor_sort(target_attr=misc_attr)
                y_s = [self.calc_weighted_average(df["score"], vals)]
            elif method == "NN_weighted_average":
                # first make sure that the user has specified to pick N values
                try:
                    assert N is not None
                except AssertionError:
                    logging.critical("Need to specify number of nearest neighbors N")
                df, _ = self.nearest_neighbor_sort(target_attr=misc_attr, N=N)
                y_s = [self.calc_weighted_average(df["score"], vals)]

            data = pd.DataFrame(
                [
                    list(xs + (y,))
                    for xs, y in zip(
                        list(
                            itertools.product(
                                input_values[var][0], input_values[var][1]
                            )
                        ),
                        y_s[0],
                    )
                ]
            )
            data.columns = ["X1", "X2", "Y"]
            # Univariate curves are evaluated several times at the same points, only keep one
            # value per point. The outputs are not compared because they can be slightly
            # different (floating-point rounding), which depends on the processor
            data = data.drop_duplicates(subset=["X1", "X2"])

            # Create new curve
            new_curve = Curve(eqp=self.eqp, c_type="")  # curve type is set later on

            # Assign curve attributes, assume no min/max
            # TODO: Allow min/max to be passed by user
            new_curve.out_var = var
            new_curve.speed = speed
            new_curve.units = self.sets_of_curves[0].curves[0].units
            new_curve.x_min = -999
            new_curve.y_min = -999
            new_curve.x_max = 999
            new_curve.y_max = 999
            new_curve.out_min = -999
            new_curve.out_max = 999
            if not "normalization" in ranges[var].keys():
                raise ValueError(
                    "Normalization point not provided, the curve cannot be created."
                )
            norm = ranges[var]["normalization"]
            if isinstance(norm, float):
                ref_x = norm
                ref_y = 0
            else:
                ref_x, ref_y = norm
            new_curve.ref_x = ref_x
            new_curve.ref_y = ref_y

            # Find curves coefficients
            new_curve.regression(data, list(set(avail_types[new_curve.out_var])))

            # Normalize curve to reference point
            new_curve.normalized(data, ref_x, ref_y)

            agg_set_of_curves.curves.append(new_curve)

        # Update the reference data specific to the equipment (e.g., condenser flow rate)
        self.eqp.update_curves_ref_data(agg_set_of_curves.curves)

        return agg_set_of_curves

    def calc_weighted_average(self, scores, vals):
        """Calculate the weighted average of the outputs of curves. Sets of curves without outputs, i.e., without curve for a specific speed, are not considered.

        :param pandas.Series scores: Score of the selected sets of curves, the index should be the index of the sets of curves
        :param dict vals: Curve outputs for each set of curves, the keys should be the index of the sets of curves
        :return: Weighted average of the curve outputs
        :rtype: list

        """
        scores = scores[[idx in vals for idx in scores.index]]
        if len(scores) == 0:
            raise ValueError(
                "None of the selected sets of curves have a curve for one of the speeds."
            )
        weights = scores.values / scores.values.sum()
        return np.dot(weights, [vals[idx] for idx in scores.index]).tolist()

    def nearest_neighbor_sort(self, target_attr=None, vars=[], N=None):
        """This function performs the weighted average and the nearest neighbor approach.

        :param dict target_attr: Target attributes we want to match, efficiencies should be expressed in COP
        :param list vars: The variables we want to use to compute our l2 score. note COP will be added
        :param int N: Indicates the number of nearest neighbors to consider. N=None for weighted_average
        :param pandas.DataFrame df: Pandas DataFrame with selected chiller names and the associated weightings
        :return: Index of set_of_curve that should be the closest fit
        :rtype: int

        """

        # Get default variable if not specified
        if vars == []:
            vars = self.eqp.get_ref_vars_for_aggregation()

        if target_attr is None:
            raise ValueError("target_attr cannot be None. Enter valid attributes")

        vars_not_in_dict = self.check_vars_in_dictionary(
            vars=vars, target_attr=target_attr
        )

        try:
            assert not vars_not_in_dict
        except AssertionError as err:
            err.args = (
                "The following variables not in equipment library: ",
                vars_not_in_dict,
            )
            raise

        df_list = []
        data = {}

        if target_attr is None:
            logging.error("Enter valid attributes. Returning Empty DataFrame")
            df = pd.DataFrame
            best_idx = None
        else:
            for setofcurve in self.sets_of_curves:
                data["name"] = [setofcurve.name]
                for var in vars:
                    value = setofcurve.eqp.__dict__[var]
                    # Target efficiencies are expressed in COP
                    if var in ["full_eff", "part_eff"] and value:
                        unit = getattr(setofcurve.eqp, var + "_unit", "")
                        value = Units(value, unit).conversion("cop")
                    data[var] = [value]
                df_list.append(pd.DataFrame(data))
            # The index of the data frame is the index of the sets of curves, it should be
            # maintained when data is removed or sorted
            df = pd.concat(df_list, ignore_index=True)

            # check if there is only a single curve.
            # in that case, we select that curve, even if there are NaN values
            if len(df) == 1 and len(df.dropna()) == 0:
                for var in vars:
                    df[var] = target_attr[var]
            else:
                df = df.dropna()
            assert len(df) > 0

            if N is not None:
                df, target_attr, best_idx = self.normalize_vars(
                    df=df, target_attr=target_attr, N=N, vars=vars
                )
            else:
                df, target_attr, best_idx = self.normalize_vars(
                    df=df, target_attr=target_attr, vars=vars
                )

        return df, best_idx

    def normalize_vars(
        self,
        df,
        target_attr=None,
        vars=["ref_cap", "full_eff"],
        epsilon=0.00001,
        weights=None,
        N=None,
    ):
        """Normalize curve outputs.

        :param pandas.DataFrame df: Input DataFrame containing the variable inputs
        :param dict target_attr: Reference targets with respect to which l2 score needs to computed
        :param list vars: List of strings for variables we want to normalize
        :param list weights: Weights associated with each variable in vars
        :param int N: Number of nearest neighbors. It should be none unless method is 'NN_weighted_average'
        :return: DataFrame with added columns with normalized variables, dict with added normalized values of var in vars, index of the best curve
        :rtype: list

        """

        if weights is None:
            weights = [(1.0) / len(vars) for var in vars]

        for var in vars:
            var_name = var + "_norm"
            if len(df) == 1:
                df[var_name] = 1
            else:
                df[var_name] = (df[var] - df[var].mean()) / (df[var].std() + epsilon)

            if target_attr is not None and var in target_attr.keys():
                target_attr[var_name] = (target_attr[var] - df[var].mean()) / (
                    df[var].std() + epsilon
                )
            else:
                logging.error(
                    "Please enter valid target_attr. Also the variable name must be in dictionary"
                )
                target_attr[var_name] = None

        # compute the l2 norm
        x = -self.l2_norm(df=df, target_attr=target_attr, weights=weights, vars=vars)

        if len(df) == 1:
            df["score"] = 1
        elif N is not None:
            df["score"] = x
            # first sort and pick top N candidate
            df = df.sort_values(by="score", ascending=False)
            df = df.iloc[:N]
            df["score"] = self.softmax(df["score"])
        else:
            df["score"] = self.softmax(x)

        best_curve_idx = df.index.values[np.argmax(df["score"].values)]

        return df, target_attr, best_curve_idx

    def l2_norm(self, df, target_attr, weights, vars=["full_eff", "ref_cap"]):
        """Perform L2 normalization.

        :param pandas.DataFrame df: DataFrame containing the attributes of different equipment for a given equipment type
        :param dict target_attr: Target equipment attribute
        :param list weights: List of weights, must have the same dimensions as vars
        :param list vars: List of string containing variable names to compute the L2 normalization
        :return: L2 scores (same size as df)
        :rtype: numpy.array

        """

        norm_vars = [var + "_norm" for var in vars]
        ref_data = [target_attr[var] for var in norm_vars]
        data = df[norm_vars].values
        Y = np.matmul(np.sqrt((data - ref_data) ** 2), weights)

        return Y

    def softmax(self, x):
        """Softmax function.

        :param float x: Convert distances to scores/weights using the softmax function
        :return: Result of the softmax function
        :rtype: float

        """
        # Subtracting the maximum does not change the result but avoids dividing by 0 when all
        # the distances are large
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x, axis=0)

    def check_vars_in_dictionary(self, vars, target_attr):
        """Function to check that the vars specified by the user exists in 'target_attr'.

        :param list vars: Variable to calculate weights with, as specified by the user
        :param list target_attr: Target attributes
        :return: List of variables not in 'target_attr'
        :rtype: list

        """
        not_in_dict = []
        for var in vars:
            if var not in target_attr.keys():
                not_in_dict.append(var)

        return not_in_dict


class SetofCurves:
    def __init__(self):
        self.name = ""
        self.curves = []
        self.eqp = ""

    def copy_curves(self):
        """Copy the set of curves. The curves are copied but the equipment that they are associated with is not, which is much faster than a deep copy.

        :return: Copy of the set of curves
        :rtype: SetofCurves

        """
        new_set_of_curves = copy.copy(self)
        new_set_of_curves.curves = [copy.copy(curve) for curve in self.curves]
        return new_set_of_curves

    def normalize_at_rated_conditions(self, eqp):
        """Express the curves relative to the performance at the rated conditions of an equipment. All curves are scaled so their output is 1.0 at these conditions, their shape remains the same.

        The reference capacity and efficiency associated with the original curves do not apply to the scaled curves, see `get_rated_modifiers`.

        :param eqp: Instance of the equipment in Copper (e.g. copper.chiller.Chiller)

        """
        for curve in self.curves:
            ref_output = curve.get_out_reference(eqp)
            if not ref_output > 0:
                raise ValueError(
                    f"The {curve.out_var} curve of {self.name} cannot be normalized, its output at rated conditions is {ref_output}."
                )
            out_max = curve.out_max
            curve.scale(1 / ref_output)
            if curve.out_var == "eir-f-plr" and out_max == 1.0:
                # The output cannot be higher than at full load, this also applies to the
                # scaled curve
                curve.out_max = out_max
            curve.ref_x, curve.ref_y = eqp.get_ref_values(curve.out_var)

    def get_rated_modifiers(self, eqp):
        """Get the capacity and EIR modifiers of the set of curves at the rated conditions of an equipment. The curves for the highest speed are used.

        :param eqp: Instance of the equipment in Copper (e.g. copper.chiller.Chiller)
        :return: Capacity modifier and EIR modifier
        :rtype: tuple

        """
        high_speed = max(int(curve.speed) for curve in self.curves)
        cap_modifier, eir_modifier = 1.0, 1.0
        for curve in self.curves:
            if int(curve.speed) == high_speed:
                if curve.out_var.startswith("cap-"):
                    cap_modifier *= curve.get_out_reference(eqp)
                elif curve.out_var.startswith("eir-"):
                    eir_modifier *= curve.get_out_reference(eqp)
        return cap_modifier, eir_modifier

    def get_data_for_plotting(self, curve, norm):
        """Retrieve equipment specific data for plotting set of curves.

        :param Curve curve: Copper curve object
        :param bool norm: Normalize data used for plotting the curves
        :return: Data to be used for plotting the curves
        :rtype: list

        """
        var = curve.out_var
        nb_vals = self.eqp.plotting_range[var]["nbval"]
        x1_min = self.eqp.plotting_range[var]["x1_min"]
        x1_max = self.eqp.plotting_range[var]["x1_max"]
        x_1_vals = np.linspace(x1_min, x1_max, nb_vals)

        if "x2_min" in self.eqp.plotting_range[var].keys():
            x2_min = self.eqp.plotting_range[var]["x2_min"]
            x2_max = self.eqp.plotting_range[var]["x2_max"]
            x_2_vals = np.linspace(x2_min, x2_max, nb_vals)
        else:
            x_2_vals = [0]

        y = []
        for v in range(nb_vals):
            if "x2_min" in self.eqp.plotting_range[var].keys():
                norm_fac = (
                    curve.evaluate(
                        self.eqp.plotting_range[var]["x1_norm"],
                        self.eqp.plotting_range[var]["x2_norm"],
                    )
                    if norm
                    else 1
                )
                y_val = curve.evaluate(x_1_vals[v], x_2_vals[v]) / norm_fac
            else:
                norm_fac = (
                    curve.evaluate(
                        self.eqp.plotting_range[var]["x1_norm"],
                        self.eqp.plotting_range[var]["x1_norm"],
                    )
                    if norm
                    else 1
                )
                y_val = curve.evaluate(x_1_vals[v], x_1_vals[v]) / norm_fac
            y.append(y_val)

        x = x_1_vals if len(set(x_1_vals)) > len(set(x_2_vals)) else x_2_vals

        return [x, y]

    def plot(self, out_var=[], axes=[], norm=False, color="Black", alpha=0.3):
        """Plot a set of curves.

        :param list out_var: List of the output variables to plot, e.g. `eir-f-t`, `eir-f-plr`, `cap-f-t`.
                               Refer to JSON files structure for other output variables
        :param matplotlib.pyplot.axes axes: Matplotlib pyplot axes
        :param bool norm: Normalize plot to reference values
        :param str color: Set of curves color
        :param float alpha: Transparency of the curves (0-1).
        :return: Plotting success
        :rtype: bool

        """
        for i, var in enumerate(out_var):
            for curve in self.curves:
                if curve.out_var == var:
                    x, y = self.get_data_for_plotting(curve, norm)
                    axes[i].plot(x, y, color=color, alpha=alpha, label=self.name)
                    axes[i].set_title(var)

        return True

    @staticmethod
    def check_export_units(fmt, units=None):
        """Check that curves can be exported using a specific format and units.

        :param str fmt: Export format: `csv`, `json`, `idf`, or `inp`
        :param str units: Units of the independent variables of the curves: `si` or `ip`

        """
        if fmt not in EXPORT_UNITS:
            message = f"{fmt} is not a valid export format. Choices are {', '.join(EXPORT_UNITS)}."
        elif units is not None and units not in EXPORT_UNITS[fmt]:
            message = f"{units} is not a valid choice of units for the {fmt} format. Choices are: {', '.join(EXPORT_UNITS[fmt])}."
        else:
            return
        logging.error(message)
        raise ValueError(message)

    def get_doe2_curves(self, name):
        """Get the DOE-2 input (`CURVE-FIT` commands) of the curves, which should be in IP units.

        :param str name: Name of the set of curves
        :return: DOE-2 input
        :rtype: str

        """
        commands = []
        long_names = []
        for curve in self.curves:
            if curve.type not in DOE2_CURVE_TYPES:
                message = f"The {curve.out_var} curve cannot be exported to DOE-2, {curve.type} curves are not supported."
                logging.error(message)
                raise ValueError(message)
            curve_name = f"{name}_{curve.out_var}"
            if str(curve.speed) != "1":
                curve_name += f"_{curve.speed}"
            if len(curve_name) > DOE2_MAX_NAME_LENGTH:
                long_names.append(curve_name)
            coeffs = [
                f"{getattr(curve, f'coeff{i + 1}'):.10f}"
                for i in range(len(CURVE_TERMS[curve.type]))
            ]
            # Three coefficients per line
            coeffs = (",\n" + " " * 24).join(
                ", ".join(coeffs[i : i + 3]) for i in range(0, len(coeffs), 3)
            )
            commands.append(
                f'"{curve_name}" = CURVE-FIT\n'
                f"   TYPE             = {DOE2_CURVE_TYPES[curve.type]}\n"
                "   INPUT-TYPE       = COEFFICIENTS\n"
                f"   COEF             = ( {coeffs} )\n"
                "   ..\n"
            )
        if len(long_names) > 0:
            logging.warning(
                f"The names of DOE-2 curves are limited to {DOE2_MAX_NAME_LENGTH} characters, use a shorter export name. Names that are too long: {', '.join(long_names)}."
            )
        return "\n".join(commands)

    def export(self, path="./", fmt="idf", name="", units=None):
        """Export curves to simulation engine input format. The curves of the set are not modified.

        :param str path: Path and file name, do not include the extension,
                         it will be added based on the simulation engine
                         of the SetofCurves object.
        :param str fmt: Input format type. Currently supported: csv, json, idf (EnergyPlus), inp (DOE-2).
        :param str name: Name of the set of curves.
        :param str units: Units of the independent variables of the curves: `si` (deg. C) or `ip` (deg. F).
                          By default, `ip` for DOE-2, and the current units of the curves for other formats.
        :return: Success
        :rtype: bool

        """
        self.check_export_units(fmt, units)
        if fmt == "inp":
            units = "ip"
        if units == "ip":
            set_of_curves = self.copy_curves()
            for curve in set_of_curves.curves:
                curve.convert_coefficients_to_ip()
            curves = set_of_curves.curves
        else:
            curves = self.curves
            if units == "si" and any(curve.units != "si" for curve in curves):
                message = "Curves in IP units cannot be exported in SI units."
                logging.error(message)
                raise ValueError(message)

        if fmt == "inp":
            doe2_name = name or self.name.replace("/", "_").replace(" ", "_")
            doe2_curves = set_of_curves.get_doe2_curves(doe2_name)
            with open(os.path.join(path, f"{doe2_name}.inp"), "w") as f:
                f.write(doe2_curves)
            return True

        if fmt == "json":
            curve_export = {}
            curve_export[name] = []
        else:
            curve_export = ""
        for curve in curves:
            curve_type = curve.type
            if name != "":
                curve_name = name
            else:
                curve_name = self.name.replace("/", "_").replace(" ", "_")
            if fmt == "idf":
                if curve_type == "quad":
                    curve_type = "Curve:Quadratic"
                elif curve_type == "bi_quad":
                    curve_type = "Curve:Biquadratic"
                elif curve_type == "bi_cub":
                    curve_type = "Curve:Bicubic"
                elif curve_type == "cubic":
                    curve_type = "Curve:Cubic"
                elif curve_type == "linear":
                    curve_type = "Curve:Linear"
                curve_export += (
                    "\n{},\n".format(curve_type)
                    if len(curve_export)
                    else "{},\n".format(curve_type)
                )
                curve_export += "   {}_{},\n".format(curve_name, curve.out_var)
                for i in range(1, curve.nb_coeffs() + 1):
                    curve_export += "   {},\n".format(
                        getattr(curve, "coeff{}".format(i))
                    )
                curve_export += (
                    "   {},\n".format(curve.x_min) if curve.x_min else "   0.0,\n"
                )
                curve_export += (
                    "   {},\n".format(curve.x_max) if curve.x_max else "    ,\n"
                )
                if (
                    curve.type != "quad"
                    and curve.type != "cubic"
                    and curve.type != "linear"
                ):
                    curve_export += (
                        "   {},\n".format(curve.y_min) if curve.y_min else "    ,\n"
                    )
                    curve_export += (
                        "   {},\n".format(curve.y_max) if curve.y_max else "    ,\n"
                    )
                curve_export += "   {},\n".format(0) if curve.out_min else "    ,\n"
                curve_export += (
                    "   {};\n".format(curve.out_max) if curve.out_max else "    ;\n"
                )
                filen = open(path + "/" + curve_name + ".{}".format(fmt), "w+")
                filen.write(curve_export)
            elif fmt == "csv":
                curve_export += f"{curve_name}_{curve.out_var},{curve.out_var},{curve.units},{curve.type},{curve.x_min},{curve.x_max},{curve.y_min},{curve.y_max}"
                for i in range(1, curve.nb_coeffs() + 1):
                    curve_export += ",{}".format(getattr(curve, "coeff{}".format(i)))
                curve_export += "\n"
                if name == "":
                    filen = open(path + "/" + self.name + ".{}".format(fmt), "a+")
                else:
                    filen = open(path + "/" + name + ".{}".format(fmt), "a+")
                filen.write(curve_export)
                curve_export = ""
            elif fmt == "json":
                c = {att: val for att, val in vars(curve).items() if att != "eqp"}
                curve_export[name].append(c)
        if fmt == "json":
            with open(os.path.join(path, f"{name}.json"), "w", encoding="utf-8") as f:
                json.dump(curve_export, f, indent=4)

        return True

    def remove_curve(self, out_var):
        """Remove curve for a particular output variable from the set.

        :param str out_var: Name of the output variable to remove from the set

        """
        curves_to_del = []
        for c in self.curves:
            if c.out_var == out_var:
                curves_to_del.append(c)
        for c in self.curves:
            if c in curves_to_del:
                self.curves.remove(c)

    def list_to_dict(self):
        """Convert curves from the set from a list to a dictionary (the key being the output variable type).

        :return: Dictionary of Copper curve objects
        :rtype: dict
        """
        curves = {}
        for c in self.curves:
            curves[c.out_var] = c
        return curves


class Curve:
    def __init__(self, eqp, c_type):
        # General characteristics
        self.eqp = eqp
        self.out_var = ""
        self.type = c_type
        self.units = "si"
        self.x_min = None
        self.y_min = None
        self.x_max = None
        self.y_max = None
        self.out_min = None
        self.out_max = None
        self.ref_x = 0
        self.ref_y = 0
        if self.type == "quad":
            self.coeff1 = 0
            self.coeff2 = 0
            self.coeff3 = 0
        elif self.type == "cubic":
            self.coeff1 = 0
            self.coeff2 = 0
            self.coeff3 = 0
            self.coeff4 = 0
        elif self.type == "bi_quad":
            self.coeff1 = 0
            self.coeff2 = 0
            self.coeff3 = 0
            self.coeff4 = 0
            self.coeff5 = 0
            self.coeff6 = 0
        elif self.type == "bi_cub":
            self.coeff1 = 0
            self.coeff2 = 0
            self.coeff3 = 0
            self.coeff4 = 0
            self.coeff5 = 0
            self.coeff6 = 0
            self.coeff7 = 0
            self.coeff8 = 0
            self.coeff9 = 0
            self.coeff10 = 0
        elif self.type == "linear":
            self.coeff1 = 0
            self.coeff2 = 0
        self.speed = "1"

        # Equipment specific characteristics
        self.eqp.set_curve_ref_attributes(self)

    def evaluate(self, x, y):
        """Return the output of a curve.

        :param float x: First curve independent variable
        :param float y: Second curve independent variable
        :return: Curve output
        :rtype: float

        """
        # Catch nulls
        if self.out_min is None:
            self.out_min = -999
        if self.out_max is None:
            self.out_max = 999
        if self.x_min is None:
            self.x_min = -999
        if self.x_max is None:
            self.x_max = 999
        if self.y_min is None:
            self.y_min = -999
        if self.y_max is None:
            self.y_max = 999

        x = min(max(x, self.x_min), self.x_max)
        y = min(max(y, self.y_min), self.y_max)

        out = None
        if self.type == "bi_quad":
            out = (
                self.coeff1
                + self.coeff2 * x
                + self.coeff3 * x**2
                + self.coeff4 * y
                + self.coeff5 * y**2
                + self.coeff6 * x * y
            )
        if self.type == "bi_cub":
            out = (
                self.coeff1
                + self.coeff2 * x
                + self.coeff3 * x**2
                + self.coeff4 * y
                + self.coeff5 * y**2
                + self.coeff6 * x * y
                + self.coeff7 * x**3
                + self.coeff8 * y**3
                + self.coeff9 * y * x**2
                + self.coeff10 * x * y**2
            )
        if self.type == "quad":
            out = self.coeff1 + self.coeff2 * x + self.coeff3 * x**2
        if self.type == "cubic":
            out = (
                self.coeff1
                + self.coeff2 * x
                + self.coeff3 * x**2
                + self.coeff4 * x**3
            )
        if self.type == "linear":
            out = self.coeff1 + self.coeff2 * x
        return min(max(out, self.out_min), self.out_max)

    def scale(self, factor):
        """Multiply the output of the curve, including its limits, by a factor.

        :param float factor: Scaling factor

        """
        for i in range(1, self.nb_coeffs() + 1):
            name = f"coeff{i}"
            setattr(self, name, getattr(self, name) * factor)
        for name in ["out_min", "out_max"]:
            limit = getattr(self, name)
            # +/-999 are used when there is no limit
            if limit is not None and abs(limit) != 999:
                setattr(self, name, limit * factor)

    def nb_coeffs(self):
        """Find number of curve coefficients.

        :return: Number of curve coefficients
        :rtype: int

        """
        ids = []
        for key in list(self.__dict__.keys()):
            if "coeff" in key:
                ids.append(int(key.split("coeff")[-1]))
        return max(ids)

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

    def regression(self, data, curve_types):
        """Find curve coefficient by running a multivariate linear regression.

        :param pandas.DataFrame data: DataFrame object with the following columns: 'X1', 'X1^2', 'X2', 'X2^2', 'X1*X2', 'Y'
        :param list curve_types: List of Copper curve types

        """
        # Global R^2
        r_sqr = 0

        # Define expected gradient sign
        if self.out_var in ["eir-f-t", "eir-f-plr", "cap-f-ff"]:
            sign_val = +1
        elif self.out_var in ["cap-f-t", "eir-f-ff"]:
            sign_val = -1

        # Drop duplicate entries
        data.drop_duplicates(inplace=True)

        if "linear" in curve_types:
            # Prepare data for model
            X = data[["X1"]]
            y = data["Y"]

            # OLS regression
            X = sm.add_constant(X)
            model = sm.OLS(y, X).fit()
            reg_r_sqr = model.rsquared

            if reg_r_sqr > r_sqr:
                self.coeff1, self.coeff2 = model.params
                self.type = "linear"
                r_sqr = reg_r_sqr

        # Find model that fits data the best
        if "quad" in curve_types:
            # Prepare data for model
            data["X1^2"] = data["X1"] * data["X1"]
            X = data[["X1", "X1^2"]]
            y = data["Y"]

            # OLS regression
            X = sm.add_constant(X)
            model = sm.OLS(y, X).fit()
            reg_r_sqr = model.rsquared

            if reg_r_sqr > r_sqr:
                self.coeff1, self.coeff2, self.coeff3 = model.params
                self.type = "quad"
                r_sqr = reg_r_sqr

        if "cubic" in curve_types:
            # Prepare data for model
            data["X1^2"] = data["X1"] * data["X1"]
            data["X1^3"] = data["X1"] * data["X1"] * data["X1"]
            X = data[["X1", "X1^2", "X1^3"]]
            y = data["Y"]

            # OLS regression
            X = sm.add_constant(X)
            model = sm.OLS(y, X).fit()
            reg_r_sqr = model.rsquared

            # Compute independent variable using model
            # to see if curve is monotonic
            vals = []
            c = Curve(eqp=self.eqp, c_type="cubic")
            c.coeff1, c.coeff2, c.coeff3, c.coeff4 = model.params
            for x in data["X1"]:
                vals.append(c.evaluate(x, 0))

            if reg_r_sqr > r_sqr:  # and self.compute_grad(
                #                data["X1"], vals, sign_val, threshold=0.05
                #            ):
                self.coeff1, self.coeff2, self.coeff3, self.coeff4 = model.params
                self.type = "cubic"
                r_sqr = reg_r_sqr

        if "bi_quad" in curve_types:
            # Prepare data for model
            data["X1^2"] = data["X1"] * data["X1"]
            data["X2^2"] = data["X2"] * data["X2"]
            data["X1*X2"] = data["X1"] * data["X2"]
            X = data[["X1", "X1^2", "X2", "X2^2", "X1*X2"]]
            y = data["Y"]

            # OLS regression
            X = sm.add_constant(X)
            model = sm.OLS(y, X).fit()
            reg_r_sqr = model.rsquared
            if reg_r_sqr < 0.8:
                logging.warning(
                    "Performance of the regression for {} is poor, r2: {}".format(
                        self.out_var, round(r_sqr, 2)
                    )
                )
            if reg_r_sqr > r_sqr:
                (
                    self.coeff1,
                    self.coeff2,
                    self.coeff3,
                    self.coeff4,
                    self.coeff5,
                    self.coeff6,
                ) = model.params
                self.type = "bi_quad"
                r_sqr = reg_r_sqr

        if "bi_cub" in curve_types:
            # Prepare data for model
            data["X1^2"] = data["X1"] * data["X1"]
            data["X1^3"] = data["X1"] * data["X1"] * data["X1"]
            data["X2^2"] = data["X2"] * data["X2"]
            data["X2^3"] = data["X2"] * data["X2"] * data["X2"]
            data["X1*X2"] = data["X1"] * data["X2"]
            data["X1^2*X2"] = data["X1^2"] * data["X2"]
            data["X1*X2^2"] = data["X1"] * data["X2^2"]
            X = data[
                [
                    "X1",
                    "X1^2",
                    "X2",
                    "X2^2",
                    "X1*X2",
                    "X1^3",
                    "X2^3",
                    "X1^2*X2",
                    "X1*X2^2",
                ]
            ]
            y = data["Y"]

            # OLS regression
            X = sm.add_constant(X)
            model = sm.OLS(y, X).fit()
            reg_r_sqr = model.rsquared
            if reg_r_sqr < 0.8:
                logging.warning(
                    "Performance of the regression for {} is poor, r2: {}".format(
                        self.out_var, round(r_sqr, 2)
                    )
                )
            if reg_r_sqr > r_sqr:
                (
                    self.coeff1,
                    self.coeff2,
                    self.coeff3,
                    self.coeff4,
                    self.coeff5,
                    self.coeff6,
                    self.coeff7,
                    self.coeff8,
                    self.coeff9,
                    self.coeff10,
                ) = model.params
                self.type = "bi_cub"
                r_sqr = reg_r_sqr

    def get_out_reference(self, eqp):
        """Return the reference output of a curve.

        :param eqp: Equipment
        :return: Curve output at reference conditions
        :rtype: float

        """
        x_ref, y_ref = eqp.get_ref_values(self.out_var)
        return self.evaluate(x_ref, y_ref)

    def normalized(self, data, x_norm, y_norm):
        """Normalize curve around the reference data points.

        :param pandas.DataFrame data: DataFrame object with the following columns: 'X1', 'X1^2', 'X2', 'X2^2', 'X1*X2', 'Y'
        :param float x_norm: First independent variable normalization points
        :param float y_norm: Second independent variable normalization points

        """
        # Normalization point
        norm_out = self.evaluate(x_norm, y_norm)
        data["Y"] = data.apply(
            lambda row: self.evaluate(row["X1"], row["X2"]) / norm_out, axis=1
        )

        self.regression(data, [self.type])

    def convert_coefficients_to_ip(self):
        """Convert the curve to imperial units: the coefficients, limits, and reference values are converted so the output of the curve remains the same when temperatures are in deg. F. Independent variables which are not temperatures (e.g., part load ratio) do not change."""
        if self.units != "si":
            return

        def to_ip(value, unit, new_unit):
            # Missing values, and values used when there are no limits, are not converted
            if value is None or abs(value) == 999:
                return value
            return Units(value, unit).conversion(new_unit)

        # Both variables are temperatures for curves as a function of temperature. The first
        # variable of part load curves with two variables is the leaving condenser temperature
        terms = CURVE_TERMS[self.type]
        has_two_vars = any(y_exp > 0 for _, y_exp in terms)
        y_is_temp = has_two_vars and "-f-t" in self.out_var
        x_is_temp = "-f-t" in self.out_var or (
            has_two_vars and "-f-plr" in self.out_var
        )

        # Substitute the temperatures in deg. C by their expression in deg. F, a + b * T
        a = Units(0.0, "degF").conversion("degC")
        b = Units(1.0, "degF").conversion("degC") - a
        coeffs = dict.fromkeys(terms, 0.0)
        for i, (x_exp, y_exp) in enumerate(terms):
            x_poly = np.polynomial.polynomial.polypow(
                [a, b] if x_is_temp else [0.0, 1.0], x_exp
            )
            y_poly = np.polynomial.polynomial.polypow(
                [a, b] if y_is_temp else [0.0, 1.0], y_exp
            )
            for new_x_exp, x_coeff in enumerate(x_poly):
                for new_y_exp, y_coeff in enumerate(y_poly):
                    factor = float(x_coeff * y_coeff)
                    if factor != 0:
                        coeffs[(new_x_exp, new_y_exp)] += (
                            getattr(self, f"coeff{i + 1}") * factor
                        )
        for i, term in enumerate(terms):
            setattr(self, f"coeff{i + 1}", coeffs[term])

        # Convert limits and reference values
        for var, is_temp in [("x", x_is_temp), ("y", y_is_temp)]:
            if is_temp:
                for att in [f"{var}_min", f"{var}_max", f"ref_{var}"]:
                    setattr(self, att, to_ip(getattr(self, att), "degC", "degF"))
        for att, unit, new_unit in [
            ("ref_lwt", "degC", "degF"),
            ("ref_ect", "degC", "degF"),
            ("ref_lct", "degC", "degF"),
            ("ref_evap_fluid_flow", "m3/s", "gpm"),
            ("ref_cond_fluid_flow", "m3/s", "gpm"),
        ]:
            if hasattr(self, att):
                setattr(self, att, to_ip(getattr(self, att), unit, new_unit))
        self.units = "ip"
