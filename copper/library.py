"""
library.py
====================================
This is the library module of Copper. It contains functions used to parse the JSON library files.
"""

import json, inspect, copper
from copper.units import *
from copper.curves import *

location = os.path.dirname(os.path.realpath(__file__))
chiller_lib = os.path.join(location, "data", "chiller_curves.json")
unitarydx_lib = os.path.join(location, "data", "unitarydirectexpansion_curves.json")

# Fields related to the part load efficiency of an equipment
PART_EFF_FIELDS = [
    "part_eff",
    "part_eff_unit",
    "part_eff_ref_std",
    "part_eff_alt",
    "part_eff_unit_alt",
    "part_eff_ref_std_alt",
]


class Library:
    def __init__(self, path=chiller_lib, rating_std="", export=False):
        self.path = path
        self.rating_std = rating_std
        # Load library
        self.data = json.loads(open(self.path, "r").read())

        # Determine the number of speeds covered by the curves of each item, stored as a string
        # so it can be used as a filter
        for vals in self.data.values():
            vals["nb_speeds"] = str(
                max(int(c.get("speed", 1)) for c in vals["set_of_curves"].values())
            )

        # Calculate part load efficiency for each item in the library
        for item, vals in self.data.items():
            # Cannot calculate the part load efficiency
            # if full load efficiency is not specified
            if vals["full_eff"] is not None and vals["condenser_type"] != "hr_scroll":
                # Set the equipment properties
                # using values from the library
                eqp_class = self.get_eqp_class(vals)
                obj_args = self.get_eqp_args(vals)

                # Temporarily set the part load efficiency to the
                # full load efficiency, units are assumed to be
                # the same
                obj_args["part_eff_unit"] = vals["full_eff_unit"]
                obj_args["part_eff"] = vals["full_eff"]

                # Retrieve curves for library item
                set_of_curves = self.get_set_of_curves_by_name(item)
                obj_args["set_of_curves"] = set_of_curves.curves

                if export:
                    set_of_curves.export("./curves", fmt="idf")

                # Set rating Stds
                if self.rating_std != "":
                    obj_args["part_eff_ref_std"] = self.rating_std

                # Create instance of the equipment
                obj = eqp_class(**obj_args)

                # Compute part load efficiency
                part_eff = obj.calc_rated_eff(
                    eff_type="part", unit=vals["full_eff_unit"]
                )

                # Set part load efficiency if
                # the calculation was successful
                if part_eff > -999:
                    if eqp_class.recalculate_lib_part_eff:
                        vals["part_eff"] = part_eff
                    vals["part_eff_unit"] = vals["full_eff_unit"]
                else:
                    if "part_eff" in vals.keys():
                        del vals["part_eff"]
                    if "part_eff_unit" in vals.keys():
                        del vals["part_eff_unit"]

    def get_eqp_class(self, data):
        """Get the class corresponding to the type of an equipment from the library.

        :param dict data: Equipment data in a dict format
        :return: Equipment class (e.g. copper.chiller.Chiller)
        :rtype: type

        """
        return getattr(copper, data["eqp_type"][0].upper() + data["eqp_type"][1:])

    def get_eqp_args(self, data):
        """Get the arguments needed to create an equipment using data from the library.
        The curves, the part load efficiency, and the fields listed in `lib_ignored_fields` by the equipment class are not included.

        :param dict data: Equipment data in a dict format
        :return: Arguments of the equipment class and their values
        :rtype: dict

        """
        eqp_class = self.get_eqp_class(data)
        ignored_fields = [
            "self",
            "set_of_curves",
            *PART_EFF_FIELDS,
            *eqp_class.lib_ignored_fields,
        ]

        return {
            arg: data[arg]
            for arg in inspect.getfullargspec(eqp_class.__init__).args
            if arg not in ignored_fields
        }

    def load_obj(self, data):
        """Load data for equipment from the library.

        :param dict data: Equipment data in a dict format
        :return: Instance of the equipment in Copper (e.g. copper.chiller.Chiller)

        """
        # Set the equipment properties
        # using values from the library
        obj_args = self.get_eqp_args(data)

        # Temporarily set the part load efficiency to the
        # full load efficiency, units are assumed to be
        # the same
        obj_args["part_eff_unit"] = data["full_eff_unit"]
        obj_args["part_eff"] = data["full_eff"]

        # Create instance of the equipment
        return self.get_eqp_class(data)(**obj_args)

    def content(self):
        """Content of a library in a dict format.

        :return: Dictionary of the data contained in a library
        :rtype: dict
        """
        return self.data

    def get_unique_eqp_fields(self):
        """Get all unique values for each field of a particular equipment.

        :return: Dictionary showing all unique values for each equipment field.
        :rtype: dict

        """
        # Store all value for each field
        uni_field_val = {}
        for _, eqp_f in self.data.items():
            for field, val in eqp_f.items():
                if field != "set_of_curves":
                    # Check if field has already been added
                    if field not in uni_field_val.keys():
                        uni_field_val[field] = [val]
                    else:
                        uni_field_val[field].append(val)
        # Retain only unique values
        for field, val in uni_field_val.items():
            uni_field_val[field] = set(val)
        return uni_field_val

    def find_set_of_curves_from_lib(self, filters=[], part_eff_flag=False):
        """Retrieve sets of curves from a library matching specific filters.

        :param list filters: List of filters, represented by tuples (field, val)
        :return: List of sets of curves object matching the filters
        :rtype: list

        """
        # Find name of equipment that match specified filter
        eqp_match = self.find_equipment(filters)

        # List of sets of curves that match specified filters
        set_of_curvess = []

        # Retrieve identified equipment's sets of curves from the library
        for name, props in eqp_match.items():
            c_set = SetofCurves()

            # Set the equipment properties
            # using values from the library
            obj_args = self.get_eqp_args(props)
            if part_eff_flag:
                for field in PART_EFF_FIELDS:
                    if field in props.keys():
                        obj_args[field] = props[field]

            # Create instance of the equipment
            c_set.eqp = self.get_eqp_class(props)(**obj_args)

            # Retrieve all attributes of the sets of curves object
            for c_att in list(c_set.__dict__):
                # Set the attribute of new Curve object
                # if attribute are identified in database entry
                if c_att in list(self.data[name].keys()):
                    c_set.__dict__[c_att] = self.data[name][c_att]

            c_lst = []

            # Create new SetofCurves and Curve objects for all the
            # sets of curves identified as matching the filters
            for c in self.data[name]["set_of_curves"]:
                c_lst.append(
                    self.get_curve(
                        c, self.data[name], eqp=self.load_obj(self.data[name])
                    )
                )
            c_set.name = name
            c_set.curves = c_lst
            set_of_curvess.append(c_set)

        return set_of_curvess

    def find_equipment(self, filters=[]):
        """Find equipment matching specified filter in the curve library.

        Special filter characters:

        - ~! means "all except..."
        - ! means "do not include..."
        - ~ means "include..."

        :param list filters: List of filters, represented by tuples (field, val)
        :return: Dictionary of field for each equipment matching specified filter
        :rtype: dict

        """
        eqp_match_dict = {}
        for eqp in self.data:
            assertions = []
            for prop, val in filters:
                # ~! = all but...
                if "~!" in val:
                    assertions.append(
                        val.replace("~!", "").lower().strip()
                        not in self.data[eqp][prop].lower().strip()
                    )
                # ! = does not include
                elif "!" in val:
                    assertions.append(self.data[eqp][prop] != val)
                # ~ = includes
                elif "~" in val:
                    assertions.append(
                        val.replace("~", "").lower().strip()
                        in self.data[eqp][prop].lower().strip()
                    )
                else:
                    assertions.append(self.data[eqp][prop] == val)
            if all(assertions):
                eqp_match_dict[eqp] = self.data[eqp]

        return eqp_match_dict

    def get_set_of_curves_by_name(self, name):
        """Retrieve set of curves from the library by name.

        :param str name: Curve name
        :return: Set of curves object
        :rtype: SetofCurves

        """
        # Initialize set of curves object
        c_set = SetofCurves()
        c_set.name = name

        # List of curves
        c_lst = []
        # Define curve objects
        try:
            for c in self.data[name]["set_of_curves"]:
                c_lst.append(
                    self.get_curve(
                        c, self.data[name], eqp=self.load_obj(self.data[name])
                    )
                )
            # Add curves to set of curves object
            c_set.curves = c_lst
            return c_set
        except:
            raise ValueError("Cannot find curve in library.")

    def get_curve(self, c, c_name, eqp):
        """Retrieve individual attribute of a curve object.

        :param Curve c: Curve object
        :param str c_name: Name of the curve object
        :param str eqp_type: Type of equipment associated with the curve
        :return: Curve object
        :rtype: Curve

        """
        # Curve properties
        c_prop = c_name["set_of_curves"][c]
        # Initialize curve object
        c_obj = Curve(eqp, c_prop["type"])
        c_obj.out_var = c
        # Retrieve all attributes of the curve object
        for c_att in list(Curve(eqp, c_prop["type"]).__dict__):
            # Set the attribute of new Curve object
            # if attribute are identified in database entry
            if c_att in list(c_prop.keys()):
                c_obj.__dict__[c_att] = c_prop[c_att]
        return c_obj

    def find_base_curves(self, filters, eqp):
        """Find an existing equipment curve that best matches the equipment.

        :param list filters: List of filters, represented by tuples (field, val)
        :param eqp: Instance of the equipment in Copper (e.g. copper.chiller.Chiller)
        :return: Set of curves object
        :rtype: SetofCurves

        """
        # Find equipment match in the library
        eqp_match = self.find_equipment(filters=filters)

        if len(eqp_match) > 0:
            # If multiple equipment match the specified properties,
            # return the one that has numeric attributes that best
            # match the proposed case
            if len(eqp_match) > 1:
                return self.get_set_of_curves_by_name(
                    self.get_best_match(eqp, eqp_match)
                )
            else:
                return self.get_set_of_curves_by_name(next(iter(eqp_match)))
        else:
            raise ValueError(
                "Could not find a set of curves that matches the specified properties."
            )

    def get_best_match(self, eqp, matches):
        """Find the set of curves matching the equipment characteristics the best.
        The capacity and full load efficiency of the potential matches are compared at the rated conditions of the equipment.

        :param eqp: Instance of the equipment in Copper (e.g. copper.chiller.Chiller)
        :param dict matches: All potential matches
        :return: Name of the set of curves that best matches the equipment characteristics
        :rtype: str

        """
        if eqp.ref_cap_var is None:
            raise ValueError("Equipment type not supported.")
        ref_cap = getattr(eqp, eqp.ref_cap_var)

        # Initialize numeric attribute difference
        diff = float("inf")
        best_match = None

        # Iterate over matches and calculate the
        # difference in numeric fields
        for name, val in matches.items():
            # Retrieve full load/reference numeric attribute
            cap = val[eqp.ref_cap_var]
            cap_unit = val["ref_cap_unit"]
            eff = val["full_eff"]
            eff_unit = val["full_eff_unit"]

            if cap is not None:
                # The library reference capacity and efficiency can be defined at other
                # conditions than the rated conditions of the equipment
                set_of_curves = SetofCurves()
                set_of_curves.curves = [
                    self.get_curve(c, val, eqp=eqp) for c in val["set_of_curves"]
                ]
                cap_modifier, eir_modifier = set_of_curves.get_rated_modifiers(eqp)
                if not (cap_modifier > 0 and eir_modifier > 0):
                    continue
                cap *= cap_modifier
                eff = Units(eff, eff_unit).conversion("cop") / eir_modifier
                eff_unit = "cop"

                # Capacity conversion
                if cap_unit != eqp.ref_cap_unit:
                    c_unit = Units(cap, cap_unit)
                    cap = c_unit.conversion(eqp.ref_cap_unit)
                    cap_unit = eqp.ref_cap_unit

                # Efficiency conversion
                if eff_unit != eqp.full_eff_unit:
                    c_unit = Units(eff, eff_unit)
                    eff = c_unit.conversion(eqp.full_eff_unit)
                    eff_unit = eqp.full_eff_unit

                # Compute difference
                c_diff = abs((ref_cap - cap) / ref_cap) + abs(
                    (eqp.full_eff - eff) / eqp.full_eff
                )

                if c_diff < diff:
                    # Update lowest numeric difference
                    diff = c_diff

                    # Update best match
                    best_match = name

        if best_match is None:
            raise ValueError(
                "None of the potential matches have a valid capacity at rated conditions."
            )

        return best_match
