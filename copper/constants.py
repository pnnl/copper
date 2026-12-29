"""
constants.py
====================================
Holds all the constants referenced in copper.
"""

import os

LOGGING_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
ROOT_DIR = os.path.dirname(__file__)
CHILLER_SCHEMA_PATH = f"{ROOT_DIR}/data/schema/copper.chiller.schema.json"
UNITARYDIRECTEXPANSION_SCHEMA_PATH = (
    f"{ROOT_DIR}/data/schema/copper.unitarydirectexpansion.schema.json"
)
CHILLER_GENE_SCHEMA_PATH = (
    f"{ROOT_DIR}/data/schema/copper.chiller.generate_set_of_curves.schema.json"
)
UNITARYDIRECTEXPANSION_GENE_SCHEMA_PATH = f"{ROOT_DIR}/data/schema/copper.unitarydirectexpansion.generate_set_of_curves.schema.json"
CHILLER_ACTION_SCHEMA_PATH = f"{ROOT_DIR}/data/schema/copper.chiller.action.schema.json"
UNITARYDIRECTEXPANSION_ACTION_SCHEMA_PATH = (
    f"{ROOT_DIR}/data/schema/copper.unitarydirectexpansion.action.schema.json"
)
SCHEMA_PATH = f"{ROOT_DIR}/data/schema/copper.schema.json"

# Fitness calculation parameters
# Errors lower than this fraction of the tolerance are considered to be met
TOLERANCE_FRACTION = 0.8
# Weight of the errors that are within the tolerance, only meant to rank similar individuals
WITHIN_TOLERANCE_WEIGHT = 0.001
# Weight of the largest difference between a set of curves and the base set of curves
CURVE_CHANGE_WEIGHT = 0.01
# Added to the fitness of individuals with curves reaching values that are not physical
NON_PHYSICAL_PENALTY = 1.0
# Largest fitness, used for individuals that cannot be rated
MAX_FITNESS = 1e6
# Probability that a mutation maintains the output of a curve at reference conditions
MAINTAIN_REFERENCE_PROBABILITY = 0.5

# Maximum number of attempts at randomly modifying a coefficient of a curve without its
# output at reference conditions being negative
MAX_COEFFICIENT_ATTEMPTS = 100
