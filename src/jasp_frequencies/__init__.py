"""NEO JASP Python Frequencies module (`jaspFrequenciesNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .abtest import ABTestBayesianOptions, ab_test_bayesian
from .binomial import (
    BinomialTestBayesianOptions,
    BinomialTestOptions,
    binomial_test,
    binomial_test_bayesian,
)
from .contingency import (
    ContingencyTablesBayesianOptions,
    ContingencyTablesOptions,
    contingency_tables,
    contingency_tables_bayesian,
)
from .informed import (
    InformedBinomialTestBayesianOptions,
    InformedMultinomialTestBayesianOptions,
    informed_binomial_test_bayesian,
    informed_multinomial_test_bayesian,
)
from .loglinear import (
    RegressionLogLinearBayesianOptions,
    RegressionLogLinearOptions,
    regression_log_linear,
    regression_log_linear_bayesian,
)
from .multinomial import (
    MultinomialTestBayesianOptions,
    MultinomialTestOptions,
    multinomial_test,
    multinomial_test_bayesian,
)

_UI_DIR = Path(str(files("jasp_frequencies") / "jaspFrequenciesNeo"))

MODULE = jasp.JaspModule(
    name="jaspFrequenciesNeo",
    version="0.1.0",
    analyses={
        "BinomialTest": binomial_test,
        "MultinomialTest": multinomial_test,
        "ContingencyTables": contingency_tables,
        "RegressionLogLinear": regression_log_linear,
        "BinomialTestBayesian": binomial_test_bayesian,
        "ABTestBayesian": ab_test_bayesian,
        "MultinomialTestBayesian": multinomial_test_bayesian,
        "InformedMultinomialTestBayesian": informed_multinomial_test_bayesian,
        "InformedBinomialTestBayesian": informed_binomial_test_bayesian,
        "ContingencyTablesBayesian": contingency_tables_bayesian,
        "RegressionLogLinearBayesian": regression_log_linear_bayesian,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "ABTestBayesianOptions",
    "BinomialTestBayesianOptions",
    "BinomialTestOptions",
    "ContingencyTablesBayesianOptions",
    "ContingencyTablesOptions",
    "InformedBinomialTestBayesianOptions",
    "InformedMultinomialTestBayesianOptions",
    "MODULE",
    "MultinomialTestBayesianOptions",
    "MultinomialTestOptions",
    "RegressionLogLinearBayesianOptions",
    "RegressionLogLinearOptions",
    "ab_test_bayesian",
    "binomial_test",
    "binomial_test_bayesian",
    "contingency_tables",
    "contingency_tables_bayesian",
    "informed_binomial_test_bayesian",
    "informed_multinomial_test_bayesian",
    "multinomial_test",
    "multinomial_test_bayesian",
    "regression_log_linear",
    "regression_log_linear_bayesian",
]
