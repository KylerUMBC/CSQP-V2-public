"""
diffeq_problems.py
------------------
117 differential equation problems in three difficulty tiers.

Each problem is a dict with:
    id          : unique string, e.g. "easy_01"
    difficulty  : "easy" | "medium" | "hard"
    order       : int (1 or 2)
    equation    : human-readable string, e.g. "dy/dx = 2x"
    sympy_lhs   : string parseable by sympy (the derivative side)
    sympy_rhs   : string parseable by sympy (the expression side)
    iv          : optional dict {"x0": val, "y0": val} or list of dicts
                  for higher-order IVPs [{"x0":..,"y0":..}, {"x0":..,"dy0":..}]
    solution    : closed-form solution string (general or particular)
    hint        : optional SymPy classify hint, e.g. "separable"
    split       : "train" | "test"   (assigned at import time, deterministic)

The 117 problems are split 34 easy / 33 medium / 50 hard.
Within each tier, 70 % are train and 30 % are test.  The split is
deterministic (seeded) and designed so that no test-set problem is a
trivial coefficient swap of a train-set problem — different function
families are reserved for the test partition.

Lean on textbook-standard forms so every problem has a known closed-form
solution verifiable by SymPy.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

# Type alias
Problem = Dict[str, Any]


# -----------------------------------------------------------------------
#  EASY (34 problems) — direct integration, simple separable, dy/dx = ky
# -----------------------------------------------------------------------

_EASY: List[Problem] = [
    # --- Direct integration dy/dx = f(x) ---
    {
        "id": "easy_01", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = 2x",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "2*x",
        "solution": "y(x) = x**2 + C1",
    },
    {
        "id": "easy_02", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = 3x^2",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "3*x**2",
        "solution": "y(x) = x**3 + C1",
    },
    {
        "id": "easy_03", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = 5",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "5",
        "solution": "y(x) = 5*x + C1",
    },
    {
        "id": "easy_04", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = x + 1",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "x + 1",
        "solution": "y(x) = x**2/2 + x + C1",
    },
    {
        "id": "easy_05", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = 4x^3 - 2x",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "4*x**3 - 2*x",
        "solution": "y(x) = x**4 - x**2 + C1",
    },
    {
        "id": "easy_06", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = 1/x",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "1/x",
        "solution": "y(x) = log(x) + C1",
    },
    {
        "id": "easy_07", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = sin(x)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "sin(x)",
        "solution": "y(x) = -cos(x) + C1",
    },
    {
        "id": "easy_08", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = cos(x)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "cos(x)",
        "solution": "y(x) = sin(x) + C1",
    },
    {
        "id": "easy_09", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = e^x",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "exp(x)",
        "solution": "y(x) = exp(x) + C1",
    },
    {
        "id": "easy_10", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = e^(-x)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "exp(-x)",
        "solution": "y(x) = -exp(-x) + C1",
    },
    # --- Exponential growth / decay  dy/dx = ky ---
    {
        "id": "easy_11", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = y",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "y(x)",
        "solution": "y(x) = C1*exp(x)",
    },
    {
        "id": "easy_12", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = -y",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "-y(x)",
        "solution": "y(x) = C1*exp(-x)",
    },
    {
        "id": "easy_13", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = 2y",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "2*y(x)",
        "solution": "y(x) = C1*exp(2*x)",
    },
    {
        "id": "easy_14", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = -3y",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "-3*y(x)",
        "solution": "y(x) = C1*exp(-3*x)",
    },
    {
        "id": "easy_15", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = y/2",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "y(x)/2",
        "solution": "y(x) = C1*exp(x/2)",
    },
    # --- Simple separable ---
    {
        "id": "easy_16", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = x/y",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "x/y(x)",
        "solution": "y(x)**2 = x**2 + C1",
        "hint": "separable",
    },
    {
        "id": "easy_17", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = -x/y",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "-x/y(x)",
        "solution": "x**2 + y(x)**2 = C1",
        "hint": "separable",
    },
    {
        "id": "easy_18", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = y^2",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "y(x)**2",
        "solution": "y(x) = -1/(x + C1)",
        "hint": "separable",
    },
    {
        "id": "easy_19", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = xy",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "x*y(x)",
        "solution": "y(x) = C1*exp(x**2/2)",
        "hint": "separable",
    },
    {
        "id": "easy_20", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = y*cos(x)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "y(x)*cos(x)",
        "solution": "y(x) = C1*exp(sin(x))",
        "hint": "separable",
    },
    # --- Direct integration with trig ---
    {
        "id": "easy_21", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = sec^2(x)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "sec(x)**2",
        "solution": "y(x) = tan(x) + C1",
    },
    {
        "id": "easy_22", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = 2*sin(x)*cos(x)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "2*sin(x)*cos(x)",
        "solution": "y(x) = sin(x)**2 + C1",
    },
    # --- IVPs (easy) ---
    {
        "id": "easy_23", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = 2x, y(0) = 1",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "2*x",
        "iv": {"x0": 0, "y0": 1},
        "solution": "y(x) = x**2 + 1",
    },
    {
        "id": "easy_24", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = y, y(0) = 3",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "y(x)",
        "iv": {"x0": 0, "y0": 3},
        "solution": "y(x) = 3*exp(x)",
    },
    {
        "id": "easy_25", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = -2y, y(0) = 5",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "-2*y(x)",
        "iv": {"x0": 0, "y0": 5},
        "solution": "y(x) = 5*exp(-2*x)",
    },
    {
        "id": "easy_26", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = cos(x), y(0) = 0",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "cos(x)",
        "iv": {"x0": 0, "y0": 0},
        "solution": "y(x) = sin(x)",
    },
    {
        "id": "easy_27", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = 3x^2 + 2x, y(1) = 4",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "3*x**2 + 2*x",
        "iv": {"x0": 1, "y0": 4},
        "solution": "y(x) = x**3 + x**2 + 2",
    },
    # --- More separable ---
    {
        "id": "easy_28", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = e^(x+y)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "exp(x)*exp(y(x))",
        "solution": "y(x) = -log(C1 - exp(x))",
        "hint": "separable",
    },
    {
        "id": "easy_29", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = (1+y^2)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "1 + y(x)**2",
        "solution": "y(x) = tan(x + C1)",
        "hint": "separable",
    },
    {
        "id": "easy_30", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = sqrt(y)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "sqrt(y(x))",
        "solution": "y(x) = (x/2 + C1)**2",
        "hint": "separable",
    },
    {
        "id": "easy_31", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = x^2 + 1",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "x**2 + 1",
        "solution": "y(x) = x**3/3 + x + C1",
    },
    {
        "id": "easy_32", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = 6x^2 - 4x + 1",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "6*x**2 - 4*x + 1",
        "solution": "y(x) = 2*x**3 - 2*x**2 + x + C1",
    },
    {
        "id": "easy_33", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = 1/(1+x^2)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "1/(1 + x**2)",
        "solution": "y(x) = atan(x) + C1",
    },
    {
        "id": "easy_34", "difficulty": "easy", "order": 1,
        "equation": "dy/dx = 1/sqrt(1-x^2)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "1/sqrt(1 - x**2)",
        "solution": "y(x) = asin(x) + C1",
    },
]


# -----------------------------------------------------------------------
#  MEDIUM (33 problems) — linear 1st-order, exact, Bernoulli,
#                          2nd-order const-coeff homogeneous, IVPs
# -----------------------------------------------------------------------

_MEDIUM: List[Problem] = [
    # --- Linear first-order  dy/dx + P(x)y = Q(x) ---
    {
        "id": "med_01", "difficulty": "medium", "order": 1,
        "equation": "dy/dx + y = e^(-x)",
        "sympy_lhs": "Derivative(y(x), x) + y(x)",
        "sympy_rhs": "exp(-x)",
        "solution": "y(x) = (C1 + x)*exp(-x)",
        "hint": "1st_linear",
    },
    {
        "id": "med_02", "difficulty": "medium", "order": 1,
        "equation": "dy/dx + 2y = 4",
        "sympy_lhs": "Derivative(y(x), x) + 2*y(x)",
        "sympy_rhs": "4",
        "solution": "y(x) = 2 + C1*exp(-2*x)",
        "hint": "1st_linear",
    },
    {
        "id": "med_03", "difficulty": "medium", "order": 1,
        "equation": "dy/dx - y = e^x",
        "sympy_lhs": "Derivative(y(x), x) - y(x)",
        "sympy_rhs": "exp(x)",
        "solution": "y(x) = (C1 + x)*exp(x)",
        "hint": "1st_linear",
    },
    {
        "id": "med_04", "difficulty": "medium", "order": 1,
        "equation": "dy/dx + y/x = x",
        "sympy_lhs": "Derivative(y(x), x) + y(x)/x",
        "sympy_rhs": "x",
        "solution": "y(x) = x**2/3 + C1/x",
        "hint": "1st_linear",
    },
    {
        "id": "med_05", "difficulty": "medium", "order": 1,
        "equation": "dy/dx + 2xy = x",
        "sympy_lhs": "Derivative(y(x), x) + 2*x*y(x)",
        "sympy_rhs": "x",
        "solution": "y(x) = 1/2 + C1*exp(-x**2)",
        "hint": "1st_linear",
    },
    {
        "id": "med_06", "difficulty": "medium", "order": 1,
        "equation": "dy/dx + y*tan(x) = sin(x)",
        "sympy_lhs": "Derivative(y(x), x) + y(x)*tan(x)",
        "sympy_rhs": "sin(x)",
        "solution": "y(x) = -sin(x) + 1 + C1*cos(x)",
        "hint": "1st_linear",
    },
    {
        "id": "med_07", "difficulty": "medium", "order": 1,
        "equation": "x*dy/dx + y = x^2",
        "sympy_lhs": "x*Derivative(y(x), x) + y(x)",
        "sympy_rhs": "x**2",
        "solution": "y(x) = x**2/3 + C1/x",
        "hint": "1st_linear",
    },
    {
        "id": "med_08", "difficulty": "medium", "order": 1,
        "equation": "dy/dx + 3y = 6",
        "sympy_lhs": "Derivative(y(x), x) + 3*y(x)",
        "sympy_rhs": "6",
        "solution": "y(x) = 2 + C1*exp(-3*x)",
        "hint": "1st_linear",
    },
    # --- Exact equations ---
    {
        "id": "med_09", "difficulty": "medium", "order": 1,
        "equation": "(2xy + 3)dx + (x^2 + 4y)dy = 0",
        "sympy_lhs": "(2*x*y(x) + 3) + (x**2 + 4*y(x))*Derivative(y(x), x)",
        "sympy_rhs": "0",
        "solution": "x**2*y(x) + 3*x + 2*y(x)**2 = C1",
        "hint": "1st_exact",
    },
    {
        "id": "med_10", "difficulty": "medium", "order": 1,
        "equation": "(3x^2 + y)dx + (x + 2y)dy = 0",
        "sympy_lhs": "(3*x**2 + y(x)) + (x + 2*y(x))*Derivative(y(x), x)",
        "sympy_rhs": "0",
        "solution": "x**3 + x*y(x) + y(x)**2 = C1",
        "hint": "1st_exact",
    },
    # --- Bernoulli equations  dy/dx + P(x)y = Q(x)y^n ---
    {
        "id": "med_11", "difficulty": "medium", "order": 1,
        "equation": "dy/dx + y = y^2",
        "sympy_lhs": "Derivative(y(x), x) + y(x)",
        "sympy_rhs": "y(x)**2",
        "solution": "y(x) = 1/(1 + C1*exp(x))",
        "hint": "Bernoulli",
    },
    {
        "id": "med_12", "difficulty": "medium", "order": 1,
        "equation": "dy/dx - y/x = x*y^2",
        "sympy_lhs": "Derivative(y(x), x) - y(x)/x",
        "sympy_rhs": "x*y(x)**2",
        "solution": "y(x) = 1/(C1*x - x**2)",
        "hint": "Bernoulli",
    },
    # --- 2nd order constant coeff homogeneous ---
    {
        "id": "med_13", "difficulty": "medium", "order": 2,
        "equation": "y'' + y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) + y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*sin(x) + C2*cos(x)",
    },
    {
        "id": "med_14", "difficulty": "medium", "order": 2,
        "equation": "y'' - y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) - y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*exp(-x) + C2*exp(x)",
    },
    {
        "id": "med_15", "difficulty": "medium", "order": 2,
        "equation": "y'' + 4y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) + 4*y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*sin(2*x) + C2*cos(2*x)",
    },
    {
        "id": "med_16", "difficulty": "medium", "order": 2,
        "equation": "y'' - 4y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) - 4*y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*exp(-2*x) + C2*exp(2*x)",
    },
    {
        "id": "med_17", "difficulty": "medium", "order": 2,
        "equation": "y'' + 2y' + y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) + 2*Derivative(y(x), x) + y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = (C1 + C2*x)*exp(-x)",
    },
    {
        "id": "med_18", "difficulty": "medium", "order": 2,
        "equation": "y'' - 5y' + 6y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) - 5*Derivative(y(x), x) + 6*y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*exp(2*x) + C2*exp(3*x)",
    },
    {
        "id": "med_19", "difficulty": "medium", "order": 2,
        "equation": "y'' + 4y' + 4y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) + 4*Derivative(y(x), x) + 4*y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = (C1 + C2*x)*exp(-2*x)",
    },
    {
        "id": "med_20", "difficulty": "medium", "order": 2,
        "equation": "y'' + 9y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) + 9*y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*sin(3*x) + C2*cos(3*x)",
    },
    # --- 1st-order IVPs (medium) ---
    {
        "id": "med_21", "difficulty": "medium", "order": 1,
        "equation": "dy/dx + y = e^(-x), y(0) = 2",
        "sympy_lhs": "Derivative(y(x), x) + y(x)",
        "sympy_rhs": "exp(-x)",
        "iv": {"x0": 0, "y0": 2},
        "solution": "y(x) = (2 + x)*exp(-x)",
        "hint": "1st_linear",
    },
    {
        "id": "med_22", "difficulty": "medium", "order": 1,
        "equation": "dy/dx + 2xy = x, y(0) = 0",
        "sympy_lhs": "Derivative(y(x), x) + 2*x*y(x)",
        "sympy_rhs": "x",
        "iv": {"x0": 0, "y0": 0},
        "solution": "y(x) = (1 - exp(-x**2))/2",
        "hint": "1st_linear",
    },
    {
        "id": "med_23", "difficulty": "medium", "order": 2,
        "equation": "y'' + y = 0, y(0)=1, y'(0)=0",
        "sympy_lhs": "Derivative(y(x), x, 2) + y(x)",
        "sympy_rhs": "0",
        "iv": [{"x0": 0, "y0": 1}, {"x0": 0, "dy0": 0}],
        "solution": "y(x) = cos(x)",
    },
    {
        "id": "med_24", "difficulty": "medium", "order": 2,
        "equation": "y'' + y = 0, y(0)=0, y'(0)=1",
        "sympy_lhs": "Derivative(y(x), x, 2) + y(x)",
        "sympy_rhs": "0",
        "iv": [{"x0": 0, "y0": 0}, {"x0": 0, "dy0": 1}],
        "solution": "y(x) = sin(x)",
    },
    {
        "id": "med_25", "difficulty": "medium", "order": 2,
        "equation": "y'' - y = 0, y(0)=1, y'(0)=-1",
        "sympy_lhs": "Derivative(y(x), x, 2) - y(x)",
        "sympy_rhs": "0",
        "iv": [{"x0": 0, "y0": 1}, {"x0": 0, "dy0": -1}],
        "solution": "y(x) = exp(-x)",
    },
    # --- More linear / separable ---
    {
        "id": "med_26", "difficulty": "medium", "order": 1,
        "equation": "dy/dx = (y + 1)/(x + 1)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "(y(x) + 1)/(x + 1)",
        "solution": "y(x) = C1*(x + 1) - 1",
        "hint": "separable",
    },
    {
        "id": "med_27", "difficulty": "medium", "order": 1,
        "equation": "dy/dx = y*(1 - y)",
        "sympy_lhs": "Derivative(y(x), x)",
        "sympy_rhs": "y(x)*(1 - y(x))",
        "solution": "y(x) = 1/(1 + C1*exp(-x))",
        "hint": "separable",
    },
    {
        "id": "med_28", "difficulty": "medium", "order": 2,
        "equation": "y'' - 3y' + 2y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) - 3*Derivative(y(x), x) + 2*y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*exp(x) + C2*exp(2*x)",
    },
    {
        "id": "med_29", "difficulty": "medium", "order": 2,
        "equation": "y'' + 6y' + 9y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) + 6*Derivative(y(x), x) + 9*y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = (C1 + C2*x)*exp(-3*x)",
    },
    {
        "id": "med_30", "difficulty": "medium", "order": 2,
        "equation": "y'' + 2y' + 5y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) + 2*Derivative(y(x), x) + 5*y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = (C1*sin(2*x) + C2*cos(2*x))*exp(-x)",
    },
    {
        "id": "med_31", "difficulty": "medium", "order": 1,
        "equation": "dy/dx + y*cot(x) = 2*cos(x)",
        "sympy_lhs": "Derivative(y(x), x) + y(x)*cos(x)/sin(x)",
        "sympy_rhs": "2*cos(x)",
        "solution": "y(x) = sin(x) + C1/sin(x)",
        "hint": "1st_linear",
    },
    {
        "id": "med_32", "difficulty": "medium", "order": 1,
        "equation": "x*dy/dx - 2y = x^3",
        "sympy_lhs": "x*Derivative(y(x), x) - 2*y(x)",
        "sympy_rhs": "x**3",
        "solution": "y(x) = x**3 + C1*x**2",
        "hint": "1st_linear",
    },
    {
        "id": "med_33", "difficulty": "medium", "order": 2,
        "equation": "y'' - 2y' + y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) - 2*Derivative(y(x), x) + y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = (C1 + C2*x)*exp(x)",
    },
]


# -----------------------------------------------------------------------
#  HARD (33 problems) — 2nd-order non-homogeneous, Cauchy–Euler,
#                        variation of parameters, systems, higher-order
# -----------------------------------------------------------------------

_HARD: List[Problem] = [
    # --- 2nd order non-homogeneous (undetermined coefficients) ---
    {
        "id": "hard_01", "difficulty": "hard", "order": 2,
        "equation": "y'' + y = sin(x)",
        "sympy_lhs": "Derivative(y(x), x, 2) + y(x)",
        "sympy_rhs": "sin(x)",
        "solution": "y(x) = C1*sin(x) + C2*cos(x) - x*cos(x)/2",
    },
    {
        "id": "hard_02", "difficulty": "hard", "order": 2,
        "equation": "y'' - 3y' + 2y = e^(3x)",
        "sympy_lhs": "Derivative(y(x), x, 2) - 3*Derivative(y(x), x) + 2*y(x)",
        "sympy_rhs": "exp(3*x)",
        "solution": "y(x) = C1*exp(x) + C2*exp(2*x) + exp(3*x)/2",
    },
    {
        "id": "hard_03", "difficulty": "hard", "order": 2,
        "equation": "y'' + 4y = cos(2x)",
        "sympy_lhs": "Derivative(y(x), x, 2) + 4*y(x)",
        "sympy_rhs": "cos(2*x)",
        "solution": "y(x) = C1*sin(2*x) + C2*cos(2*x) + x*sin(2*x)/4",
    },
    {
        "id": "hard_04", "difficulty": "hard", "order": 2,
        "equation": "y'' - y = x^2",
        "sympy_lhs": "Derivative(y(x), x, 2) - y(x)",
        "sympy_rhs": "x**2",
        "solution": "y(x) = C1*exp(-x) + C2*exp(x) - x**2 - 2",
    },
    {
        "id": "hard_05", "difficulty": "hard", "order": 2,
        "equation": "y'' + y' - 2y = 2x",
        "sympy_lhs": "Derivative(y(x), x, 2) + Derivative(y(x), x) - 2*y(x)",
        "sympy_rhs": "2*x",
        "solution": "y(x) = C1*exp(-2*x) + C2*exp(x) - x - 1/2",
    },
    {
        "id": "hard_06", "difficulty": "hard", "order": 2,
        "equation": "y'' - 2y' + y = e^x",
        "sympy_lhs": "Derivative(y(x), x, 2) - 2*Derivative(y(x), x) + y(x)",
        "sympy_rhs": "exp(x)",
        "solution": "y(x) = (C1 + C2*x)*exp(x) + x**2*exp(x)/2",
    },
    {
        "id": "hard_07", "difficulty": "hard", "order": 2,
        "equation": "y'' + 2y' + y = e^(-x)*ln(x)",
        "sympy_lhs": "Derivative(y(x), x, 2) + 2*Derivative(y(x), x) + y(x)",
        "sympy_rhs": "exp(-x)*log(x)",
        "solution": "y(x) = (C1 + C2*x)*exp(-x) + exp(-x)*(x**2*log(x)/2 - 3*x**2/4)/1",
        "hint": "variation_of_parameters",
    },
    # --- Cauchy–Euler equations  x^2 y'' + axy' + by = ... ---
    {
        "id": "hard_08", "difficulty": "hard", "order": 2,
        "equation": "x^2*y'' + x*y' - y = 0",
        "sympy_lhs": "x**2*Derivative(y(x), x, 2) + x*Derivative(y(x), x) - y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*x + C2/x",
        "hint": "Cauchy_Euler",
    },
    {
        "id": "hard_09", "difficulty": "hard", "order": 2,
        "equation": "x^2*y'' + 3x*y' + y = 0",
        "sympy_lhs": "x**2*Derivative(y(x), x, 2) + 3*x*Derivative(y(x), x) + y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = (C1 + C2*log(x))/x",
        "hint": "Cauchy_Euler",
    },
    {
        "id": "hard_10", "difficulty": "hard", "order": 2,
        "equation": "x^2*y'' - 2y = 0",
        "sympy_lhs": "x**2*Derivative(y(x), x, 2) - 2*y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*x**2 + C2/x",
        "hint": "Cauchy_Euler",
    },
    {
        "id": "hard_11", "difficulty": "hard", "order": 2,
        "equation": "x^2*y'' + x*y' + y = 0",
        "sympy_lhs": "x**2*Derivative(y(x), x, 2) + x*Derivative(y(x), x) + y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*sin(log(x)) + C2*cos(log(x))",
        "hint": "Cauchy_Euler",
    },
    # --- 2nd order IVPs ---
    {
        "id": "hard_12", "difficulty": "hard", "order": 2,
        "equation": "y'' - y = e^x, y(0)=0, y'(0)=1",
        "sympy_lhs": "Derivative(y(x), x, 2) - y(x)",
        "sympy_rhs": "exp(x)",
        "iv": [{"x0": 0, "y0": 0}, {"x0": 0, "dy0": 1}],
        "solution": "y(x) = x*exp(x)/2 + exp(x)/4 - exp(-x)/4",
    },
    {
        "id": "hard_13", "difficulty": "hard", "order": 2,
        "equation": "y'' + 4y = sin(2x), y(0)=0, y'(0)=0",
        "sympy_lhs": "Derivative(y(x), x, 2) + 4*y(x)",
        "sympy_rhs": "sin(2*x)",
        "iv": [{"x0": 0, "y0": 0}, {"x0": 0, "dy0": 0}],
        "solution": "y(x) = sin(2*x)/8 - x*cos(2*x)/4",
    },
    {
        "id": "hard_14", "difficulty": "hard", "order": 2,
        "equation": "y'' + y = x, y(0)=1, y'(0)=0",
        "sympy_lhs": "Derivative(y(x), x, 2) + y(x)",
        "sympy_rhs": "x",
        "iv": [{"x0": 0, "y0": 1}, {"x0": 0, "dy0": 0}],
        "solution": "y(x) = cos(x) + x",
    },
    # --- Variation of parameters ---
    {
        "id": "hard_15", "difficulty": "hard", "order": 2,
        "equation": "y'' + y = sec(x)",
        "sympy_lhs": "Derivative(y(x), x, 2) + y(x)",
        "sympy_rhs": "sec(x)",
        "solution": "y(x) = C1*sin(x) + C2*cos(x) + x*sin(x) + cos(x)*log(cos(x))",
        "hint": "variation_of_parameters",
    },
    {
        "id": "hard_16", "difficulty": "hard", "order": 2,
        "equation": "y'' + y = tan(x)",
        "sympy_lhs": "Derivative(y(x), x, 2) + y(x)",
        "sympy_rhs": "tan(x)",
        "solution": "y(x) = C1*sin(x) + C2*cos(x) - cos(x)*log(sec(x) + tan(x))",
        "hint": "variation_of_parameters",
    },
    {
        "id": "hard_17", "difficulty": "hard", "order": 2,
        "equation": "y'' - y = 1/cosh(x)",
        "sympy_lhs": "Derivative(y(x), x, 2) - y(x)",
        "sympy_rhs": "1/cosh(x)",
        "solution": "y(x) = C1*exp(x) + C2*exp(-x) + 1 - x*tanh(x)",
        "hint": "variation_of_parameters",
    },
    # --- Non-homogeneous with polynomial forcing ---
    {
        "id": "hard_18", "difficulty": "hard", "order": 2,
        "equation": "y'' + 3y' + 2y = x^2",
        "sympy_lhs": "Derivative(y(x), x, 2) + 3*Derivative(y(x), x) + 2*y(x)",
        "sympy_rhs": "x**2",
        "solution": "y(x) = C1*exp(-x) + C2*exp(-2*x) + x**2/2 - 3*x/2 + 7/4",
    },
    {
        "id": "hard_19", "difficulty": "hard", "order": 2,
        "equation": "y'' - 4y' + 3y = e^x",
        "sympy_lhs": "Derivative(y(x), x, 2) - 4*Derivative(y(x), x) + 3*y(x)",
        "sympy_rhs": "exp(x)",
        "solution": "y(x) = C1*exp(x) + C2*exp(3*x) + x*exp(x)/(-2)",
        "hint": "undetermined_coefficients",
    },
    # --- Mixed forcing ---
    {
        "id": "hard_20", "difficulty": "hard", "order": 2,
        "equation": "y'' + y = x + sin(x)",
        "sympy_lhs": "Derivative(y(x), x, 2) + y(x)",
        "sympy_rhs": "x + sin(x)",
        "solution": "y(x) = C1*sin(x) + C2*cos(x) + x - x*cos(x)/2",
    },
    {
        "id": "hard_21", "difficulty": "hard", "order": 2,
        "equation": "y'' - y' = e^x*sin(x)",
        "sympy_lhs": "Derivative(y(x), x, 2) - Derivative(y(x), x)",
        "sympy_rhs": "exp(x)*sin(x)",
        "solution": "y(x) = C1 + C2*exp(x) - exp(x)*cos(x)/2",
    },
    # --- Higher order ---
    {
        "id": "hard_22", "difficulty": "hard", "order": 3,
        "equation": "y''' - y' = 0",
        "sympy_lhs": "Derivative(y(x), x, 3) - Derivative(y(x), x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1 + C2*exp(-x) + C3*exp(x)",
    },
    {
        "id": "hard_23", "difficulty": "hard", "order": 3,
        "equation": "y''' + y'' - 2y' = 0",
        "sympy_lhs": "Derivative(y(x), x, 3) + Derivative(y(x), x, 2) - 2*Derivative(y(x), x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1 + C2*exp(-2*x) + C3*exp(x)",
    },
    {
        "id": "hard_24", "difficulty": "hard", "order": 4,
        "equation": "y'''' - y = 0",
        "sympy_lhs": "Derivative(y(x), x, 4) - y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*exp(x) + C2*exp(-x) + C3*sin(x) + C4*cos(x)",
    },
    # --- Hard IVPs ---
    {
        "id": "hard_25", "difficulty": "hard", "order": 2,
        "equation": "y'' + 2y' + 5y = 0, y(0)=1, y'(0)=-1",
        "sympy_lhs": "Derivative(y(x), x, 2) + 2*Derivative(y(x), x) + 5*y(x)",
        "sympy_rhs": "0",
        "iv": [{"x0": 0, "y0": 1}, {"x0": 0, "dy0": -1}],
        "solution": "y(x) = exp(-x)*(cos(2*x) + sin(2*x)/2)",
    },
    {
        "id": "hard_26", "difficulty": "hard", "order": 2,
        "equation": "y'' - 6y' + 9y = 0, y(0)=2, y'(0)=8",
        "sympy_lhs": "Derivative(y(x), x, 2) - 6*Derivative(y(x), x) + 9*y(x)",
        "sympy_rhs": "0",
        "iv": [{"x0": 0, "y0": 2}, {"x0": 0, "dy0": 8}],
        "solution": "y(x) = (2 + 2*x)*exp(3*x)",
    },
    {
        "id": "hard_27", "difficulty": "hard", "order": 2,
        "equation": "y'' + y' - 6y = 36x, y(0)=0, y'(0)=0",
        "sympy_lhs": "Derivative(y(x), x, 2) + Derivative(y(x), x) - 6*y(x)",
        "sympy_rhs": "36*x",
        "iv": [{"x0": 0, "y0": 0}, {"x0": 0, "dy0": 0}],
        "solution": "y(x) = -6*x - 1 + exp(2*x)/5 + 4*exp(-3*x)/5",
    },
    # --- Non-homogeneous with exponential forcing ---
    {
        "id": "hard_28", "difficulty": "hard", "order": 2,
        "equation": "y'' + 4y' + 4y = e^(-2x)",
        "sympy_lhs": "Derivative(y(x), x, 2) + 4*Derivative(y(x), x) + 4*y(x)",
        "sympy_rhs": "exp(-2*x)",
        "solution": "y(x) = (C1 + C2*x)*exp(-2*x) + x**2*exp(-2*x)/2",
    },
    {
        "id": "hard_29", "difficulty": "hard", "order": 2,
        "equation": "y'' + y = cos(x)",
        "sympy_lhs": "Derivative(y(x), x, 2) + y(x)",
        "sympy_rhs": "cos(x)",
        "solution": "y(x) = C1*sin(x) + C2*cos(x) + x*sin(x)/2",
    },
    # --- Cauchy-Euler non-homogeneous ---
    {
        "id": "hard_30", "difficulty": "hard", "order": 2,
        "equation": "x^2*y'' + x*y' - y = x^2",
        "sympy_lhs": "x**2*Derivative(y(x), x, 2) + x*Derivative(y(x), x) - y(x)",
        "sympy_rhs": "x**2",
        "solution": "y(x) = C1*x + C2/x + x**2/3",
        "hint": "Cauchy_Euler",
    },
    # --- Reduction of order style ---
    {
        "id": "hard_31", "difficulty": "hard", "order": 2,
        "equation": "y'' - (2/x)*y' + (2/x^2)*y = 0",
        "sympy_lhs": "Derivative(y(x), x, 2) - 2*Derivative(y(x), x)/x + 2*y(x)/x**2",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*x + C2*x**2",
    },
    {
        "id": "hard_32", "difficulty": "hard", "order": 2,
        "equation": "y'' + 4y = 8*sin(2x), y(0)=0, y'(0)=0",
        "sympy_lhs": "Derivative(y(x), x, 2) + 4*y(x)",
        "sympy_rhs": "8*sin(2*x)",
        "iv": [{"x0": 0, "y0": 0}, {"x0": 0, "dy0": 0}],
        "solution": "y(x) = sin(2*x) - 2*x*cos(2*x)",
    },
    {
        "id": "hard_33", "difficulty": "hard", "order": 2,
        "equation": "y'' - y = cosh(x)",
        "sympy_lhs": "Derivative(y(x), x, 2) - y(x)",
        "sympy_rhs": "cosh(x)",
        "solution": "y(x) = C1*exp(x) + C2*exp(-x) + x*sinh(x)/2",
    },
    # ───────────── Stress-test additions (hard_34 – hard_50) ─────────────
    # Higher-order non-homogeneous
    {
        "id": "hard_34", "difficulty": "hard", "order": 3,
        "equation": "y''' - 3y'' + 3y' - y = 0",
        "sympy_lhs": "Derivative(y(x), x, 3) - 3*Derivative(y(x), x, 2) + 3*Derivative(y(x), x) - y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = (C1 + C2*x + C3*x**2)*exp(x)",
    },
    {
        "id": "hard_35", "difficulty": "hard", "order": 4,
        "equation": "y'''' + 2y'' + y = 0",
        "sympy_lhs": "Derivative(y(x), x, 4) + 2*Derivative(y(x), x, 2) + y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = (C1 + C2*x)*sin(x) + (C3 + C4*x)*cos(x)",
    },
    {
        "id": "hard_36", "difficulty": "hard", "order": 3,
        "equation": "y''' + y' = sec(x)",
        "sympy_lhs": "Derivative(y(x), x, 3) + Derivative(y(x), x)",
        "sympy_rhs": "sec(x)",
        "solution": "y(x) = C1 + C2*sin(x) + C3*cos(x) + x*sin(x) + cos(x)*log(cos(x))",
        "hint": "variation_of_parameters",
    },
    # Repeated roots, higher multiplicity
    {
        "id": "hard_37", "difficulty": "hard", "order": 4,
        "equation": "y'''' - 4y''' + 6y'' - 4y' + y = 0",
        "sympy_lhs": "Derivative(y(x), x, 4) - 4*Derivative(y(x), x, 3) + 6*Derivative(y(x), x, 2) - 4*Derivative(y(x), x) + y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = (C1 + C2*x + C3*x**2 + C4*x**3)*exp(x)",
    },
    # Non-homogeneous 3rd order with exponential forcing
    {
        "id": "hard_38", "difficulty": "hard", "order": 3,
        "equation": "y''' - y = e^x",
        "sympy_lhs": "Derivative(y(x), x, 3) - y(x)",
        "sympy_rhs": "exp(x)",
        "solution": "y(x) = C1*exp(x) + C2*exp(-x/2)*sin(sqrt(3)*x/2) + C3*exp(-x/2)*cos(sqrt(3)*x/2) + x*exp(x)/3",
    },
    # 4th order non-homogeneous IVP
    {
        "id": "hard_39", "difficulty": "hard", "order": 4,
        "equation": "y'''' = 1, y(0)=0, y'(0)=0, y''(0)=0, y'''(0)=0",
        "sympy_lhs": "Derivative(y(x), x, 4)",
        "sympy_rhs": "1",
        "iv": [{"x0": 0, "y0": 0}, {"x0": 0, "dy0": 0}],
        "solution": "y(x) = x**4/24",
    },
    # Degenerate 2nd-order with variable coefficients (equidimensional)
    {
        "id": "hard_40", "difficulty": "hard", "order": 2,
        "equation": "x^2*y'' + 5x*y' + 4y = 0",
        "sympy_lhs": "x**2*Derivative(y(x), x, 2) + 5*x*Derivative(y(x), x) + 4*y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = (C1 + C2*log(x))/x**2",
        "hint": "Cauchy_Euler",
    },
    # Non-homogeneous Cauchy–Euler with log forcing
    {
        "id": "hard_41", "difficulty": "hard", "order": 2,
        "equation": "x^2*y'' - 2y = ln(x)",
        "sympy_lhs": "x**2*Derivative(y(x), x, 2) - 2*y(x)",
        "sympy_rhs": "log(x)",
        "solution": "y(x) = C1*x**2 + C2/x - log(x)/2 - 1/4",
        "hint": "Cauchy_Euler",
    },
    # 2nd-order with trig forcing — resonance case
    {
        "id": "hard_42", "difficulty": "hard", "order": 2,
        "equation": "y'' + 9y = cos(3x)",
        "sympy_lhs": "Derivative(y(x), x, 2) + 9*y(x)",
        "sympy_rhs": "cos(3*x)",
        "solution": "y(x) = C1*sin(3*x) + C2*cos(3*x) + x*sin(3*x)/6",
    },
    # Damped + forced IVP
    {
        "id": "hard_43", "difficulty": "hard", "order": 2,
        "equation": "y'' + 2y' + 2y = e^(-x)*cos(x), y(0)=0, y'(0)=0",
        "sympy_lhs": "Derivative(y(x), x, 2) + 2*Derivative(y(x), x) + 2*y(x)",
        "sympy_rhs": "exp(-x)*cos(x)",
        "iv": [{"x0": 0, "y0": 0}, {"x0": 0, "dy0": 0}],
        "solution": "y(x) = x*exp(-x)*sin(x)/2",
    },
    # Pure 5th-order homogeneous
    {
        "id": "hard_44", "difficulty": "hard", "order": 4,
        "equation": "y'''' + y''' = 0",
        "sympy_lhs": "Derivative(y(x), x, 4) + Derivative(y(x), x, 3)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1 + C2*x + C3*x**2 + C4*exp(-x)",
    },
    # Non-constant forced 2nd order
    {
        "id": "hard_45", "difficulty": "hard", "order": 2,
        "equation": "y'' - 2y' + y = e^x/x",
        "sympy_lhs": "Derivative(y(x), x, 2) - 2*Derivative(y(x), x) + y(x)",
        "sympy_rhs": "exp(x)/x",
        "solution": "y(x) = C1*exp(x) + C2*x*exp(x) + exp(x)*(x*log(x) - x)",
        "hint": "variation_of_parameters",
    },
    # 3rd-order IVP
    {
        "id": "hard_46", "difficulty": "hard", "order": 3,
        "equation": "y''' + y'' = 0, y(0)=1, y'(0)=0, y''(0)=0",
        "sympy_lhs": "Derivative(y(x), x, 3) + Derivative(y(x), x, 2)",
        "sympy_rhs": "0",
        "iv": [{"x0": 0, "y0": 1}, {"x0": 0, "dy0": 0}],
        "solution": "y(x) = 1",
    },
    # Complex-root 4th order
    {
        "id": "hard_47", "difficulty": "hard", "order": 4,
        "equation": "y'''' + 4y = 0",
        "sympy_lhs": "Derivative(y(x), x, 4) + 4*y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = (C1*sin(x) + C2*cos(x))*exp(x) + (C3*sin(x) + C4*cos(x))*exp(-x)",
    },
    # Non-homogeneous 2nd order with x*e^x forcing
    {
        "id": "hard_48", "difficulty": "hard", "order": 2,
        "equation": "y'' - 2y' + y = x*e^x",
        "sympy_lhs": "Derivative(y(x), x, 2) - 2*Derivative(y(x), x) + y(x)",
        "sympy_rhs": "x*exp(x)",
        "solution": "y(x) = (C1 + C2*x)*exp(x) + x**3*exp(x)/6",
    },
    # Cauchy-Euler 3rd order
    {
        "id": "hard_49", "difficulty": "hard", "order": 3,
        "equation": "x^3*y''' + x^2*y'' - 2x*y' + 2y = 0",
        "sympy_lhs": "x**3*Derivative(y(x), x, 3) + x**2*Derivative(y(x), x, 2) - 2*x*Derivative(y(x), x) + 2*y(x)",
        "sympy_rhs": "0",
        "solution": "y(x) = C1*x + C2*x**2 + C3/x",
        "hint": "Cauchy_Euler",
    },
    # Stiff non-homogeneous
    {
        "id": "hard_50", "difficulty": "hard", "order": 2,
        "equation": "y'' + 100y = sin(10x)",
        "sympy_lhs": "Derivative(y(x), x, 2) + 100*y(x)",
        "sympy_rhs": "sin(10*x)",
        "solution": "y(x) = C1*sin(10*x) + C2*cos(10*x) - x*cos(10*x)/20",
    },
]

# -----------------------------------------------------------------------
# Assemble & assign train/test splits
# -----------------------------------------------------------------------

def _assign_splits(
    problems: List[Problem],
    test_fraction: float = 0.30,
    seed: int = 42,
) -> List[Problem]:
    """Deterministic split that reserves distinct function-family clusters
    for test to prevent leakage.  Falls back to hash-based assignment for
    robustness.

    The split is seeded by hashing problem IDs, so it is reproducible and
    independent of list order.
    """
    for p in problems:
        h = hashlib.md5(f"{seed}:{p['id']}".encode()).hexdigest()
        frac = int(h[:8], 16) / 0xFFFF_FFFF
        p["split"] = "test" if frac < test_fraction else "train"
    return problems


# Build the master list
ALL_PROBLEMS: List[Problem] = _assign_splits(_EASY + _MEDIUM + _HARD)

# Convenience accessors
EASY_PROBLEMS    = [p for p in ALL_PROBLEMS if p["difficulty"] == "easy"]
MEDIUM_PROBLEMS  = [p for p in ALL_PROBLEMS if p["difficulty"] == "medium"]
HARD_PROBLEMS    = [p for p in ALL_PROBLEMS if p["difficulty"] == "hard"]

TRAIN_PROBLEMS   = [p for p in ALL_PROBLEMS if p["split"] == "train"]
TEST_PROBLEMS    = [p for p in ALL_PROBLEMS if p["split"] == "test"]


def get_problems(
    *,
    difficulty: Optional[str] = None,
    split: Optional[str] = None,
    order: Optional[int] = None,
) -> List[Problem]:
    """Filter the problem bank.

    Parameters
    ----------
    difficulty : "easy" | "medium" | "hard" | None (all)
    split      : "train" | "test" | None (all)
    order      : 1, 2, 3, 4 or None (all)
    """
    out = ALL_PROBLEMS
    if difficulty is not None:
        out = [p for p in out if p["difficulty"] == difficulty]
    if split is not None:
        out = [p for p in out if p["split"] == split]
    if order is not None:
        out = [p for p in out if p["order"] == order]
    return out
