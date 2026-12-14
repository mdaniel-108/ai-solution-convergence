"""Conditional bound on the converged share (eq:dilution) with its inputs varied (TOSEM v11; reviews: "the
bound is a conditional sensitivity analysis; carry the field gap's interval through").

q2 case: converged solvers' similarity to the others unchanged -> q = sqrt(U/G); linear case: raised by G/2 ->
q = U/G. G: field gap (point and 95% CI, measure #1); U: upper 95% limit of the AOJ median change, from the
problem bootstrap (as reported) and from the two-way problem x solver bootstrap.
Aggregates only -> results/bound_sensitivity/summary.json
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def main():
    G = {"point": 0.1006, "ci_low": 0.074, "ci_high": 0.130}  # paper Table field / RQ2 text (measure #1)
    ab = json.loads((ROOT / "author_bootstrap" / "summary.json").read_text(encoding="utf-8"))
    out = {}
    for which in ("challenge", "course"):
        prim = json.loads((ROOT / "aoj_same_problem" / which / "summary.json").read_text(encoding="utf-8"))["primary"]
        Us = {"problem_bootstrap": prim["ci95"][1], "two_way_bootstrap": ab[which]["two_way_user_problem_bootstrap_ci95"][1]}
        out[which] = {u_name: {g_name: dict(U=U, G=g, q_linear=round(U / g, 3), q_square=round(math.sqrt(U / g), 3))
                               for g_name, g in G.items()} for u_name, U in Us.items()}
    (ROOT / "bound_sensitivity").mkdir(exist_ok=True)
    (ROOT / "bound_sensitivity" / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
