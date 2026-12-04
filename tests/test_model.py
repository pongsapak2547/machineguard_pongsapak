"""The saved model must reproduce the numbers in the report, the slides and the web app."""
import unittest

import numpy as np
import torch

from app import predictor as pm
from src.data import LEAKAGE_COLS, RULE_COLS, TARGET, build_features, split_raw
from src.rules import RISK, check, measure
from src.shapley import ExactShapley
from src.train import metrics_at


class DataTest(unittest.TestCase):
    def test_split_is_stratified_and_disjoint(self):
        parts = split_raw()
        self.assertEqual([len(p) for p in parts], [7000, 1500, 1500])
        self.assertEqual([int(p[TARGET].sum()) for p in parts], [237, 51, 51])
        ids = [set(p["UDI"]) for p in parts]
        self.assertEqual(len(ids[0] | ids[1] | ids[2]), 10000)

    def test_no_leakage_column_reaches_the_model(self):
        self.assertFalse(set(pm.META["features"]) & {*LEAKAGE_COLS, TARGET, "UDI", "Product ID"})

    def test_engineered_features(self):
        row = pm.TEST.head(1)
        out = build_features(row, engineered=True).iloc[0]
        r = row.iloc[0]
        self.assertAlmostEqual(out["Temp diff [K]"], r["Process temperature [K]"] - r["Air temperature [K]"])
        self.assertAlmostEqual(out["Power [W]"], r["Torque [Nm]"] * r["Rotational speed [rpm]"] * 2 * np.pi / 60)
        self.assertAlmostEqual(out["Strain [min*Nm]"], r["Tool wear [min]"] * r["Torque [Nm]"])

    def test_rule_features_match_the_rule_check_of_the_web_app(self):
        rows = pm.TEST.head(300)
        inputs = build_features(rows, engineered=True, rules=True)
        self.assertEqual(list(inputs.columns)[-4:], RULE_COLS)
        for (_, r), (_, x) in zip(rows.iterrows(), inputs.iterrows()):
            status = {k: v == RISK for k, v in check(measure(r)).items()}
            self.assertEqual([x["heat_risk"] == 1, x["power_out"] == 1, x["strain_ratio"] > 1, x["wear_200"] == 1],
                             [status[k] for k in ("heat", "power", "strain", "wear")])


class ShapleyTest(unittest.TestCase):
    def test_linear_model_has_the_known_answer(self):
        rng = np.random.default_rng(0)
        weights, background = np.array([2.0, -1.0, 0.5, 3.0], np.float32), rng.normal(size=(20, 4)).astype(np.float32)
        x = rng.normal(size=4).astype(np.float32)
        res = ExactShapley(lambda t: t @ torch.from_numpy(weights), background, {"a": [0], "b": [1], "cd": [2, 3]})(x)
        each = weights * (x - background.mean(axis=0))
        np.testing.assert_allclose(res["shap"], [each[0], each[1], each[2] + each[3]], atol=1e-5)
        self.assertAlmostEqual(res["base"] + res["shap"].sum(), res["log_odds"], places=5)


class ModelTest(unittest.TestCase):
    def test_test_set_result_matches_saved_metrics(self):
        m = metrics_at(pm.TEST[TARGET].values, pm.predict_frame(pm.TEST), pm.THRESHOLD)
        saved = pm.META["test_metrics"]
        self.assertEqual([m[k] for k in ("tp", "fp", "fn", "tn")], [saved[k] for k in ("tp", "fp", "fn", "tn")])
        self.assertAlmostEqual(m["pr_auc"], saved["pr_auc"], places=4)
        cost = pm.COST["missed_failure"] * m["fn"] + pm.COST["false_alarm"] * m["fp"]
        self.assertEqual(cost, saved["cost"])


class RulesTest(unittest.TestCase):
    BASE = {"Type": "L", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500.0, "Torque [Nm]": 40.0, "Tool wear [min]": 50.0}

    def status(self, **changes):
        return check(measure({**self.BASE, **changes}))

    def test_normal_machine(self):
        self.assertEqual(set(self.status().values()), {"ok"})

    def test_each_mechanism(self):
        cases = {
            "heat": {"Process temperature [K]": 308.0, "Rotational speed [rpm]": 1300.0},
            "power": {"Torque [Nm]": 70.0},
            "strain": {"Tool wear [min]": 190.0, "Torque [Nm]": 60.0},
            "wear": {"Tool wear [min]": 200.0},
        }
        for key, changes in cases.items():
            with self.subTest(key):
                self.assertEqual(self.status(**changes)[key], "risk")

    def test_watch_zone_is_ten_percent(self):
        self.assertEqual(self.status(**{"Tool wear [min]": 180.0})["wear"], "watch")
        self.assertEqual(self.status(**{"Tool wear [min]": 179.0})["wear"], "ok")


if __name__ == "__main__":
    unittest.main()
