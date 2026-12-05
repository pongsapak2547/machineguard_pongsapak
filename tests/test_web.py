"""The web API answers correctly and never crashes on bad input."""
import io
import json
import unittest
from pathlib import Path

from app.app import app
from app.validation import MAX_UPLOAD_MB

ROOT = Path(__file__).resolve().parents[1]
HEADER = "Type,Air temperature [K],Process temperature [K],Rotational speed [rpm],Torque [Nm],Tool wear [min]"
GOOD = "L,300,310,1500,40,10"
MACHINE = {"type": "L", "air_temp": 300, "process_temp": 310, "rpm": 1500, "torque": 40, "tool_wear": 10}


class WebTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def upload(self, *lines, header=HEADER, raw=None):
        data = raw if raw is not None else "\n".join([header, *lines]).encode("utf-8")
        return self.client.post("/api/batch", data={"file": (io.BytesIO(data), "m.csv")}, content_type="multipart/form-data")

    def test_page_and_static_files(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        for path in ("style.css", "js/core.js", "js/single.js", "js/batch.js", "js/about.js", "js/main.js"):
            with self.subTest(path), self.client.get(f"/static/{path}") as res:
                self.assertEqual(res.status_code, 200)

    def test_presets_predict(self):
        info = self.client.get("/api/info").get_json()
        alerts = {}
        for p in info["presets"]:
            res = self.client.post("/api/predict", json=p).get_json()
            self.assertEqual(res["alert"], res["probability"] >= info["threshold"])
            self.assertLessEqual(sum(i["main"] for i in res["indicators"]), 1)
            alerts[p["code"]] = res["alert"]
        self.assertEqual(alerts, {"normal": False, "HDF": True, "PWF": True, "OSF": True, "TWF": False})

    def test_sample_counts(self):
        rows = self.client.get("/api/sample").get_json()["rows"]
        alerts = [r for r in rows if r["probability"] >= 0.21]
        self.assertEqual((len(rows), len(alerts), sum(r["actual"] for r in alerts)), (1500, 55, 45))

    def test_tool_change_rule_covers_the_missed_wear_failure(self):
        info = self.client.get("/api/info").get_json()
        preset = next(p for p in info["presets"] if p["code"] == "TWF")
        self.assertFalse(self.client.post("/api/predict", json=preset).get_json()["alert"])
        self.assertGreaterEqual(preset["tool_wear"], info["wear_rule"]["limit"])
        self.assertEqual(info["wear_rule"]["wear_failures_covered"], info["wear_rule"]["wear_failures"])

    def test_shap_values_add_up_and_match_the_saved_analysis(self):
        saved = json.loads((ROOT / "results" / "shap.json").read_text(encoding="utf-8"))["example"]
        preset = next(p for p in self.client.get("/api/info").get_json()["presets"] if p["id"] == saved["id"])
        res = self.client.post("/api/explain", json=preset).get_json()
        self.assertAlmostEqual(res["base"] + sum(f["shap"] for f in res["factors"]), res["log_odds"], places=4)
        expected = {f["feature"]: f["value"] for f in saved["shap"]}
        for f in res["factors"]:
            self.assertAlmostEqual(f["shap"], expected[f["feature"]], places=3)

    def test_whatif_curve(self):
        res = self.client.post("/api/whatif", json={**MACHINE, "variable": "torque"}).get_json()
        self.assertEqual(len(res["x"]), len(res["p"]))
        self.assertTrue(all(0 <= p <= 1 for p in res["p"]))

    def test_bad_json_returns_400(self):
        bodies = [[1, 2], 5, "x", None, {}, {**MACHINE, "type": "X"}, {**MACHINE, "rpm": "abc"}, {**MACHINE, "rpm": 1e9},
                  {**MACHINE, "torque": float("inf")}, {**MACHINE, "torque": float("nan")}]
        for body in bodies:
            for url in ("/api/predict", "/api/explain", "/api/whatif"):
                with self.subTest(url=url, body=body):
                    res = self.client.post(url, json=body)
                    self.assertEqual(res.status_code, 400)
                    self.assertTrue(res.get_json()["errors"])

    def test_unusable_csv_rows_are_skipped(self):
        res = self.upload(GOOD, "L,inf,310,1500,40,10", "L,,310,1500,40,10", "X,300,310,1500,40,10", "L,abc,310,1500,40,10")
        self.assertEqual(res.status_code, 200)
        self.assertEqual((res.get_json()["skipped"], len(res.get_json()["rows"])), (4, 1))

    def test_csv_rows_outside_the_form_limits_are_skipped(self):
        res = self.upload(GOOD, "L,300,310,-500,40,10", "L,300,310,99999,40,10", "L,1000,310,1500,40,10", "L,300,310,1500,40,300")
        self.assertEqual(res.status_code, 200)
        self.assertEqual((res.get_json()["skipped"], len(res.get_json()["rows"])), (4, 1))

    def test_whole_dataset_is_inside_the_limits(self):
        raw = (ROOT / "data" / "ai4i2020.csv").read_bytes()
        res = self.upload(raw=raw)
        self.assertEqual((res.get_json()["skipped"], len(res.get_json()["rows"])), (0, 10000))

    def test_incomplete_labels_are_ignored(self):
        for label in ("inf", "", "2"):
            with self.subTest(label):
                res = self.upload(f"{GOOD},1", f"{GOOD},{label}", header=f"{HEADER},Machine failure")
                self.assertEqual([r["actual"] for r in res.get_json()["rows"]], [None, None])

    def test_thai_excel_csv(self):
        raw = f"Product ID,{HEADER}\nเครื่อง1,{GOOD}\n".encode("cp874")
        self.assertEqual(self.upload(raw=raw).get_json()["rows"][0]["id"], "เครื่อง1")

    def test_unreadable_files_return_400(self):
        files = {"empty": b"", "binary": b"PK\x03\x04\x00\xff\xfe", "no rows": HEADER.encode(),
                 "missing column": b"Type,rpm\nL,1500\n"}
        for name, raw in files.items():
            with self.subTest(name):
                self.assertEqual(self.upload(raw=raw).status_code, 400)

    def test_large_file_returns_message(self):
        res = self.upload(raw=b"0" * (MAX_UPLOAD_MB * 1024 * 1024 + 1))
        self.assertEqual(res.status_code, 413)
        self.assertIn(str(MAX_UPLOAD_MB), res.get_json()["errors"][0])


if __name__ == "__main__":
    unittest.main()
