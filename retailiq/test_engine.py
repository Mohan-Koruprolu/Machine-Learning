import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import engine

class RetailTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name)/"orders.db"
        engine.seed(self.db)
        self.addCleanup(self.tmp.cleanup)
    def test_seed_idempotent(self):
        engine.seed(self.db)
        result = engine.investigate(self.db,"sales by month")
        self.assertEqual(len(result["evidence"][0]["rows"]),6)
        self.assertIn("changed -",result["answer"][0])
    def test_region_delay(self):
        result = engine.investigate(self.db,"late delivery by region")
        delivery = next(x for x in result["evidence"] if x["source"]=="query:delivery")
        self.assertEqual(delivery["rows"][0]["region"],"West")
    def test_retrieval(self):
        result = engine.investigate(self.db,"reviews about broken screen")
        reviews = [x for x in result["evidence"] if x["source"].startswith("review:")]
        self.assertTrue(reviews)
        self.assertTrue(all("broken screen" in x["text"] for x in reviews))
    def test_multi_tool(self):
        result = engine.investigate(self.db,"sales and delivery complaints")
        self.assertEqual(set(result["tools"]),{"revenue","delivery","reviews"})
    def test_unknown_abstains(self):
        self.assertFalse(engine.investigate(self.db,"weather tomorrow")["evidence"])
    def test_untrusted_planner(self):
        with patch("engine.ollama",return_value={"tools":["DROP TABLE orders","revenue",{},None]}):
            self.assertEqual(engine.plan("arbitrary input","dummy"),["revenue"])
        self.assertTrue(engine.investigate(self.db,"sales")["evidence"])
    def test_planner_unavailable(self):
        with patch("engine.ollama",side_effect=OSError("offline")):
            self.assertEqual(engine.plan("sales","dummy"),["revenue"])
    def test_input_limit(self):
        with self.assertRaises(ValueError):
            engine.investigate(self.db,"x"*1001)
if __name__ == "__main__":
    unittest.main()
