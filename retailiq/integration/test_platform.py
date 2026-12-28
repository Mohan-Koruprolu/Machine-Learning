import os
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
import warehouse
import vector_store as vs
import workflow
from api import app

class PlatformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warehouse.initialize()
        warehouse.synthetic()
        cls.client=TestClient(app)
        cls.headers={"Authorization":"Bearer "+os.environ["APP_API_KEY"]}
    def test_auth(self):
        self.assertEqual(self.client.post("/v1/investigate",json={"question":"sales"}).status_code,401)
    def test_readiness_and_metrics(self):
        self.assertEqual(self.client.get("/ready").status_code,200)
        self.assertIn("ai_http_requests_total",self.client.get("/metrics").text)
    def test_graph_and_sql(self):
        r=self.client.post("/v1/investigate",headers=self.headers,json={"question":"sales and delivery by region"})
        self.assertEqual(r.status_code,200,r.text)
        data=r.json()
        self.assertEqual(set(data["tools"]),{"revenue","delivery","regions"})
        self.assertFalse(data["errors"])
        self.assertIn("synthesize",data["trace"])
        delivery=next(x for x in data["evidence"] if x["source"]=="query:delivery")
        self.assertEqual(delivery["rows"][0]["region"],"West")
    def test_persistent_retrieval(self):
        vs.index("test:document","checkout warranty replacement damaged screen")
        hits=vs.search("warranty replacement damaged screen")
        self.assertTrue(any(x["source"].startswith("test:document") for x in hits))
        self.assertTrue(all("#" in x["source"] for x in hits))
    def test_abstention(self):
        self.assertFalse(workflow.investigate("weather tomorrow")["evidence"])
    def test_retry(self):
        with patch("warehouse.query",side_effect=[RuntimeError("temporary"),{"source":"query:regions","rows":[]}]):
            report=workflow.investigate("region")
        self.assertIn("retry:regions",report["trace"])
        self.assertEqual(report["tools"],["regions"])
    def test_chunking(self):
        c=list(vs.chunks(" ".join(str(i) for i in range(20)),size=8,overlap=2))
        self.assertEqual(c[0].split()[-2:],c[1].split()[:2])

    def test_model_output_is_bounded(self):
        import model_provider
        with patch("model_provider.structured",return_value={"tools":["valid","invalid",{}, "valid"]}):
            self.assertEqual(model_provider.select("test",["valid"]),["valid"])
        with patch("model_provider.structured",side_effect=RuntimeError("offline")):
            self.assertEqual(model_provider.select("test",["valid"]),[])
    def test_dashboard_startup(self):
        from streamlit.testing.v1 import AppTest
        from pathlib import Path
        at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"platform_dashboard.py"),default_timeout=20).run()
        self.assertFalse(at.exception)
        self.assertTrue(at.button)
