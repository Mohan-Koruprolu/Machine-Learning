"""HTTP service primitives: authentication, request limits and instrumentation."""
import hmac
import os
import time
import logging
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from starlette.responses import Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

def make_app(name):
    app=FastAPI(title=name,version="2.0")
    bearer=HTTPBearer(auto_error=False)
    def authorize(credentials:HTTPAuthorizationCredentials|None=Depends(bearer)):
        key=os.getenv("APP_API_KEY")
        if not key:
            raise HTTPException(503,"API key is not configured")
        if not credentials or not hmac.compare_digest(credentials.credentials.encode(),key.encode()):
            raise HTTPException(401,"Invalid credentials",headers={"WWW-Authenticate":"Bearer"})
    requests=Counter("ai_http_requests_total","HTTP requests",["path","status"])
    latency=Histogram("ai_http_duration_seconds","HTTP duration",["path"])
    @app.middleware("http")
    async def observe(request,call_next):
        start=time.perf_counter()
        if request.method=="POST":
            try:
                size=int(request.headers.get("content-length","0"))
            except ValueError:
                return Response(status_code=400)
            if size>1_000_000:
                return Response(status_code=413)
        response=await call_next(request)
        path=request.scope.get("route")
        label=getattr(path,"path","unmatched")
        requests.labels(label,str(response.status_code)).inc()
        latency.labels(label).observe(time.perf_counter()-start)
        logging.getLogger("ai.audit").info("method=%s path=%s status=%s",request.method,label,response.status_code)
        return response
    @app.get("/health")
    def health():
        return {"status":"ok"}
    @app.get("/ready")
    def ready():
        import vector_store
        try:
            with vector_store.connection() as db:
                db.execute("SELECT 1 FROM knowledge LIMIT 1")
        except Exception:
            raise HTTPException(503,"Storage unavailable")
        return {"status":"ready"}
    @app.get("/metrics",include_in_schema=False)
    def metrics():
        return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)
    endpoint=os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if endpoint:
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        provider=TracerProvider(resource=Resource.create({"service.name":name}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        FastAPIInstrumentor.instrument_app(app,tracer_provider=provider)
    else:
        FastAPIInstrumentor.instrument_app(app)
    return app,authorize
