from elastic_transport import TransportError
from elasticsearch import ApiError
from fastapi import FastAPI, HTTPException, Query

from src.analytics.geographic import get_geographic_report
from src.analytics.temporal import get_timeline
from src.indexing.connection import get_es
from src.retrieval.autocomplete import autocomplete
from src.retrieval.search import hybrid_search

app = FastAPI()


@app.get("/analytics/geographic")
def geographic_analytics(text_query: str = "", temporal_query: str = "",
                         spatial_query: str = ""):
    """Return geographic statistics for matching articles."""
    try:
        return get_geographic_report(text_query, temporal_query, spatial_query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (ApiError, TransportError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail="Geographic report unavailable") from exc


@app.get("/autocomplete")
def suggest_titles(prefix: str = Query(default="", max_length=256)) -> list[str]:
    """Fetch title completions without running the hybrid search."""
    prefix = prefix.strip()
    if len(prefix) < 3:
        return []
    try:
        with get_es() as es:
            return autocomplete(es.options(request_timeout=2, max_retries=0), prefix)
    except (ApiError, TransportError) as exc:
        raise HTTPException(status_code=503, detail="Title suggestions unavailable") from exc


@app.get("/")
def home():
    """Identify the service and link to its API documentation."""
    return {"service": "Dispatch", "docs": "/docs"}


def _run_search(operation, *args, **kwargs):
    """Translate shared search and timeline errors into HTTP responses."""
    try:
        return operation(*args, **kwargs)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except NotImplementedError as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    except (ApiError, TransportError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail="Search service unavailable") from exc


@app.get("/search")
def search(
    text_query: str = "",
    temporal_query: str = "",
    spatial_query: str = "",
    top_k: int = Query(default=10, ge=1, le=100),
    include_context: bool = False
):
    """Return ranked articles for the supplied query."""
    return _run_search(hybrid_search, text_query, temporal_query, spatial_query, top_k,
                       include_context=include_context)


@app.get("/analytics/temporal")
def temporal_analytics(
    text_query: str = "",
    temporal_query: str = "",
    spatial_query: str = ""
):
    """Return daily counts for matching articles."""
    return _run_search(get_timeline, text_query, temporal_query, spatial_query)


@app.get("/health")
def health_check():
    """Check that Elasticsearch answers a ping."""
    with get_es() as es:
        available = es.ping()
    if not available:
        raise HTTPException(status_code=503, detail="Elasticsearch is not available")
    return {"api": "running", "elasticsearch": "connected"}
