from fastapi import FastAPI
from fastapi import Query
from src.retrieval.search import hybrid_search
from src.analytics.temporal import get_timeline
from fastapi import HTTPException
from src.indexing.connection import get_es
from src.retrieval.autocomplete import autocomplete
from src.analytics.geographic import get_geographic_report
from elasticsearch import ApiError
from elastic_transport import TransportError

app = FastAPI()


@app.get("/analytics/geographic")
def geographic_analytics(text_query: str = "", temporal_query: str = "",
                         spatial_query: str = ""):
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
    return {"service": "Dispatch", "docs": "/docs"}


@app.get("/search")
def search(
        text_query: str="",
        temporal_query: str="",
        spatial_query: str="",
        top_k: int = Query(default=10, ge=1, le=100)
):
    try:
        return hybrid_search(
            text_query, temporal_query, spatial_query, top_k
        )

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except NotImplementedError as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    except (ApiError, TransportError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail="Search service unavailable") from exc


@app.get("/analytics/temporal")
def temporal_analytics(
    text_query: str = "",
    temporal_query: str = "",
    spatial_query: str = ""
):
    try:
        return get_timeline(text_query, temporal_query, spatial_query)


    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except NotImplementedError as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    except (ApiError, TransportError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail="Search service unavailable") from exc


@app.get("/health")
def health_check():
    with get_es() as es:
        available = es.ping()
    if not available:
        raise HTTPException(
            status_code=503,
            detail="Elasticsearch is not available"
        )

    return {
        "api": "running",
        "elasticsearch": "connected"
    }
