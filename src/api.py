from fastapi import FastAPI
from fastapi import Query
from src.retrieval.search import hybrid_search
from src.analytics.temporal import get_timeline
from fastapi import HTTPException
from src.indexing.connection import get_es
app = FastAPI()
@app.get("/")
def home():
    return {"message": "Hello Osama"}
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
        raise HTTPException(status_code=501, detail=str(error))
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
        raise HTTPException(status_code=501, detail=str(error))

@app.get("/health")
def health_check():
    es = get_es()

    if not es.ping():
        raise HTTPException(
            status_code=503,
            detail="Elasticsearch is not available"
        )

    return {
        "api": "running",
        "elasticsearch": "connected"
    }




