"""Offline regression checks. No running ES node, network or model downloads."""
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import check_dispatch as check
from src.analytics import geographic, temporal
from src.extraction import gazetteer, temporal as dates
from src.indexing import create_index, indexer
from src.preprocessing.parser import parse_article
from src.retrieval import search
from src.retrieval.autocomplete import autocomplete
from src.retrieval.temporal_score import parse_temporal_query


@pytest.mark.parametrize("name,cc,kind", [
    ("BRAZIL","BR","country_or_territory"), ("United Kingdom","GB","country_or_territory"),
    ("Tokyo","JP","city"), ("London","GB","city"), ("New York","US","city"),
    ("Persian Gulf",None,"gulf"), ("BAHIA","BR","state")])
def test_locations(name,cc,kind):
    row = gazetteer.resolve(name)
    assert (row["country_code"], row["kind"]) == (cc, kind)
    assert search.parse_spatial_query(name) == row["location"]


def test_names():
    assert gazetteer.resolve("Georgia", ["Tbilisi"])["country_code"] == "GE"
    assert gazetteer.resolve("Georgia", ["Atlanta"])["country_code"] == "US"
    assert gazetteer.resolve("London", ["Canada"])["country_code"] == "CA"
    assert gazetteer.country_for_label("el-salvador")["country_code"] == "SV"


def test_geopoint_priority():
    article = {"dateline": "SALVADOR, Feb 26 -", "content": "Bahia, Tokyo, Tokyo",
               "places": ["el-salvador", "usa"]}
    with patch("src.extraction.geographic.extract_place_names",return_value=["Bahia","Tokyo"]):
        saved = gazetteer.geocode_article(article)
    assert {r["text"] for r in saved["georeferences"]} == {"Bahia","Tokyo"}
    city = gazetteer.resolve("Salvador", ["Bahia"])
    assert indexer.resolve_geopoint(article, saved) == (city["location"], "dateline")
    article["dateline"] = ""
    assert indexer.resolve_geopoint(article, saved) == (gazetteer.resolve("Tokyo")["location"], "georeference")
    article["content"] = ""
    assert indexer.resolve_geopoint(article, saved) == (gazetteer.resolve("El Salvador")["location"], "places")
    article["places"] = []
    assert indexer.resolve_geopoint(article, saved) == (None, None)


def test_unproc():
    missing = Counter()
    row = parse_article('<REUTERS NEWID="1"><DATE>26-FEB-1987 10:00:00</DATE>'
                        '<TEXT TYPE="UNPROC">Useful content</TEXT></REUTERS>', missing)
    assert row["content"] == "Useful content"
    assert missing == {"title":1, "body":1, "dateline":1}


def test_protect_live():
    with patch.object(create_index, "ES_INDEX", "reuters"), patch.object(create_index, "get_es") as client:
        with pytest.raises(ValueError):
            create_index.create_index(recreate=True)
        client.assert_not_called()


def test_test_index_only():
    with patch.object(create_index, "ES_INDEX", "reuters_build"), patch.object(create_index, "get_es") as client:
        create_index.create_index(recreate=True)
        es = client.return_value.__enter__.return_value
        es.indices.delete.assert_called_once_with(index="reuters_build")
        assert es.indices.create.call_args.kwargs["index"] == "reuters_build"


def blank_doc(text):
    return SimpleNamespace(text=text, ents=[], char_span=lambda *a,**kw:None)


@pytest.mark.parametrize("text,expected", [
    ("the week ended February 22", ("1987-02-16","1987-02-22")),
    ("last week of March 1987", ("1987-03-25", "1987-03-31")),
    ("15 June 1987", ("1987-06-15",None)), ("last year", ("1986-01-01","1986-12-31")),
    ("April 1987", ("1987-04-01","1987-04-30")), ("February 1987", ("1987-02-01","1987-02-28"))])
def test_temporal_rules(text, expected):
    with patch.object(dates,"get_nlp",return_value=blank_doc):
        assert parse_temporal_query(text,"1987-02-26") == expected


def test_auto():
    es = MagicMock()
    es.search.side_effect = [{"hits":{"hits":[]}},{"hits":{"hits":[{"_source":{"title":"BAHIA COCOA REVIEW"}}]}}]
    assert autocomplete(es, "co") == []
    assert not es.search.called
    assert autocomplete(es, "cocao") == ["BAHIA COCOA REVIEW"]
    assert es.search.call_args.kwargs["query"]["match"]["title.autocomplete"]["fuzziness"] == "AUTO"


@pytest.mark.parametrize("query", [("", "", ""), ("oil", "March 1987", "United States"), *check.QUESTIONS.values()])
def test_filters(query):
    es = MagicMock()
    es.__enter__.return_value = es
    es.search.return_value = {"aggregations":{"daily_articles":{"buckets":[]}}}
    with patch.object(dates,"get_nlp",return_value=blank_doc), patch.object(temporal,"get_es",return_value=es), \
            patch.object(geographic,"get_es",return_value=es), patch.object(geographic,"format_report"):
        temporal.get_timeline(*query)
        time = es.search.call_args.kwargs
        geographic.get_geographic_report(*query)
        geo = es.search.call_args.kwargs
    assert time["query"] == geo["query"]
    assert time["aggs"]["daily_articles"]["date_histogram"]["calendar_interval"] == "1d"
    assert geo["aggs"]["geo"]["aggs"]["original"]["terms"]["field"] == "georeferences.text"
    assert geo["aggs"]["geo"]["aggs"]["original"]["aggs"]["articles"] == {"reverse_nested":{}}


def test_ranking():
    hits = [{"_source":{"date":"1987-03-11"},"_score":0.40,"_id":"1"},
            {"_source":{"date":"1987-06-01"},"_score":0.41,"_id":"2"}]
    with patch.object(search, "get_es"), patch.object(search,"scan",return_value=hits) as scan, \
            patch.object(search,"generate_embedding",return_value=[1.0]*384), \
            patch.object(dates,"get_nlp",return_value=blank_doc):
        assert search.hybrid_search("oil","March 1987",top_k=1)[0]["_id"] == "1"
        spec = scan.call_args.kwargs["query"]
        script = spec["query"]["script_score"]["script"]
        assert "cosineSimilarity" in script["source"]
        assert script["params"]["alpha"] == pytest.approx(.4/.85)
        assert spec["track_scores"] is True


def test_q5():
    hits = [{"_source":{"date":"1987-06-15","geopoint":gazetteer.resolve("London")["location"]},
             "_score":1, "_id":"8"}]
    with patch.object(search,"get_es"), patch.object(search,"scan",return_value=hits), \
            patch.object(search,"generate_embedding") as embed, patch.object(dates,"get_nlp",return_value=blank_doc):
        assert search.hybrid_search(*check.QUESTIONS["Q5"])[0]["_score"] == pytest.approx(1)
        embed.assert_not_called()


def test_raw_batch():
    import json
    from pathlib import Path
    article = {"title":"Bahia cocoa", "content":"Salvador, Bahia last year",
               "dateline":"SALVADOR, Feb 26 -", "date":"1987-02-26T10:00:00",
               "id":"1","places":["el-salvador"],"authors":[]}
    mapping = json.loads((Path(__file__).resolve().parents[1] / "config/mappings.json").read_text())["properties"]
    with patch.object(dates, "get_nlp", return_value=blank_doc), \
            patch("src.extraction.geographic.extract_place_names", return_value=["Salvador","Bahia"]), \
            patch("src.indexing.embeddings.generate_embeddings", return_value=[[1.0]*384]):
        expressions = dates.extract_temporal_expressions(
            indexer.article_text(article), article["date"]
        )
        saved = [{"id": article["id"], "temporal_expressions": expressions}]
        batch = indexer.merge_temporal([article], indexer.build_temporal_lookup(saved))
        doc = indexer.prepare_batch(batch, None, mapping, Counter())[0]    
    assert doc["geopoint_source"] == "dateline"
    assert doc["temporal_expressions"][0]["value"] == "1986"
    assert doc["georeferences"][0]["country_code"] == "BR"
    assert doc["georeferences"][0]["geonameid"]
    assert len(doc["content_vector"]) == 384


def test_sdk_request():
    from elasticsearch import Elasticsearch
    from elastic_transport import ApiResponseMeta, NodeConfig, HttpHeaders, TransportApiResponse
    # Real 8.x client + scroll helper, intercepted at the HTTP transport boundary.
    es = Elasticsearch("http://localhost:9200")
    seen = []
    def handle(method, target, **kwargs):
        seen.append((method,target,kwargs.get("body")))
        hits = [{"_source":{"date":"1987-03-11"},"_score":0.40,"_id":"1"}] if len(seen) == 1 else []
        data = {"_scroll_id":"x","hits":{"hits":hits},"_shards":{"total":1,"successful":1,"failed":0}}
        meta = ApiResponseMeta(200, "1.1", HttpHeaders({"x-elastic-product":"Elasticsearch"}), 0.0,
                               NodeConfig("http","localhost",9200))
        return TransportApiResponse(meta,data)
    with patch.object(search,"get_es",return_value=es), patch.object(search,"generate_embedding",return_value=[1.]*384), \
            patch.object(es.transport,"perform_request",side_effect=handle):
        assert search.hybrid_search("oil")[0]["_score"] == 0.40
    assert seen[0][2]["track_scores"] and "script_score" in seen[0][2]["query"]
    assert seen[0][2]["_source"]["excludes"] == ["content_vector"]


def test_evidence(tmp_path):
    import json
    es = MagicMock()
    bucket = {"usa":1, "uk":2, "japan":3}
    raw = {"files":22, "documents":21578,"missing":{"title":737,"body":2535,"dateline":2535},
           "places":{k:{"documents":v} for k,v in bucket.items()}}
    counts = dict(documents=21578,date=21578,content_vector=21578,places=bucket)
    tokens = {"content":{"tokens":["shower","continu","throughout","week","bahia"]},
              "title.autocomplete":{"tokens":["coc","coco","cocoa"]}}
    def suggest(es,q,index):
        return [] if q=="co" else ["BAHIA COCOA REVIEW","OPEC oil prices"]
    def stats(query):
        days = [{"date":(check.date(1987,2,26)+check.timedelta(days=i)).isoformat(),
                 "count":21578 if i==10 else 0} for i in range(237)]
        return dict(total=21578, daily_total=21578,daily=days,cells=1,
                    original=[1]*10, normalized=[1]*10)
    def rank(query,config=None):
        return [dict(id=str(n+int(bool(query[1]))),rank=n+1,score=1/(n+1)) for n in range(10)]
    path = tmp_path/"out.json"
    with patch.object(check,"raw_summary",return_value=raw), patch.object(check,"totals",return_value=counts), \
            patch.object(check,"analyzers",return_value=tokens), patch.object(dates,"get_nlp",return_value=blank_doc), \
            patch("src.retrieval.autocomplete.autocomplete",side_effect=suggest), \
            patch.object(check,"reports",side_effect=stats), patch.object(check,"top",side_effect=rank):
        assert check.run(es,"reuters",path,training=True)
        assert "training_closer_3" in json.loads(path.read_text())
        with patch.object(check, "raw_summary", side_effect=FileNotFoundError()):
            assert not check.run(es,"reuters",path)
            assert "ERROR" in json.loads(path.read_text())["checks"]["raw"]
