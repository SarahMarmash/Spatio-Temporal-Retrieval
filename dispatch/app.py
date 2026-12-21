"""Dispatch • Run with: python -m streamlit run dispatch/app.py"""
from base64 import b64encode
from collections import Counter
from datetime import date, timedelta
from html import escape
from pathlib import Path

import altair as alt
import streamlit as st

from archive_data import API, SAMPLE, ServiceError, get_json, headline, lookup

st.set_page_config(page_title="Dispatch · Reuters archive", page_icon=":material/news:",
                   layout="wide", initial_sidebar_state="collapsed")
HERE = Path(__file__).parent
st.html(HERE / "style.css")
state = st.session_state
state.setdefault("saved", {})
state.setdefault("live", not SAMPLE)
state.setdefault("reading", False)
state.setdefault("run_query", bool(SAMPLE))
state.setdefault("limit", 10)
for name in ("keywords", "period", "location"):
    state.setdefault(name, "")


# Navigation and search actions
def use_source():
    state.reading = False
    state.run_query = not state.live
    state.articles, state.days, state.warnings = [], [], []
    state.current = ("", "", "", 10)
    state.page_number = 0
    state.sort = "Default"
    state.keywords = state.period = state.location = ""


def search_for(topic):
    state.keywords = topic
    state.period = state.location = ""
    state.run_query = True
    state.reading = False
    state.sort = "Default"


def show_list(reading):
    if not reading and state.reading:
        state.keywords, state.period, state.location, state.limit = state.current
    state.reading = reading
    state.page_number = 0
    state.sort = "Default"


def toggle_save(doc):
    key = (state.live, str(doc["id"]))
    if key in state.saved:
        del state.saved[key]
    else:
        state.saved[key] = doc


def header():
    with st.container(key="mast"):
        brand, links, tools = st.columns([1, 1.3, 1], vertical_alignment="center", wrap=False)
        brand.html('<div class="logo"><i></i>Dispatch</div>')
        with links.container(key="nav", horizontal=True, horizontal_alignment="center"):
            st.button("Explore", key="explore", icon=":material/explore:",
                      type="secondary" if state.reading else "primary",
                      on_click=show_list, args=(False,))
            n = sum(src == state.live for src, _ in state.saved)
            st.button(f"Saved ({n})", key="saved_btn", icon=":material/bookmark:",
                      type="primary" if state.reading else "secondary",
                      on_click=show_list, args=(True,))
        with tools.container(horizontal=True, horizontal_alignment="right"):
            label = "FastAPI" if state.live else "Sample data"
            with st.popover(label, icon=":material/database:", key="source"):
                st.toggle("Use FastAPI", key="live", disabled=not SAMPLE, on_change=use_source)
                if state.live:
                    st.caption(API)
                    if st.button("Test connection"):
                        try:
                            health = get_json("/health")
                            if health is True or (isinstance(health, dict) and
                                                  health.get("elasticsearch") == "connected"):
                                st.success("Elasticsearch connected.")
                            else:
                                st.warning("Check the Elasticsearch connection.")
                        except ServiceError as exc:
                            st.error(str(exc))
                else:
                    st.caption(f"Browsing {len(SAMPLE)} sample articles. Switch to FastAPI for hybrid search.")
    scope = "21,578 articles in the collection" if state.live else f"{len(SAMPLE)} articles in this sample"
    art = b64encode((HERE / "newsroom.webp").read_bytes()).decode()
    st.html(f"""
    <div class="mast-art"><div><div class="rule">REUTERS-21578</div>
    <h1>News Archive <em>1987</em></h1>
    <div class="subhead">26 Feb – 20 Oct 1987 <b>·</b> {scope}</div>
    </div><img src="data:image/webp;base64,{art}" alt=""></div>""")


def update_suggestions():
    """Keep suggestions separate from the last submitted search."""
    prefix = state.keywords.strip()
    state.title_options = []
    state.title_error = False
    if not state.live or not 3 <= len(prefix) <= 256:
        return
    try:
        titles = get_json("/autocomplete", prefix=prefix)
        if not isinstance(titles, list) or not all(isinstance(t, str) for t in titles):
            raise ServiceError("Invalid autocomplete response")
        state.title_options = list(dict.fromkeys(t for t in titles if t.strip()))[:10]
    except ServiceError:
        state.title_error = True


def choose_title(title):
    state.keywords = title
    state.title_options = []
    state.title_error = False


@st.fragment
def search_controls():
    # Live inputs need a container. Keep form submission in sample mode.
    bar = (st.container(key="search_bar", border=True) if state.live
           else st.form("search_bar", border=False))
    with bar:
        text, when, place, count, go = st.columns([3.15, 1.95, 1.85, 1.05, 1.25],
                                                  vertical_alignment="bottom")
        live_options = dict(live="350ms", on_change=update_suggestions) if state.live else {}
        text.text_input("Keywords", placeholder="Search titles and articles", key="keywords",
                        icon=":material/search:", autocomplete="off", **live_options)
        when.text_input("Published", placeholder="March 1987", key="period",
                        icon=":material/calendar_today:")
        place.text_input("Location", placeholder="City or country", key="location",
                         icon=":material/location_on:")
        count.number_input("Results", min_value=1, max_value=100, key="limit")
        submit = go.button if state.live else go.form_submit_button
        if submit("Search", type="primary", width="stretch",
                  icon=":material/arrow_forward:", icon_position="right"):
            state.run_query = True
            st.rerun()

        if state.live and state.get("title_error"):
            st.caption("Title suggestions are unavailable. You can still search.")
        if state.live and state.get("title_options"):
            height = "content" if len(state.title_options) <= 4 else 260
            with st.container(key="title_choices", gap="small", height=height, border=False):
                st.caption("Suggested titles")
                for i, title in enumerate(state.title_options):
                    st.button(title, key=f"suggestion_{i}", on_click=choose_title,
                              args=(title,), type="tertiary", icon=":material/north_west:")


def form():
    # A full rerun submits, navigates or changes source. Typing reruns only the fragment.
    state.title_options = []
    state.title_error = False
    search_controls()
    with st.container(key="quick", horizontal=True, vertical_alignment="center"):
        st.html('<span class="try">Try a topic</span>')
        for topic in ("Oil", "Trade", "Japan", "Dollar", "Wheat"):
            st.button(topic, key="try_" + topic, on_click=search_for, args=(topic,))
        st.button("Clear", key="clear_all", icon=":material/refresh:", on_click=search_for,
                  args=("",), type="tertiary")
    if state.run_query:
        state.run_query = False
        state.sort, state.page_number = "Default", 0
        state.current = (state.keywords.strip(), state.period.strip(),
                         state.location.strip(), int(state.limit))
        with st.spinner("Searching the archive…"):
            try:
                state.articles, state.days, state.warnings = lookup(state.live, *state.current)
            except ServiceError as exc:
                state.articles, state.days, state.warnings = [], [], [str(exc)]
    for warning in state.warnings:
        st.warning(warning)


# Article reader and saved items
def city(doc):
    return (doc.get("dateline") or "").split(",")[0].strip().title()


def metadata(doc):
    day = date.fromisoformat(doc["date"][:10]).strftime("%d %b %Y") if doc.get("date") else ""
    fields = [day, city(doc)]
    if doc.get("score") is not None:
        fields.append(f"Score {doc['score']:.3f}")
    topic = (doc.get("topics") or [""])[0]
    lead = f'<b>{escape(topic)}</b><span class="sep">/</span>' if topic else ""
    return lead + '<span class="sep">/</span>'.join(escape(f) for f in fields if f)


@st.dialog("Article reader", width="large")
def read(doc):
    st.html(f'<div class="kicker">{metadata(doc)}</div>'
            f'<h2 class="storytitle">{escape(doc.get("title") or "Untitled article")}</h2>')
    st.html('<div class="bodytext">' + escape(doc.get("content") or
            "This wire item contains a headline only.") + '</div>')
    st.divider()
    st.text(f"Reuters  ·  Document {doc['id']}")
    for name, key in [("Topics", "topics"), ("Places", "places")]:
        if doc.get(key):
            st.text(name + "  ·  " + ", ".join(doc[key]))
    if doc.get("temporal_expressions"):
        with st.expander("Dates mentioned in this story"):
            rows = []
            for item in doc["temporal_expressions"]:
                value = item.get("value") or " – ".join(str(item.get(k, "")) for k in ("start_date", "end_date"))
                rows.append({"Mention": item.get("text", ""), "Date or range": str(value)})
            st.dataframe(rows, hide_index=True, width="stretch")
    text = "\n\n".join(str(doc.get(k) or "") for k in ("title", "date", "dateline", "content"))
    st.download_button("Download article", text, file_name=f"article-{doc['id']}.txt",
                       icon=":material/download:", on_click="ignore")


def stories(articles):
    label = "Reading list" if state.reading else "Search results" if state.live or any(state.current[:3]) else "Featured articles"
    title, order = st.columns([2.4, 1], vertical_alignment="center", wrap=False)
    title.html(f'<h2 class="section">{label} <small>{len(articles)}</small></h2>')
    sort = order.selectbox("Sort displayed articles", ["Default", "Newest first", "Oldest first"],
                           label_visibility="collapsed", key="sort",
                           format_func=lambda v: ("Sort by" if v == "Default" else v),
                           on_change=lambda: state.update(page_number=0))
    if not articles:
        if state.reading:
            st.info("Bookmark an article to keep it here during this session.")
        elif state.live and not any(state.current[:3]):
            st.info("Enter a topic or publication date to search the live index.")
        elif not state.warnings:
            st.info("No matches. Try a broader search or clear the filters.")
        return

    if sort != "Default":
        articles = sorted(articles, key=lambda a: a.get("date") or "", reverse=sort == "Newest first")
    page_size = 5
    state.page_number = min(state.page_number, (len(articles) - 1) // page_size)
    start = state.page_number * page_size
    for doc in articles[start:start + page_size]:
        with st.container(key="item_" + str(doc["id"])):
            line, flag = st.columns([18, 1], vertical_alignment="center", wrap=False)
            line.html(f'<div class="kicker">{metadata(doc)}</div>')
            saved = (state.live, str(doc["id"])) in state.saved
            flag.button("", key="mark_" + str(doc["id"]), type="tertiary",
                        icon=":material/bookmark_added:" if saved else ":material/bookmark_add:",
                        help="Remove from saved" if saved else "Save article",
                        on_click=toggle_save, args=(doc,))
            st.html(f'<h3 class="storytitle">{escape(headline(doc))}</h3>')
            if doc.get("content"):
                st.html(f'<div class="excerpt">{escape(doc["content"][:500])}</div>')
            if st.button("Read article", icon=":material/arrow_forward:", icon_position="right",
                         type="tertiary", key="open_" + str(doc["id"])):
                read(doc)
    if len(articles) > page_size:
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="center"):
            st.button("Previous", disabled=not start, on_click=turn_page, args=(-1,))
            st.caption(f"{state.page_number + 1} / {(len(articles) - 1) // page_size + 1}")
            st.button("Next", disabled=start + page_size >= len(articles), on_click=turn_page, args=(1,))


def turn_page(step):
    state.page_number += step


# Timeline source is independent of the top-k list.
def timeline(days):
    with st.container(key="chartbox"):
        st.html('<h2 class="section">Coverage over time</h2>')
        if not days:
            st.caption("Run a search to load publication counts.")
            return
        period = st.segmented_control("Group dates", ["Daily", "Weekly", "Monthly"],
                                      default="Daily", required=True,
                                      label_visibility="collapsed", width="stretch")
        grouped = Counter()
        for item in days:
            day = date.fromisoformat(item["date"])
            if period == "Weekly":
                day -= timedelta(days=day.weekday())
            if period == "Monthly":
                day = day.replace(day=1)
            grouped[day.isoformat()] += item["count"]
        date_fmt = "%b %Y" if period == "Monthly" else "%d %b %Y"
        values = [{"Day": k, "Label": date.fromisoformat(k).strftime(date_fmt), "Articles": v}
                  for k, v in sorted(grouped.items())]
        x_axis = alt.Axis(format="%b", tickCount="month", labelColor="#686660",
                          labelPadding=8, ticks=False, domain=False, grid=False)
        y_axis = alt.Axis(format=",d", tickMinStep=1, tickCount=4, labelColor="#686660", labelPadding=6,
                          ticks=False, domain=False, gridColor="#e6e1d9", gridDash=[3, 3])
        series = alt.Chart(alt.Data(values=values)).encode(
            x=alt.X("Day:T", title=None, axis=x_axis, scale=alt.Scale(type="utc")),
            y=alt.Y("Articles:Q", title=None, axis=y_axis),
            tooltip=[alt.Tooltip("Label:N", title={"Daily":"Date", "Weekly":"Week of",
                         "Monthly":"Month"}[period]),
                     "Articles:Q"])
        size = {"Weekly": 6, "Daily": 2, "Monthly": 18}[period]
        chart = series.mark_bar(color="#dd4e28", size=size, cornerRadiusTopLeft=2,
                                cornerRadiusTopRight=2).properties(height=140)
        st.altair_chart(chart.configure(background="transparent").configure_view(stroke=None), theme=None, width="stretch",
                         key="publications", alt="Number of matching articles over time")
        total = sum(grouped.values())
        peak = max(days, key=lambda d: d["count"])
        best = date.fromisoformat(peak["date"]).strftime("%d %b") if total else "—"
        st.html(f'<div class="stats"><div>Matching articles<strong>{total:,}</strong></div>'
                f'<div>Peak day<strong>{best}</strong></div></div>')
        if state.live:
            st.caption("Counts use publication filters. Ranked search uses weighted scores.")
        csv = "date,count\n" + "".join(f"{d['date']},{d['count']}\n" for d in days)
        st.download_button("Download daily counts", csv, "timeline.csv", "text/csv",
                           icon=":material/download:", on_click="ignore", type="tertiary")


@st.cache_data(ttl=60, max_entries=16, show_spinner=False)
def fetch_geography(api, text, when, place):
    # Cache per backend and filter set. The search result limit never applies.
    return get_json("/analytics/geographic", text_query=text, temporal_query=when,
                    spatial_query=place)


def geography_map(rows, tiles):
    import folium
    from folium.plugins import HeatMap

    world = folium.Map(location=[25, 0], zoom_start=1, tiles="OpenStreetMap",
                       control_scale=True, prefer_canvas=True)
    if tiles:
        peak = max(t["count"] for t in tiles)
        points = [[t["location"]["lat"], t["location"]["lon"],
                   (t["count"] / peak) ** 0.5] for t in tiles]
        heat = folium.FeatureGroup(name="Article density", show=False).add_to(world)
        HeatMap(points, radius=24, blur=17, min_opacity=0.25, max_zoom=3,
                gradient={0.25: "#fdd9a4", 0.55: "#ed814d", 1: "#b43112"}).add_to(heat)

    markers = folium.FeatureGroup(name="Top places").add_to(world)
    bounds = []
    for number, row in enumerate(rows, 1):
        point = row["location"]
        if not point:
            continue
        loc = [float(point["lat"]), float(point["lon"])]
        bounds.append(loc)
        # Avoid passing arbitrary article text into Leaflet's HTML templates.
        place = "".join(c for c in row["place"] if c.isalnum() or c in " .,()-’'")
        title = f"{number}. {place} · {int(row['count']):,} articles"
        color = "#d34b23" if number <= 3 else "#24473f"
        folium.CircleMarker(loc, radius=6 + 10 * (row["count"] / rows[0]["count"])**0.5,
                            color="#ffffff", weight=2, fill=True, fill_color=color,
                            fill_opacity=0.88, tooltip=title,
                            popup=folium.Popup(title, min_width=170, max_width=280)).add_to(markers)
    if bounds:
        world.fit_bounds(bounds, padding=(26, 26), max_zoom=5)
    folium.LayerControl(collapsed=False).add_to(world)
    st.iframe(world.get_root().render(), height=415, alt="Top places by article count")


@st.dialog("Geographic coverage", width="large")
def geographic_report():
    filters = tuple(state.current[:3])
    if any(filters):
        scope = st.radio("Articles", ["Entire archive", "Current filters"],
                         horizontal=True, key="geo_scope")
        if scope == "Current filters":
            st.caption(" · ".join(item for item in filters if item))
        else:
            filters = ("", "", "")
    try:
        with st.spinner("Counting places across articles…"):
            report = fetch_geography(API, *filters)
    except ServiceError as exc:
        st.error(str(exc))
        return
    if not report["total"]:
        st.info("No articles match these filters.")
        return

    total, covered = report["total"], report["with_references"]
    noun = "article" if total == 1 else "articles"
    st.caption(f"{total:,} {noun} · {covered:,} with identified places · "
               "Each article counts once per place. All matching articles are included.")
    if covered:
        view = st.segmented_control("Place names", ["Grouped places", "Original text"],
                                    default="Original text", required=True,
                                    label_visibility="collapsed", key="geo_names")
        original = view == "Original text"
        rows = report["original" if original else "normalized"]
        chart, table = st.columns([1.55, 1.1])
        with chart:
            try:
                geography_map(rows, report["tiles"])
            except ImportError:
                st.info("Install Folium in the Streamlit environment to display the map.")
        with table:
            st.dataframe([{"#": n, "Place": row["place"], "Articles": row["count"]}
                          for n, row in enumerate(rows, 1)], width="stretch", hide_index=True,
                         height="content", column_config={"#": st.column_config.NumberColumn(width=38),
                                                           "Articles": st.column_config.NumberColumn(width=75)})
        if original:
            st.caption("Exact spellings are counted separately. Markers can overlap.")
        else:
            st.caption("Grouped by name, country, type and city ID. Click a circle for its count.")
        st.caption("Density covers all references, with one count per article per map cell. "
                   "Some coordinates represent whole countries or states.")
    else:
        st.info("These articles have no geocoded references.")

    st.markdown("**Country comparison**")
    st.dataframe([{"Country": row["country"], "Reuters PLACES": row["reuters"],
                   "Country name": row["direct"], "Any place in country": row["any_place"]}
                  for row in report["comparison"]], hide_index=True, width="stretch")
    st.caption("Reuters labels come from the archive. The last column also includes cities and states. "
               "Estimated locations include data from GeoNames (CC BY 4.0).")


def places(articles):
    counts = Counter(city(doc) for doc in articles if city(doc))
    if counts:
        with st.container(key="placesbox"):
            st.html('<h2 class="section">Reporting cities</h2>')
            st.caption("Datelines in the displayed selection")
            for place, n in counts.most_common(5):
                st.html(f'<div class="place">{escape(place)}<b>{n}</b></div>'
                        f'<div class="rail"><div style="width:{n / len(articles):.2%}"></div></div>')


if "current" not in state and not SAMPLE:
    use_source()
header()
if not state.reading:
    form()
    selection = state.articles
else:
    selection = [doc for (live, _), doc in reversed(state.saved.items()) if live == state.live]
    st.caption("Saved for this session · " + ("FastAPI" if state.live else "Sample data"))

with st.container(key="layout"):
    left, right = st.columns([1.85, 1], gap="large")
    with left:
        stories(selection)
    with right:
        if not state.reading:
            if state.live and st.button("Explore geographic coverage", key="archive_map",
                                        icon=":material/public:", width="stretch"):
                geographic_report()
            timeline(state.days)
        places(selection)
