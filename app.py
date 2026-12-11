import streamlit as st

import heapq
import pandas as pd
import plotly.graph_objects as go

CITIES = {
    "Serang": (-6.12, 106.15), "Jakarta": (-6.21, 106.85), "Bogor": (-6.60, 106.80),
    "Bandung": (-6.92, 107.61), "Cirebon": (-6.71, 108.56), "Tasikmalaya": (-7.33, 108.22),
    "Tegal": (-6.87, 109.14), "Purwokerto": (-7.43, 109.25), "Pekalongan": (-6.89, 109.68),
    "Semarang": (-6.97, 110.42), "Yogyakarta": (-7.80, 110.36), "Surakarta": (-7.57, 110.82),
    "Madiun": (-7.63, 111.52), "Kediri": (-7.82, 112.01), "Surabaya": (-7.25, 112.75),
    "Malang": (-7.98, 112.63), "Probolinggo": (-7.75, 113.22), "Jember": (-8.17, 113.70),
    "Banyuwangi": (-8.22, 114.37),
}

ROADS = [
    ("Serang", "Jakarta", 85), ("Jakarta", "Bogor", 60), ("Jakarta", "Bandung", 150),
    ("Bogor", "Bandung", 120), ("Jakarta", "Cirebon", 250), ("Bandung", "Cirebon", 130),
    ("Bandung", "Tasikmalaya", 110), ("Cirebon", "Tegal", 60), ("Tegal", "Pekalongan", 70),
    ("Pekalongan", "Semarang", 95), ("Tegal", "Purwokerto", 85), ("Cirebon", "Purwokerto", 150),
    ("Tasikmalaya", "Purwokerto", 130), ("Purwokerto", "Yogyakarta", 190),
    ("Semarang", "Yogyakarta", 115), ("Semarang", "Surakarta", 100),
    ("Surakarta", "Yogyakarta", 65), ("Surakarta", "Madiun", 100), ("Madiun", "Kediri", 80),
    ("Madiun", "Surabaya", 170), ("Kediri", "Surabaya", 120), ("Kediri", "Malang", 105),
    ("Malang", "Surabaya", 95), ("Surabaya", "Probolinggo", 100), ("Malang", "Probolinggo", 90),
    ("Probolinggo", "Jember", 100), ("Jember", "Banyuwangi", 100),
]

def build_graph(roads):
    graph = {city: [] for city in CITIES}
    for a, b, km in roads:
        graph[a].append((b, km))
        graph[b].append((a, km))
    return graph

def dijkstra(graph, start, goal):
    dist = {city: float("inf") for city in graph}
    prev = {}
    dist[start] = 0
    heap = [(0, start)]
    visited = set()

    while heap:
        d, city = heapq.heappop(heap)
        if city in visited:
            continue
        visited.add(city)
        if city == goal:
            break
        for neighbour, km in graph[city]:
            if d + km < dist[neighbour]:
                dist[neighbour] = d + km
                prev[neighbour] = city
                heapq.heappush(heap, (dist[neighbour], neighbour))

    if dist[goal] == float("inf"):
        return None, []

    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return dist[goal], path[::-1]

def route_finder_menu():
    st.header("Java Route Finder")
    graph = build_graph(ROADS)
    cities = sorted(CITIES)

    col1, col2 = st.columns(2)
    start = col1.selectbox("Start city", cities, index=cities.index("Jakarta"))
    goal = col2.selectbox("Destination city", cities, index=cities.index("Surabaya"))

    if start == goal:
        st.info("Choose two different cities.")
        return

    total, path = dijkstra(graph, start, goal)
    if total is None:
        st.error("No route found.")
        return

    st.success(f"Shortest distance: {total} km")
    st.write("Route: " + " → ".join(path))

    fig = go.Figure()
    for a, b, km in ROADS:
        fig.add_trace(go.Scattermap(
            lat=[CITIES[a][0], CITIES[b][0]], lon=[CITIES[a][1], CITIES[b][1]],
            mode="lines", line=dict(width=2, color="#9AA3AB"),
            hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scattermap(
        lat=[CITIES[c][0] for c in path], lon=[CITIES[c][1] for c in path],
        mode="lines", line=dict(width=6, color="#D1495B"), name="Shortest route"))
    fig.add_trace(go.Scattermap(
        lat=[v[0] for v in CITIES.values()], lon=[v[1] for v in CITIES.values()],
        mode="markers+text", text=list(CITIES), textposition="top right",
        marker=dict(size=9, color="#1F6F8B"), name="Cities", hoverinfo="text"))
    fig.update_layout(
        map=dict(style="open-street-map", center=dict(lat=-7.4, lon=110.2), zoom=5.6),
        height=560, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch")

    legs = []
    for a, b in zip(path[:-1], path[1:]):
        km = next(w for n, w in graph[a] if n == b)
        legs.append({"From": a, "To": b, "Distance (km)": km})
    st.dataframe(pd.DataFrame(legs), hide_index=True)


route_finder_menu()
