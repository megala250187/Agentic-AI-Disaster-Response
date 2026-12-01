"""Road accessibility & alternate route analysis using OSMnx + NetworkX."""

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

import networkx as nx
import osmnx as ox
from shapely.geometry import LineString, Point, Polygon

from app.domain.dispatch import RouteSegmentSummary
from app.gis.crs import metric_distance_m
from app.gis.spatial_ops import CHENNAI_SAMPLE_FLOOD_ZONES, FloodZone


@dataclass(frozen=True)
class RouteAnalysisResult:
    """Computed emergency route with flood-avoidance diagnostics."""

    route: RouteSegmentSummary
    accessible: bool
    graph_source: str
    advisory: str


# Realistic Chennai arterial road junctions (lat, lon) used for offline fallback graph
_CHENNAI_JUNCTIONS: dict[str, tuple[float, float]] = {
    "guindy": (13.0067, 80.2206),
    "velachery": (12.9801, 80.2184),
    "tidel_park": (12.9896, 80.2485),
    "adyar_signal": (13.0012, 80.2565),
    "kotturpuram": (13.0124, 80.2428),
    "saidapet": (13.0213, 80.2231),
    "tnagar_south": (13.0345, 80.2337),
    "tnagar_north": (13.0418, 80.2341),
    "nandanam": (13.0319, 80.2409),
    "alwarpet": (13.0335, 80.2528),
    "mylapore": (13.0368, 80.2676),
    "royapettah": (13.0545, 80.2640),
    "egmore": (13.0732, 80.2609),
    "central": (13.0827, 80.2707),
    "nungambakkam": (13.0569, 80.2425),
    "kodambakkam": (13.0521, 80.2255),
    "ashok_pillar": (13.0369, 80.2121),
    "ekkattuthangal": (13.0221, 80.2055),
}

_CHENNAI_EDGES: tuple[tuple[str, str, str], ...] = (
    ("velachery", "guindy", "Velachery Main Rd"),
    ("velachery", "tidel_park", "Taramani Link Rd"),
    ("tidel_park", "adyar_signal", "Rajiv Gandhi Salai / LB Rd"),
    ("adyar_signal", "kotturpuram", "Sardar Patel Rd"),
    ("kotturpuram", "guindy", "Gandhi Mandapam Rd"),
    ("kotturpuram", "alwarpet", "Turnbulls / Boat Club Rd"),
    ("guindy", "saidapet", "Anna Salai South"),
    ("guindy", "ekkattuthangal", "Jawaharlal Nehru Salai"),
    ("ekkattuthangal", "ashok_pillar", "100 Feet Rd"),
    ("ashok_pillar", "kodambakkam", "Arcot Rd"),
    ("kodambakkam", "nungambakkam", "Valluvar Kottam High Rd"),
    ("saidapet", "nandanam", "Anna Salai Mid"),
    ("saidapet", "tnagar_south", "South Usman Rd"),
    ("tnagar_south", "tnagar_north", "North Usman Rd"),
    ("tnagar_south", "nandanam", "Venkatanarayana Rd"),
    ("tnagar_north", "kodambakkam", "Bazullah Rd"),
    ("tnagar_north", "nungambakkam", "Nungambakkam High Rd"),
    ("nandanam", "alwarpet", "Chamiers Rd"),
    ("alwarpet", "mylapore", "Luz Church Rd"),
    ("alwarpet", "royapettah", "TTK Rd"),
    ("mylapore", "adyar_signal", "Santhome / Greenways Rd"),
    ("mylapore", "royapettah", "Dr Radhakrishnan Salai"),
    ("royapettah", "central", "Anna Salai North"),
    ("nungambakkam", "egmore", "Pantheon Rd"),
    ("egmore", "central", "EVR Periyar Salai"),
    ("egmore", "royapettah", "Whites Rd"),
)


def build_chennai_arterial_fallback_graph() -> nx.MultiDiGraph:
    """Create a real-coordinate Chennai arterial road graph for offline routing."""
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    for idx, (node_key, (lat, lon)) in enumerate(_CHENNAI_JUNCTIONS.items(), start=1):
        graph.add_node(idx, y=lat, x=lon, name=node_key)

    name_to_id = {data["name"]: nid for nid, data in graph.nodes(data=True)}
    for src_name, dst_name, road_name in _CHENNAI_EDGES:
        u = name_to_id[src_name]
        v = name_to_id[dst_name]
        u_data, v_data = graph.nodes[u], graph.nodes[v]
        length_m = round(metric_distance_m(u_data["y"], u_data["x"], v_data["y"], v_data["x"]), 1)
        graph.add_edge(u, v, length=length_m, name=road_name)
        graph.add_edge(v, u, length=length_m, name=road_name)
    return graph


class ChennaiRoadNetwork:
    """Loads cached OSMnx road graph when available, else uses arterial fallback."""

    def __init__(self, *, cache_path: str = "data/osm_cache/chennai_flood_graph.graphml") -> None:
        self._cache_path = Path(cache_path)
        self._graph: nx.MultiDiGraph | None = None
        self._graph_source: str = "uninitialized"

    def ensure_loaded(self) -> tuple[nx.MultiDiGraph, str]:
        """Load cached OSMnx GraphML if present, otherwise initialize Chennai arterial graph."""
        if self._graph is not None:
            return self._graph, self._graph_source

        if self._cache_path.exists():
            try:
                self._graph = ox.load_graphml(self._cache_path)
                self._graph_source = "osmnx_cached_graphml"
                return self._graph, self._graph_source
            except Exception as exc:
                logger.warning("Failed to load cached OSMnx graph (%s); using fallback", exc)

        self._graph = build_chennai_arterial_fallback_graph()
        self._graph_source = "chennai_arterial_networkx_fallback"
        return self._graph, self._graph_source

    def _nearest_node(self, graph: nx.MultiDiGraph, lat: float, lon: float) -> int:
        best_node = -1
        best_dist = float("inf")
        for nid, data in graph.nodes(data=True):
            d = metric_distance_m(lat, lon, float(data["y"]), float(data["x"]))
            if d < best_dist:
                best_dist = d
                best_node = int(nid)
        return best_node

    def compute_safe_route(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        *,
        flood_zones: list[FloodZone] | None = None,
        blocked_coords: list[tuple[float, float]] | None = None,
    ) -> RouteAnalysisResult:
        """Compute shortest accessible route avoiding flood polygons and blocked road points."""
        graph, source_label = self.ensure_loaded()
        zones = flood_zones if flood_zones is not None else CHENNAI_SAMPLE_FLOOD_ZONES
        flood_polys = [Polygon(z.coordinates) for z in zones]
        block_pts = [Point(lon, lat).buffer(0.0006) for lat, lon in (blocked_coords or [])]

        origin_node = self._nearest_node(graph, origin_lat, origin_lon)
        dest_node = self._nearest_node(graph, dest_lat, dest_lon)

        safe_graph = graph.copy()
        blocked_edges = 0
        for u, v, k, data in list(safe_graph.edges(keys=True, data=True)):
            u_data = safe_graph.nodes[u]
            v_data = safe_graph.nodes[v]
            geom = data.get("geometry")
            if geom is None:
                geom = LineString(
                    [
                        (float(u_data["x"]), float(u_data["y"])),
                        (float(v_data["x"]), float(v_data["y"])),
                    ]
                )

            if any(poly.intersects(geom) for poly in flood_polys) or any(
                bpt.intersects(geom) for bpt in block_pts
            ):
                safe_graph.remove_edge(u, v, key=k)
                blocked_edges += 1

        # Compute unblocked path first; if isolated by flood zones, fall back to penalized path
        try:
            path_nodes = nx.shortest_path(safe_graph, origin_node, dest_node, weight="length")
            accessible = True
            active_graph = safe_graph
            advisory = (
                f"Accessible dry arterial route found avoiding {blocked_edges} flooded/blocked "
                "directed road segment(s)."
            )
        except nx.NetworkXNoPath:
            penalized_graph = graph.copy()
            for u, v, k, data in penalized_graph.edges(keys=True, data=True):
                u_data, v_data = penalized_graph.nodes[u], penalized_graph.nodes[v]
                geom = data.get("geometry") or LineString(
                    [
                        (float(u_data["x"]), float(u_data["y"])),
                        (float(v_data["x"]), float(v_data["y"])),
                    ]
                )
                base_len = float(data.get("length", 500.0))
                if any(poly.intersects(geom) for poly in flood_polys):
                    penalized_graph[u][v][k]["length"] = base_len * 20.0
            path_nodes = nx.shortest_path(penalized_graph, origin_node, dest_node, weight="length")
            accessible = False
            active_graph = graph
            advisory = (
                "Target lies inside or isolated by flooded segments; "
                "boat/high-clearance deployment required for final approach."
            )

        coords: list[list[float]] = [[origin_lon, origin_lat]]
        total_dist_m = 0.0
        for idx, nid in enumerate(path_nodes):
            ndata = active_graph.nodes[nid]
            coords.append([round(float(ndata["x"]), 6), round(float(ndata["y"]), 6)])
            if idx + 1 < len(path_nodes):
                nxt = path_nodes[idx + 1]
                edge_dict = active_graph.get_edge_data(nid, nxt) or {}
                first_edge = next(iter(edge_dict.values()), {})
                total_dist_m += float(
                    first_edge.get(
                        "length",
                        metric_distance_m(
                            float(ndata["y"]),
                            float(ndata["x"]),
                            float(active_graph.nodes[nxt]["y"]),
                            float(active_graph.nodes[nxt]["x"]),
                        ),
                    )
                )
        coords.append([dest_lon, dest_lat])

        # Average flood-response speed ~22 km/h (~6.1 m/s)
        duration_s = round(total_dist_m / 6.1, 1)
        return RouteAnalysisResult(
            route=RouteSegmentSummary(
                distance_m=round(total_dist_m, 1),
                duration_s=duration_s,
                blocked_edges_avoided=blocked_edges,
                geojson_coords=coords,
            ),
            accessible=accessible,
            graph_source=source_label,
            advisory=advisory,
        )
