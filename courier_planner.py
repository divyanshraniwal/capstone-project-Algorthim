"""
Intelligent Courier Planner (prototype)
Pipeline:  SORT -> KNAPSACK DP (trip selection) -> DIJKSTRA (road graph)
           -> HELD-KARP DP (exact route) | MST 2-approx + 2-opt (large trips)
           -> LIFO packing order.   FFD bin packing gives an approximate lower-bound check.
Usage: python courier_planner.py [--nodes 30] [--parcels 24] [--cap 50] [--seed 7]
"""
import argparse, heapq, math, random
from dataclasses import dataclass

@dataclass
class Parcel:
    pid: int; dest: int; weight: int; priority: int   # priority 1 (low) .. 5 (urgent)

# ---------------------------------------------------------------- graph
def build_city(n, rng):
    pts = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n)]
    d = lambda a, b: math.dist(pts[a], pts[b])
    g = {i: {} for i in range(n)}
    for i in range(n):                                   # k-nearest roads
        for j in sorted(range(n), key=lambda j: d(i, j))[1:4]:
            g[i][j] = g[j][i] = d(i, j)
    order = list(range(n)); rng.shuffle(order)           # guarantee connectivity
    for a, b in zip(order, order[1:]):
        if b not in g[a] and d(a, b) < 45: g[a][b] = g[b][a] = d(a, b)
    comp = connected_components(g)
    while len(comp) > 1:                                 # bridge remaining components
        a, b = min(((x, y) for x in comp[0] for y in comp[1]), key=lambda p: d(*p))
        g[a][b] = g[b][a] = d(a, b); comp = connected_components(g)
    return pts, g

def connected_components(g):
    seen, comps = set(), []
    for s in g:
        if s in seen: continue
        stack, c = [s], []
        seen.add(s)
        while stack:
            u = stack.pop(); c.append(u)
            for v in g[u]:
                if v not in seen: seen.add(v); stack.append(v)
        comps.append(c)
    return comps

def dijkstra(g, src):
    dist, prev, pq = {src: 0.0}, {}, [(0.0, src)]
    while pq:
        du, u = heapq.heappop(pq)
        if du > dist[u]: continue
        for v, w in g[u].items():
            if du + w < dist.get(v, 1e18):
                dist[v], prev[v] = du + w, u
                heapq.heappush(pq, (dist[v], v))
    return dist, prev

def road_path(prev, s, t):
    p = [t]
    while p[-1] != s: p.append(prev[p[-1]])
    return p[::-1]

# ---------------------------------------------------------------- packing
def knapsack(parcels, cap):
    """0/1 knapsack DP. Value favours urgency, with a small bonus for filling the van."""
    val = [p.priority * 10 + p.weight for p in parcels]
    n = len(parcels)
    dp = [[0] * (cap + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w = parcels[i - 1].weight
        for c in range(cap + 1):
            dp[i][c] = dp[i - 1][c]
            if w <= c: dp[i][c] = max(dp[i][c], dp[i - 1][c - w] + val[i - 1])
    chosen, c = [], cap
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]: chosen.append(parcels[i - 1]); c -= parcels[i - 1].weight
    return chosen

def ffd_bins(weights, cap):
    """First-Fit Decreasing: <= 11/9 OPT + 6/9 bins (approximation)."""
    bins = []
    for w in sorted(weights, reverse=True):              # sorting
        for b in bins:
            if sum(b) + w <= cap: b.append(w); break
        else: bins.append([w])
    return len(bins)

# ---------------------------------------------------------------- routing
def held_karp(D):
    """Exact TSP over matrix D (index 0 = depot). O(n^2 2^n)."""
    n = len(D)
    if n <= 2: return list(range(n)), 2 * D[0][-1] if n == 2 else 0.0
    INF = float("inf"); full = 1 << (n - 1)
    dp = [[INF] * (n - 1) for _ in range(full)]; par = [[-1] * (n - 1) for _ in range(full)]
    for j in range(n - 1): dp[1 << j][j] = D[0][j + 1]
    for m in range(1, full):
        for j in range(n - 1):
            if not m >> j & 1 or dp[m][j] == INF: continue
            for k in range(n - 1):
                if m >> k & 1: continue
                nm, c = m | 1 << k, dp[m][j] + D[j + 1][k + 1]
                if c < dp[nm][k]: dp[nm][k], par[nm][k] = c, j
    j = min(range(n - 1), key=lambda j: dp[full - 1][j] + D[j + 1][0])
    best, m, order = dp[full - 1][j] + D[j + 1][0], full - 1, []
    while j != -1: order.append(j + 1); m, j = m ^ (1 << j), par[m][j]
    return [0] + order[::-1], best

def tour_cost(t, D): return sum(D[t[i]][t[(i + 1) % len(t)]] for i in range(len(t)))

def mst_two_approx(D):
    """Prim MST + preorder walk: tour <= 2 * OPT when D satisfies triangle inequality."""
    n, inT, key, par = len(D), [False] * len(D), [1e18] * len(D), [-1] * len(D)
    key[0] = 0; kids = {i: [] for i in range(n)}
    for _ in range(n):
        u = min((i for i in range(n) if not inT[i]), key=lambda i: key[i]); inT[u] = True
        if par[u] >= 0: kids[par[u]].append(u)
        for v in range(n):
            if not inT[v] and D[u][v] < key[v]: key[v], par[v] = D[u][v], u
    out, st = [], [0]
    while st: u = st.pop(); out.append(u); st.extend(reversed(kids[u]))
    return out

def two_opt(t, D):
    improved = True
    while improved:
        improved = False
        for i in range(1, len(t) - 1):
            for j in range(i + 1, len(t)):
                a, b, c, d = t[i - 1], t[i], t[j], t[(j + 1) % len(t)]
                if D[a][c] + D[b][d] < D[a][b] + D[c][d] - 1e-9:
                    t[i:j + 1] = reversed(t[i:j + 1]); improved = True
    return t

# ---------------------------------------------------------------- planner
def plan(g, depot, parcels, cap, exact_limit=12):
    remaining = sorted(parcels, key=lambda p: (-p.priority, -p.weight))   # sorting
    trips, trip_no = [], 0
    apsp = {}
    while remaining:
        if any(p.weight > cap for p in remaining[:1]) and all(p.weight > cap for p in remaining):
            raise ValueError("parcel heavier than van capacity")
        batch = knapsack([p for p in remaining if p.weight <= cap], cap)  # DP
        ids = {p.pid for p in batch}; remaining = [p for p in remaining if p.pid not in ids]
        stops = [depot] + sorted({p.dest for p in batch if p.dest != depot})
        for s in stops:
            if s not in apsp: apsp[s] = dijkstra(g, s)                    # graph alg.
        D = [[apsp[a][0][b] for b in stops] for a in stops]
        approx = two_opt(mst_two_approx(D), D); approx_cost = tour_cost(approx, D)
        if len(stops) <= exact_limit: order, cost = held_karp(D); method = "Held-Karp (exact)"
        else: order, cost, method = approx, approx_cost, "MST 2-approx + 2-opt"
        trip_no += 1
        seq = [stops[i] for i in order] + [depot]
        full = [seq[0]]
        for a, b in zip(seq, seq[1:]): full += road_path(apsp[a][1], a, b)[1:]
        visit = {s: i for i, s in enumerate(seq[:-1])}
        load = sorted(batch, key=lambda p: -visit.get(p.dest, 0))         # LIFO loading
        trips.append(dict(n=trip_no, stops=seq, road=full, cost=cost, approx_cost=approx_cost,
                          method=method, load=load, weight=sum(p.weight for p in batch)))
    return trips

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=30); ap.add_argument("--parcels", type=int, default=24)
    ap.add_argument("--cap", type=int, default=50); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(); rng = random.Random(a.seed)
    pts, g = build_city(a.nodes, rng)
    parcels = [Parcel(i + 1, rng.randrange(1, a.nodes), rng.randint(2, 18), rng.randint(1, 5))
               for i in range(a.parcels)]
    trips = plan(g, 0, parcels, a.cap)
    tw = sum(p.weight for p in parcels)
    print(f"{len(parcels)} parcels, total weight {tw}, van capacity {a.cap}")
    print(f"Plan: {len(trips)} trips | FFD bin-packing estimate: {ffd_bins([p.weight for p in parcels], a.cap)} "
          f"| volume lower bound: {math.ceil(tw / a.cap)}\n")
    for t in trips:
        print(f"=== Trip {t['n']}: load {t['weight']}/{a.cap}  distance {t['cost']:.1f}  [{t['method']}]")
        if t["method"].startswith("Held"):
            print(f"    heuristic would give {t['approx_cost']:.1f} (ratio {t['approx_cost']/max(t['cost'],1e-9):.3f}, bound 2.0)")
        print("    stop order :", " -> ".join(map(str, t["stops"])))
        print("    road path  :", " > ".join(map(str, t["road"])))
        print("    load order (load first -> last; last loaded = first delivered):")
        for p in t["load"]:
            print(f"      parcel #{p.pid:<3} w={p.weight:<3} prio={p.priority} -> node {p.dest}")
        print()
if __name__ == "__main__":
    main()
