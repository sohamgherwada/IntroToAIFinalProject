import networkx as nx


def make_network(rng, cfg, offset=0):
    g = nx.Graph()
    nr, ns, nw = cfg["n_routers"], cfg["n_servers"], cfg["n_workstations"]
    db = offset
    routers = list(range(offset + 1, offset + 1 + nr))
    servers = list(range(offset + 1 + nr, offset + 1 + nr + ns))
    workstations = list(range(offset + 1 + nr + ns, offset + 1 + nr + ns + nw))

    g.add_node(db, kind="database")
    for n in routers: g.add_node(n, kind="router")
    for n in servers: g.add_node(n, kind="server")
    for n in workstations: g.add_node(n, kind="workstation")

    for i, a in enumerate(routers):
        for b in routers[i + 1:]:
            g.add_edge(a, b, temp=False, bridge=False)
    for s in servers:
        for r in rng.sample(routers, rng.choice([1, 2])):
            g.add_edge(s, r, temp=False, bridge=False)
    for s in rng.sample(servers, 2):
        g.add_edge(s, db, temp=False, bridge=False)
    for w in workstations:
        g.add_edge(w, rng.choice(routers), temp=False, bridge=False)

    temp_edges = []
    while len(temp_edges) < cfg["n_temp_edges"]:
        w, s = rng.choice(workstations), rng.choice(servers)
        if not g.has_edge(w, s):
            g.add_edge(w, s, temp=True, bridge=False)
            temp_edges.append((w, s))
    return g, workstations, temp_edges


def make_split_network(rng, cfg):
    g0, _, t0 = make_network(rng, cfg, offset=0)
    size = g0.number_of_nodes()
    g1, _, t1 = make_network(rng, cfg, offset=size)
    g = nx.union(g0, g1)

    halves = [set(g0.nodes), set(g1.nodes)]
    dbs = [0, size]
    side0 = [n for n in halves[0] if g.nodes[n]["kind"] != "database"]
    side1 = [n for n in halves[1] if g.nodes[n]["kind"] != "database"]
    bridges = []
    while len(bridges) < cfg["n_bridges"]:
        a, b = rng.choice(side0), rng.choice(side1)
        if not g.has_edge(a, b):
            g.add_edge(a, b, temp=False, bridge=True)
            bridges.append((a, b))
    return g, halves, dbs, t0 + t1, bridges
