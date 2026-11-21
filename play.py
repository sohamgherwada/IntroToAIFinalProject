import random
import networkx as nx
import matplotlib.pyplot as plt
from config import CONFIG
from network import make_network

g, _ = make_network(random.Random(1), CONFIG)
colors = {"database": "black", "router": "dimgray",
          "server": "darkgray", "workstation": "lightgray"}
nx.draw(g, with_labels=True,
        node_color=[colors[g.nodes[n]["kind"]] for n in g.nodes],
        style=["dashed" if g.edges[e]["temp"] else "solid" for e in g.edges])
plt.show()