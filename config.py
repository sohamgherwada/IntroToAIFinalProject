CONFIG = {
    "n_workstations": 20, "n_servers": 6, "n_routers": 3, "n_temp_edges": 8,
    "p_vulnerable": 0.6,
    "p_exploit_vuln": 0.8, "p_exploit_patched": 0.05,
    "p_alert_exploit": 0.7, "p_alert_scan": 0.2, "p_false_alarm": 0.02,
    "p_edge_toggle": 0.1, "p_reopen": 0.01,
    "max_cuts": 5, "max_turns": 100,
}
ROUND2 = {**CONFIG, "p_alert_exploit": 0.4, "p_false_alarm": 0.06}

ROUND3 = {
    **CONFIG,
    "n_workstations": 9, "n_servers": 3, "n_routers": 2, "n_temp_edges": 4,
    "n_bridges": 4,
    "p_infect": 0.3, "p_infect_patched": 0.02,
    "bridge_cost": 0.2,
    "max_turns": 50,
}
