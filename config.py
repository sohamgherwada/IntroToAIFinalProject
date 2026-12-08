CONFIG = {
    "n_workstations": 20, "n_servers": 6, "n_routers": 3, "n_temp_edges": 8,
    "p_vulnerable": 0.6,
    "p_exploit_vuln": 0.8, "p_exploit_patched": 0.2,
    "p_alert_exploit": 0.7, "p_alert_scan": 0.2, "p_false_alarm": 0.25,
    "p_edge_toggle": 0.1, "p_reopen": 0.01,
    "max_cuts": 5, "max_turns": 100,
    "attacker_must_act": True,
}

ROUND2 = {**CONFIG, "p_alert_exploit": 0.4}

ROUND3 = {**CONFIG}