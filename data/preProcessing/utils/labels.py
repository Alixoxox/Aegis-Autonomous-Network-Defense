"""Family annotations, shared by the legacy label stage and general-v1."""

CIC = {
    "ddos": "ddos", "ddos_attack_hoic": "ddos", "ddos_attack_loic_udp": "ddos",
    "ddos_attacks_loic_http": "ddos", "dos_attacks_goldeneye": "dos", "dos_attacks_hulk": "dos",
    "dos_attacks_slowhttptest": "dos", "dos_attacks_slowloris": "dos", "dos_goldeneye": "dos",
    "dos_hulk": "dos", "dos_slowhttptest": "dos", "dos_slowloris": "dos",
    "ftp_bruteforce": "bruteforce", "ftp_patator": "bruteforce", "ssh_bruteforce": "bruteforce",
    "ssh_patator": "bruteforce", "brute_force_web": "web_attack", "brute_force_xss": "web_attack",
    "web_attack_brute_force": "web_attack", "web_attack_xss": "web_attack",
    "web_attack_sql_injection": "web_attack", "sql_injection": "web_attack", "bot": "bot",
    "infiltration": "infiltration", "portscan": "recon", "heartbleed": "exploit",
}
UNSW = {"exploits": "exploit", "fuzzers": "fuzzers", "generic": "generic", "dos": "dos",
        "reconnaissance": "recon", "analysis": "analysis", "backdoor": "backdoor",
        "shellcode": "shellcode", "worms": "worms"}


def family(category):
    if not isinstance(category, str) or category in ("", "None", "nan"):
        return "unmapped"
    if ";" in category:
        return "mitre_multi" if category.startswith("mitre:") else "source_multi"
    namespace, _, name = category.partition(":")
    if namespace == "cic":
        return CIC.get(name, "unmapped")
    if namespace == "unsw":
        return UNSW.get(name, "unmapped")
    if namespace in {"mitre", "dapt2020", "hikari2021", "ton_iot", "litnet_2020", "synthetic"} and name:
        return namespace + "_" + name
    return "unmapped"
