import time


def init_worker(config):
    return {"delay_s": float(config.get("delay_s", 0.05))}


def process_item(item, state):
    time.sleep(state["delay_s"])
    return {"square": item["value"] ** 2}
