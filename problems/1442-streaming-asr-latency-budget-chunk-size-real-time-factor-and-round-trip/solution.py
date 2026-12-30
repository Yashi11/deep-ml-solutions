import math


def chunk_latency(chunk_s, rtf, rtt_s):
    return chunk_s + rtf*chunk_s + rtt_s


def largest_chunk_under(budget_s, rtf, rtt_s, step=0.05):
    # chunk_s * (1 + rtf) + rtt_s <= budget_s
    limit = (budget_s - rtt_s) / (1 + rtf)

    if limit <= 0:
        return 0.0
    steps = math.floor(limit/step + 1e-12)
    if steps==0:
        return None
    return round(step*steps,10)


def concurrent_streams(rtf, gpu_share=1.0):
    return math.floor(gpu_share/rtf)


def end_of_speech_latency(hangover_s, chunk_s, rtf, rtt_s):
    return hangover_s + chunk_latency(chunk_s,rtf,rtt_s)


def budget_breakdown(chunk_s, rtf, rtt_s):
    # TODO: {'wait', 'model', 'network'} fractions rounded to 4 decimals
    wait = chunk_s
    model = chunk_s*rtf
    network = rtt_s
    total = wait+model+network
    if total==0.0:
        return {'wait':0.0,'model':0.0,'network':0.0}
    return {'wait':round(wait/total,4),'model':round(model/total,4),'network':round(network/total,4)}

