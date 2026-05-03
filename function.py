def to_hms(seconds):
    h = seconds // 3600
    seconds %= 3600
    m,s = seconds // 60,seconds % 60
    result = []
    if h:result.append(f"{h}h")
    if m:result.append(f"{m}m")
    if s:result.append(f"{int(s)}s")
    return " ".join(result) if result else "0s"
def write_log(filename, title, results):
    with open(filename, "w") as f:
        f.write(f"{title}\n")
        f.write("----------------------------------------\n")

        for e, acc, et, tt in results:
            f.write(
                f"Epoch {e} | "
                f"Acc: {acc:.2f}% | "
                f"Epoch Time: {to_hms(et)} | "
                f"Total Time: {to_hms(tt)}\n"
            )
