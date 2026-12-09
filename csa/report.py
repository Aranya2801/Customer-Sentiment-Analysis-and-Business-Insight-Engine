"""Render the dict from Analyzer.analyze_frame as a short markdown report."""


def _pct(x):
    return f"{100 * x:.1f}%"


def to_markdown(r, title="Review report"):
    lines = [f"# {title}", "", f"{r['reviews']:,} reviews analysed.", ""]
    s = r["sentiment"]
    lines += ["## Overall", "",
              f"Predicted positive {_pct(s.get('positive', 0))}, neutral {_pct(s.get('neutral', 0))}, "
              f"negative {_pct(s.get('negative', 0))}.", ""]
    if r["aspects"]:
        lines += ["## Aspects, most complained about first", "",
                  "| aspect | reviews with a complaint | reviews with praise | net |", "|---|---|---|---|"]
        for a in r["aspects"]:
            lines.append(f"| {a['aspect']} | {_pct(a['negative_share'])} | {_pct(a['positive_share'])} | {a['net']:+.2f} |")
        lines.append("")
        for a in r["aspects"][:3]:
            if a["examples"]:
                lines += [f"What people say about {a['aspect']}:", ""]
                lines += [f"- \"{e}\"" for e in a["examples"]]
                lines.append("")
    if r.get("groups"):
        lines += ["## By group", "", "| group | reviews | predicted negative | top complaint |", "|---|---|---|---|"]
        for k, g in sorted(r["groups"].items(), key=lambda kv: -kv[1]["negative_rate"]):
            lines.append(f"| {k} | {g['reviews']:,} | {_pct(g['negative_rate'])} | {g['top_complaint'] or '-'} |")
        lines.append("")
    if r.get("rating_text_mismatch"):
        lines += ["## Stars and text disagree", "",
                  "These reviews have a star rating that does not match what the text says. "
                  "Worth reading by hand.", ""]
        for m in r["rating_text_mismatch"][:10]:
            vals = list(m.values())
            text = str(vals[1])
            lines.append(f"- {vals[0]} stars, text reads {vals[2]}: \"{text[:160]}{'...' if len(text) > 160 else ''}\"")
        lines.append("")
    return "\n".join(lines)
