"""Dependency-free static SVG evidence plots, generated only from saved JSON."""
import html
import math


def taylor_svg(data):
    chunks = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 900" role="img" aria-label="Measured relative gradient errors and second-order reference">',
              '<rect width="820" height="900" fill="white"/>',
              '<style>text{font:14px system-ui,sans-serif;fill:#182d38}.small{font-size:12px}</style>']
    def el(tag, attrs, value=None):
        a = " ".join(f'{k}="{html.escape(str(v), quote=True)}"' for k, v in attrs.items())
        chunks.append(f'<{tag} {a}/>' if value is None else f'<{tag} {a}>{html.escape(str(value))}</{tag}>')
    series = [(mode, run["gradient_check"]["rows"]) for mode, run in data.get("runs", {}).items()
              if run.get("gradient_check", {}).get("rows")]
    if not series:
        el("text", dict(x=30, y=45), "No measured gradient checks available")
    for k, title in enumerate(("Pressure loss", "Outlet uniformity", "KS wall shear")):
        top = 25+285*k
        points = [(math.log10(r["epsilon"]), math.log10(max(r["relative_error"][k], 1e-16))) for _, rows in series for r in rows]
        if not points:
            continue
        anchor = max(math.log10(max(rows[0]["relative_error"][k], 1e-16)) for _, rows in series)
        low = math.floor(min([p[1] for p in points]+[anchor-4]))-1
        high = math.ceil(max(p[1] for p in points))+1
        def x(v): return 90+(v+7)/2*650
        def y(v): return top+220-(v-low)/max(high-low, 1)*175
        el("text", dict(x=90, y=top+15), f"{title}: log₁₀ relative gradient error")
        for t in (-7, -6, -5):
            el("line", dict(x1=x(t), x2=x(t), y1=top+40, y2=top+220, stroke="#dce5e9"))
            el("text", dict(x=x(t)-10, y=top+242), t)
        for t in range(low, high+1):
            el("text", dict(x=40, y=y(t)+4, **{"class": "small"}), t)
        el("line", dict(x1=x(-7), y1=y(anchor-4), x2=x(-5), y2=y(anchor), stroke="#687f8c", **{"stroke-dasharray": "7 5", "stroke-width": 2}))
        for i, (mode, rows) in enumerate(series):
            color = ("#00796e", "#9b6c13")[i % 2]
            p = [(x(math.log10(r["epsilon"])), y(math.log10(max(r["relative_error"][k], 1e-16)))) for r in rows]
            el("polyline", dict(points=" ".join(f"{a:.2f},{b:.2f}" for a, b in p), fill="none", stroke=color, **{"stroke-width": 2}))
            for a, b in p:
                el("circle", dict(cx=a, cy=b, r=3, fill=color))
            el("text", dict(x=540, y=top+15+18*i, fill=color), mode)
        el("text", dict(x=300, y=top+263), "log₁₀ step ε")
    el("text", dict(x=40, y=885, **{"class": "small"}), "Dashed: O(ε²), arbitrary vertical placement. Measured data may reach a numerical error floor.")
    return "\n".join(chunks+["</svg>"])
