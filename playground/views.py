"""Small display components. Escape every string from a prompt, model or report."""

from base64 import b64encode
from html import escape

from .lab import label


def artwork(svg):
    data = b64encode(svg.encode()).decode("ascii")
    return f'<img alt="" src="data:image/svg+xml;base64,{data}">'


def masthead():
    logo = artwork("""<svg xmlns="http://www.w3.org/2000/svg" width="33" height="34" viewBox="0 0 34 34"
      fill="none" stroke="#58dfbf" stroke-width="2.4" stroke-linejoin="round">
      <path d="M2 10 17 2 32 10 17 18Z" fill="#58dfbf" fill-opacity=".16"/>
      <path d="M2 17 17 25 32 17M2 24 17 32 32 24"/></svg>""")
    return f"""<div class="brand">{logo}
      <strong>NanoLLM <span>Lab</span></strong><small>Local CPU</small></div>"""


def hero(title, description):
    # Decorative wave, separate from all data visualizations.
    paths = "".join(
        f'<path d="M0 {62+i} C120 {60-i},115 {5+3*i},225 {60+i} '
        f'S340 {-64+4*i},435 {39+i} S545 {46-i},650 {18+i*2}" />'
        for i in range(26))
    wave = artwork('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 650 112" '
                   f'fill="none" stroke="#43ccac" stroke-width=".85">{paths}</svg>')
    return f'<div class="hero"><h1>{title}</h1><div>{description}</div>{wave}</div>'


def heading(name, note=""):
    return f'<div class="section">{escape(name)}<small>{escape(note)}</small></div>'


def stats(items):
    return '<div class="stats">' + "".join(
        f'<div>{escape(name)}<b>{escape(str(value))}</b></div>' for name, value in items
    ) + '</div>'


def passage(result):
    return (f'<div class="passage"><span>{escape(result.prompt)}</span>'
            f'{escape(result.continuation)}</div>')


def segments(tok, ids):
    return '<div class="segments">' + "".join(
        f'<div><b>{escape(label(tok, idx))}</b><small>{idx}</small></div>' for idx in ids
    ) + '</div>'


def table(headers, rows):
    titles = "".join(f"<th>{escape(name)}</th>" for name in headers)
    body = "".join("<tr>" + "".join(
        f'<td>{value:,}</td>' if type(value) is int else f'<td>{escape(str(value))}</td>'
        for value in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{titles}</tr></thead><tbody>{body}</tbody></table></div>'


def heatmap(tok, ids, matrix):
    labels = [f"{i} · {escape(label(tok, idx))}" for i, idx in enumerate(ids)]
    keys = "".join(f"<th>{name}</th>" for name in labels)
    rows = []
    for q, values in enumerate(matrix.tolist()):
        cells = []
        for k, weight in enumerate(values):
            if k > q:
                cells.append('<td class="mask" title="Masked future key">×</td>')
            else:
                opacity = weight ** .5
                ink = "#0b1616" if opacity > .53 else "#efffff"
                cells.append(f'<td title="{weight:.7f}" style="background:rgba(88,223,191,'
                             f'{opacity:.4f});color:{ink}">{weight:.3f}</td>')
        rows.append(f'<tr><th>{labels[q]}</th>{"".join(cells)}</tr>')
    return ('<div class="scroll"><table class="matrix"><thead><tr><th>Q ↓ / K →</th>'
            f'{keys}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def ranking(tok, scores, limit=10):
    rows = []
    for rank, idx in enumerate(scores.argsort(descending=True, stable=True)[:limit].tolist(), 1):
        value = scores[idx].item()
        if value == 0:
            break
        rows.append(f'<div class="candidate"><small>{rank}</small>'
                    f'<b>{escape(label(tok, idx))}</b><small>{idx}</small>'
                    f'<div><i style="width:{100*value:.4f}%"></i></div>{value:.2%}</div>')
    return ('<div class="candidate titles"><span>#</span><span>Token</span><span>ID</span>'
            '<span></span><span>Prob.</span></div>' + "".join(rows))
