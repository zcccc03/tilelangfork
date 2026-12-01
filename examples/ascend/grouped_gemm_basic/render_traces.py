"""Offline, immutable per-version/case views of returned Chrome trace captures.

Only plotting needs matplotlib. No Torch, device, simulator or profiler is used.
Time units must be supplied from the recorded tool's documentation, not inferred
from displayTimeUnit. Original traces are never edited or removed.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re

PIPE_COLORS = {
    "SCALAR": "#94a3b8",
    "MTE2": "#fb923c",
    "MTE1": "#38bdf8",
    "CUBE": "#34d399",
    "FIXP": "#c084fc",
    "MTE3": "#f472b6",
    "VEC": "#facc15",
}
PIPE_ORDER = tuple(PIPE_COLORS)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slug(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"unsafe output label: {value!r}")
    return value


def load_trace(path):
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    source = raw if isinstance(raw, list) else raw["traceEvents"]
    events = []
    phases = Counter()
    for index, event in enumerate(source):
        phases[event.get("ph", "missing")] += 1
        if event.get("ph") != "X":
            continue
        start, duration = float(event["ts"]), float(event["dur"])
        if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
            raise ValueError(f"invalid interval at event {index}")
        events.append(
            {
                "pid": str(event.get("pid", "unknown")),
                "tid": str(event.get("tid", "unknown")),
                "start": start,
                "duration": duration,
                "name": str(event.get("name", "")),
                "raw": event,
                "source_index": index,
            }
        )
    if not events:
        raise ValueError("trace has no complete X intervals; preserve raw B/E/etc for a compatible viewer")
    lanes = sorted(
        {(e["pid"], e["tid"]) for e in events},
        key=lambda x: (x[0], PIPE_ORDER.index(x[1]) if x[1] in PIPE_ORDER else len(PIPE_ORDER), x[1]),
    )
    return events, lanes, dict(phases)


def discover(results_root, version):
    """Enumerate every case/launch from matching collection manifests."""
    for path in sorted(results_root.rglob("collection.json")):
        collection = json.loads(path.read_text())
        if collection.get("candidate_id") not in (version, "group3-" + version):
            continue
        for case in collection["cases"]:
            name = slug(case["case"])
            folder = path.parent / "profiles" / collection["mode"] / name
            tool = folder / "tool"
            log = folder / "profiler.log"
            warnings = [s for s in log.read_text(errors="replace").splitlines() if "data loss" in s] if log.exists() else []
            for trace in sorted(tool.rglob("trace.json")):
                expected = next(
                    (x for x in case.get("raw_files", []) if x["path"].replace("\\", "/") == trace.relative_to(tool).as_posix()), None
                )
                actual = digest(trace)
                if expected and (expected["sha256"] != actual or expected["bytes"] != trace.stat().st_size):
                    raise ValueError(f"trace hash/size does not match returned collection manifest: {trace}")
                yield (
                    trace,
                    {
                        "case": name,
                        "candidate": collection["candidate_id"],
                        "collection": str(path),
                        "mode": collection["mode"],
                        "trace_manifest_verified": expected is not None,
                        "instruction_loss": warnings,
                        "source_sha256": collection.get("source_sha256", {}),
                        "configuration_id": collection.get("configuration_id"),
                    },
                )


def read_pmu(trace):
    path = trace.parent / "PipeUtilization.csv"
    if not path.exists():
        return [], None
    with path.open(encoding="utf-8-sig") as source:
        records = list(csv.DictReader(source))
    # PMU duration is a separate replay and retains its own microsecond unit.
    return [
        {"core": r["block_id"], "duration_us": float(r["aic_time(us)"])}
        for r in records
        if r.get("aic_time(us)") not in (None, "NA", "N/A", "")
    ], path


def overview(events, lanes, pmu, unit, title, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    height = max(6, len(lanes) * 0.21 + (3 if pmu else 1.5))
    fig, axes = plt.subplots(
        2 if pmu else 1,
        1,
        figsize=(17, height),
        squeeze=False,
        gridspec_kw={"height_ratios": [1, 3]} if pmu else None,
        layout="constrained",
    )
    if pmu:
        ax = axes[0, 0]
        ax.bar(range(len(pmu)), [r["duration_us"] for r in pmu], color="#2563eb")
        ax.set(
            xlabel="Recorded PMU core rows",
            ylabel="PMU duration (us)",
            title="Independent PMU replay; this axis is not the instruction timeline clock",
        )
    ax = axes[-1, 0]
    by = defaultdict(list)
    for e in events:
        by[e["pid"], e["tid"]].append(e)
    for y, lane in enumerate(lanes):
        polys = [
            [(e["start"], y - 0.34), (e["start"] + e["duration"], y - 0.34), (e["start"] + e["duration"], y + 0.34), (e["start"], y + 0.34)]
            for e in by[lane]
        ]
        ax.add_collection(PolyCollection(polys, facecolor=PIPE_COLORS.get(lane[1], "#a78bfa"), edgecolor="none"))
    first = min(e["start"] for e in events)
    last = max(e["start"] + e["duration"] for e in events)
    ax.set(
        xlim=(first, last + max((last - first) * 0.005, 0.001)),
        ylim=(-1, len(lanes)),
        xlabel=f"Native instruction time ({unit})",
        title="Sampled instruction replay; blank intervals do not prove hardware idle or recoverable latency",
    )
    ax.set_yticks(range(len(lanes)), [" / ".join(x) for x in lanes], fontsize=7)
    ax.invert_yaxis()
    fig.suptitle(title, fontsize=13)
    fig.savefig(output, dpi=135)
    plt.close(fig)


HTML_VIEW = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Group3 流水</title>
<style>body{margin:24px;background:#0f172a;color:#e2e8f0;font:14px system-ui}input{width:145px}button,input{padding:6px;margin:3px}canvas{background:#111c32;max-width:100%;cursor:crosshair}#tip{white-space:pre-wrap;overflow-wrap:anywhere;min-height:80px}small{overflow-wrap:anywhere}.hint{color:#cbd5e1}</style>
<h2 id="title"></h2><p id="scope"></p><label>开始 <input id="start" type="number" step="any"></label><label>结束 <input id="end" type="number" step="any"></label><span id="unit"></span>
<button id="zoomIn">放大 ×2</button><button id="zoomOut">缩小 ×2</button><button id="reset">完整窗口</button>
<p class="hint">直接输入时间窗口；滚轮以鼠标位置缩放；拖动平移；Shift+拖动框选时间；悬停查看原始事件信息。</p>
<div style="overflow:auto"><canvas id="canvas" width="1700"></canvas></div><pre id="tip"></pre><small id="provenance"></small>
<script>const D=__PAYLOAD__;
const c=document.querySelector('#canvas'),g=c.getContext('2d'),s=document.querySelector('#start'),e=document.querySelector('#end'),tip=document.querySelector('#tip');
const LEFT=210,RIGHT=1680,STEP=22,WIDTH=RIGHT-LEFT;let drawn=[],drag=null,selection=null;
document.querySelector('#title').textContent=D.version+' / '+D.case+' / '+D.capture;
document.querySelector('#scope').textContent=D.scope;
document.querySelector('#unit').textContent=D.unit;
document.querySelector('#provenance').textContent='trace SHA256='+D.sha256+' | '+D.source+' | '+D.evidence;
c.height=D.lanes.length*STEP+42;
function range(){let a=Number(s.value),b=Number(e.value);return Number.isFinite(a)&&Number.isFinite(b)&&b>a?[a,b]:[D.first,D.last]}
function setRange(a,b){if(b<=a)return;s.value=a;e.value=b;draw()}
function draw(){let[a,b]=range(),w=b-a;g.clearRect(0,0,c.width,c.height);g.font='11px system-ui';g.fillStyle='#cbd5e1';D.lanes.forEach((l,i)=>g.fillText(l.join(' / '),5,i*STEP+23));drawn=[];
for(const v of D.events){if(v.start>b||v.start+v.duration<a)continue;let x=LEFT+(Math.max(a,v.start)-a)/w*WIDTH,y=v.lane*STEP+11,z=Math.max(.7,(Math.min(b,v.start+v.duration)-Math.max(a,v.start))/w*WIDTH);g.fillStyle=D.colors[D.lanes[v.lane][1]]||'#a78bfa';g.fillRect(x,y,z,13);drawn.push([x,y,z,v]);}
g.fillStyle='#cbd5e1';for(let i=0;i<=10;i++)g.fillText((a+w*i/10).toPrecision(7),LEFT+WIDTH*i/10,c.height-6);
if(selection){g.fillStyle='#ffffff25';g.fillRect(Math.min(...selection),0,Math.abs(selection[1]-selection[0]),c.height)}}
function point(ev){let r=c.getBoundingClientRect();return[(ev.clientX-r.left)*c.width/r.width,(ev.clientY-r.top)*c.height/r.height]}
function zoom(f,ratio=.5){let[a,b]=range(),w=b-a,anchor=a+w*ratio;setRange(anchor-w*f*ratio,anchor+w*f*(1-ratio))}
s.oninput=e.oninput=draw;document.querySelector('#zoomIn').onclick=()=>zoom(.5);document.querySelector('#zoomOut').onclick=()=>zoom(2);document.querySelector('#reset').onclick=()=>setRange(D.first,D.last);
c.onwheel=ev=>{ev.preventDefault();let[x]=point(ev);zoom(ev.deltaY<0?.75:1.333333,Math.max(0,Math.min(1,(x-LEFT)/WIDTH)))};
c.onpointerdown=ev=>{let[x]=point(ev);drag={x,range:range(),select:ev.shiftKey};c.setPointerCapture(ev.pointerId)};
c.onpointermove=ev=>{let[x,y]=point(ev);if(drag){if(drag.select){selection=[Math.max(LEFT,Math.min(RIGHT,drag.x)),Math.max(LEFT,Math.min(RIGHT,x))];draw()}else{let shift=(drag.x-x)/WIDTH*(drag.range[1]-drag.range[0]);setRange(drag.range[0]+shift,drag.range[1]+shift)}return}
let hit=drawn.find(v=>x>=v[0]&&x<=v[0]+v[2]&&y>=v[1]&&y<=v[1]+13);tip.textContent=hit?JSON.stringify({source_event_index:hit[3].source_index,time_unit:D.unit,...hit[3].raw},null,2):''};
c.onpointerup=ev=>{if(drag?.select&&selection&&Math.abs(selection[1]-selection[0])>3){let[a,b]=drag.range,w=b-a;let l=Math.min(...selection),r=Math.max(...selection);selection=null;setRange(a+(l-LEFT)/WIDTH*w,a+(r-LEFT)/WIDTH*w)}drag=null;selection=null;draw()};
setRange(D.first,D.last);</script></html>"""


def render_capture(trace, metadata, output_root, version, unit, evidence):
    version, case = slug(version), slug(metadata["case"])
    source_hash = digest(trace)
    capture_source = Path(metadata["collection"]).parent.name + "/" + trace.parent.name + "/trace.json"
    identity = json.dumps({"source": capture_source, "sha256": source_hash, "unit": unit, "evidence": evidence}, sort_keys=True)
    capture = "capture-" + hashlib.sha256(identity.encode()).hexdigest()[:12]
    output = output_root / version / case / capture
    if output.exists():
        saved = json.loads((output / "manifest.json").read_text())
        if saved["source_trace_sha256"] != source_hash or any(
            digest(output / name) != sha for name, sha in saved["artifacts_sha256"].items()
        ):
            raise ValueError(f"existing capture differs or is incomplete; preserve and investigate: {output}")
        return output, "existing"
    events, lanes, phases = load_trace(trace)
    pmu, pmu_path = read_pmu(trace)
    output.mkdir(parents=True, exist_ok=False)
    first = min(v["start"] for v in events)
    last = max(v["start"] + v["duration"] for v in events)
    if last <= first:
        last = first + 1
    scope = f"指令仅包含 {len({v['pid'] for v in events})} 个记录核；PMU {len(pmu)} 行为独立重放；data loss 警告 {len(metadata['instruction_loss'])} 条。空白不是硬件空闲证明。"
    payload = dict(
        version=version,
        case=case,
        capture=capture,
        first=first,
        last=last,
        lanes=lanes,
        colors=PIPE_COLORS,
        unit=unit,
        source=str(trace),
        sha256=source_hash,
        evidence=evidence,
        scope=scope,
        events=[{**v, "lane": lanes.index((v["pid"], v["tid"]))} for v in events],
    )
    # Event strings are data, including a literal </script> in an untrusted name.
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (output / "pipeline.html").write_text(HTML_VIEW.replace("__PAYLOAD__", encoded), encoding="utf-8")
    overview(
        events,
        lanes,
        pmu,
        unit,
        f"{version} / {case} | sampled trace | data loss warnings={len(metadata['instruction_loss'])}",
        output / "overview.png",
    )
    if digest(trace) != source_hash:
        raise ValueError("source trace changed during rendering")
    manifest = {
        "schema": "group3/trace-view@1",
        "version": version,
        "case": case,
        "capture": capture,
        **metadata,
        "source_trace": str(trace.resolve()),
        "source_trace_relative": os.path.relpath(trace, output),
        "source_trace_sha256": source_hash,
        "time_unit": unit,
        "unit_evidence": evidence,
        "event_phases": phases,
        "complete_intervals": len(events),
        "lanes": lanes,
        "pmu_source": str(pmu_path) if pmu_path else None,
        "pmu_source_sha256": digest(pmu_path) if pmu_path else None,
        "scope": scope,
        "raw_trace_edited": False,
        "device_or_simulator_executed": False,
        "artifacts_sha256": {name: digest(output / name) for name in ("pipeline.html", "overview.png")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output, "created"


def update_index(output_root, version):
    root = output_root / version
    rows = [
        f"# {version} 流水图历史",
        "",
        "每个capture独立保存；原trace位于manifest.source_trace指向的结果目录，SHA256固定，未编辑或删除。",
        "",
        "| Case / capture | 可缩放 HTML | PNG 总览 | 来源/覆盖 |",
        "| --- | --- | --- | --- |",
    ]
    for path in sorted(root.glob("*/*/manifest.json")):
        m = json.loads(path.read_text())
        relative = path.parent.relative_to(root).as_posix()
        rows.append(
            f"| {html.escape(m['case'])} / {m['capture']} | [HTML]({relative}/pipeline.html) | [PNG]({relative}/overview.png) | {len({x[0] for x in m['lanes']})}记录核；loss警告{len(m['instruction_loss'])}；单位{m['time_unit']} |"
        )
    (root / "index.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--time-unit", choices=("us", "ns", "cycles", "unknown"), required=True)
    parser.add_argument("--unit-evidence", required=True)
    args = parser.parse_args()
    found = list(discover(args.results_root.resolve(), args.version))
    if not found:
        parser.error("no trace.json found in matching version's collection manifests")
    failures = []
    for trace, metadata in found:
        try:
            output, status = render_capture(trace, metadata, args.output_root.resolve(), args.version, args.time_unit, args.unit_evidence)
            print(
                json.dumps(
                    {
                        "case": metadata["case"],
                        "status": status,
                        "html": str(output / "pipeline.html"),
                        "png": str(output / "overview.png"),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        except Exception as error:
            failures.append({"trace": str(trace), "error": str(error)})
    if (args.output_root / args.version).exists():
        update_index(args.output_root.resolve(), args.version)
    if failures:
        raise RuntimeError(json.dumps({"failed_captures": failures}, ensure_ascii=False))


if __name__ == "__main__":
    main()
