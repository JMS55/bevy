"""Nsight GPU Trace of frozen Bistro (ReSTIR off) per Solari variant, with the lighting raygen swapped for a
debug-info SPIR-V (BEVY_RT_SPIRV_DIR passthrough hook), then the live_state_structure query.
usage (from the bevy checkout root): python -I nsight/live_state.py <exe> <out dir> <variant>[:<spv dir>] ...
  variant: a SOLARI_VARIANT spec (e.g. default, lean, pack, pack2). spv dir defaults to nsight/spv_<variant>;
  `none` keeps the app's WGSL.
  env: NSIGHT_ARCH (default "Blackwell GB20x"; the error lists valid names), NGFX_MCP (path to ngfx-mcp.exe).
Writes <out>/<name>.ngfx-gputrace, <name>.lss.json (raw query) and prints each call site's bytes."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcp import Mcp

exe, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
root = os.getcwd()
os.makedirs(out, exist_ok=True)
arch = {"architecture": os.environ.get("NSIGHT_ARCH", "Blackwell GB20x"), "metric_set": "Top-Level Triage",
        "multi_pass_metrics": False, "real_time_shader_profiler": True}
cfg = {"limit_frames": 1, "duration_ms": 10000, "trigger": {"type": "manual"}, "architectures": [arch]}


def capture(variant, spv_dir, name):
    ready = os.path.join(out, name + ".ready")
    if os.path.exists(ready): os.remove(ready)
    env = {"BEVY_ASSET_ROOT": root, "PERF": "1", "PERF_RESTIR": "0", "PERF_READY_FILE": ready, "PERF_WINDOW": "1920x1080",
           "WGPU_DEBUG": "1", "SOLARI_VARIANT": variant}
    if spv_dir: env["BEVY_RT_SPIRV_DIR"] = spv_dir
    m = Mcp()
    print("launch:", m.call("gpu_trace.launch_session", {"executable": exe, "arguments": ["--bistro"], "environment": env, "mode": "launch",
          "working_dir": root, "output_dir": out, "output_file": name, "trace_configuration": cfg, "timeout_ms": 600000,
          "connection_timeout_ms": 120000}), flush=True)
    t0 = time.time()
    while not os.path.exists(ready):
        if time.time() - t0 > 300: print("timeout waiting for PERF_READY"); break
        time.sleep(1)
    time.sleep(3)
    print("collect:", m.call("gpu_trace.collect_trace", {"output_file": name, "timeout_ms": 600000}, timeout=900), flush=True)
    print("close:", m.call("gpu_trace.close_session", {}))
    m.p.kill()


def query(trace, name):
    m = Mcp()
    r = m.call("gpu_trace.open_trace", {"path": trace})
    tid = json.loads(r)["trace_id"]
    recs, off = [], 0
    while True:
        r = m.call("gpu_trace.get_shader_analysis", {"trace_id": tid, "query": "live_state_structure", "device_index": 0, "limit": 500, "offset": off},
                   timeout=1800)
        d = json.loads(r[r.index("{"):])
        recs += d["records"]; off += len(d["records"])
        if not d["records"] or off >= d.get("record_count", off): break
    m.p.kill()
    json.dump({"records": recs}, open(os.path.join(out, name + ".lss.json"), "w"), indent=1)
    for r in recs:
        if r["name"].startswith("Callsite"):
            sl = r.get("source_location", {})
            print(f"  {name}: {r['name']} shader {r.get('shader_index')} {os.path.basename(sl.get('file_name', '?'))}:{sl.get('line_number')}"
                  f" -> {r['byte_count']} B in {r.get('value_count')} values")


for spec in sys.argv[3:]:
    variant, _, spv = spec.partition(":")
    if spv == "none":  # the app's own WGSL-compiled SPIR-V: call site bytes but no source lines
        spv = None
    else:
        spv = os.path.abspath(spv or os.path.join(root, "nsight", "spv_" + variant))
        if not os.path.isdir(spv): print("missing", spv); continue
    name = "bistro_r0_" + variant.replace(",", "+") + ("_wgsl" if spv is None else "")
    trace = os.path.join(out, name + ".ngfx-gputrace")
    if not os.path.exists(trace): capture(variant, spv, name)
    query(trace, name)
