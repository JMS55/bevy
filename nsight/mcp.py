"""Minimal stdio client for Nsight Graphics' ngfx-mcp (2026.4+)."""
import glob, json, os, queue, subprocess, sys, threading

# newest installed Nsight Graphics that has ngfx-mcp, or NGFX_MCP=<path to ngfx-mcp.exe>
EXE = os.environ.get("NGFX_MCP") or sorted(glob.glob(
    r"C:\Program Files\NVIDIA Corporation\Nsight Graphics *\host\windows-desktop-nomad-x64\ngfx-mcp.exe"))[-1]


class Mcp:
    def __init__(self, profile="native"):
        self.p = subprocess.Popen([EXE, "--transport", "stdio", "--profile", profile, "--tool-discovery", "flat-detailed", "--log-level", "error"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.q = queue.Queue(); self.id = 0
        threading.Thread(target=self._read, daemon=True).start()
        self.pv = "2026-07-28"
        self.init = self.req("server/discover", {})

    def _read(self):
        for l in self.p.stdout:
            l = l.strip()
            if l.startswith("{"): self.q.put(json.loads(l))

    def req(self, method, params=None, meta=True, timeout=3600):
        self.id += 1; params = dict(params or {})
        if meta: params["_meta"] = {"io.modelcontextprotocol/protocolVersion": self.pv, "io.modelcontextprotocol/clientCapabilities": {},
                                    "io.modelcontextprotocol/clientInfo": {"name": "cli", "version": "0"}}
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.id, "method": method, "params": params}) + "\n"); self.p.stdin.flush()
        while True:
            m = self.q.get(timeout=timeout)
            if m.get("id") == self.id: return m
            print("NOTIF", json.dumps(m)[:500], file=sys.stderr)

    def call(self, name, args=None, timeout=3600):
        r = self.req("tools/call", {"name": name, "arguments": args or {}}, timeout=timeout)
        if "error" in r: return r
        out = [c.get("text", json.dumps(c)) for c in r["result"].get("content", [])]
        if r["result"].get("structuredContent") is not None and not out: out.append(json.dumps(r["result"]["structuredContent"]))
        return "\n".join(out)


if __name__ == "__main__":
    # python -I mcp.py: print server info and the tool list (check that gpu_trace.* tools exist)
    m = Mcp(sys.argv[1] if len(sys.argv) > 1 else "native")
    print("exe", EXE); print(json.dumps(m.init, indent=1)[:4000])
    r = m.req("tools/list")
    if "error" in r: print(r); sys.exit(1)
    for t in r["result"]["tools"]: print("##", t["name"])
    m.p.kill()
