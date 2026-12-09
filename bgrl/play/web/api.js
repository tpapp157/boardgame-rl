// api.js -- the one fetch wrapper: launch-secret cookie
// (sent by the browser), Bearer token, the error envelope, the long-poll loop.

export class ApiError extends Error {
  constructor(status, env) {
    const e = (env && env.error) || { code: "bad_request", message: "HTTP " + status, details: {} };
    super(e.message);
    this.status = status;
    this.code = e.code;
    this.details = e.details || {};
  }
}

export class Api {
  constructor(sid = null, token = null) {
    this.sid = sid;
    this.token = token;
  }

  async request(method, path, query = null, body = null) {
    const q = query ? "?" + new URLSearchParams(
      Object.entries(query).filter(([, v]) => v !== null && v !== undefined)) : "";
    const headers = {};
    if (this.token) headers.Authorization = "Bearer " + this.token;
    if (body !== null) headers["Content-Type"] = "application/json";
    const r = await fetch(path + q, {
      method, headers, credentials: "same-origin",
      body: body === null ? undefined : JSON.stringify(body),
    });
    if (r.status === 204) return null;
    const text = await r.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = null; }
    if (!r.ok) throw new ApiError(r.status, data);
    return data;
  }

  meta() { return this.request("GET", "/api/v1/meta"); }
  create(settings) { return this.request("POST", "/api/v1/sessions", null, settings); }
  saves() { return this.request("GET", "/api/v1/saves"); }

  s(tail) { return "/api/v1/sessions/" + encodeURIComponent(this.sid) + tail; }
  get(tail, query = null) { return this.request("GET", this.s(tail), query); }
  post(tail, body) { return this.request("POST", this.s(tail), null, body); }

  state(query = {}) { return this.get("/state", query); }
  log(afterSeq = null) { return this.get("/log", { after_seq: afterSeq }); }
  history() { return this.get("/history"); }
  render(query) { return this.get("/render", query); }
  describeAnchor(anchor, atPly = null) {
    return this.get("/describe_anchor", { anchor, at_ply: atPly });
  }
  macros(anchor) { return this.get("/macros", { anchor }); }
  diagnostics(query) { return this.get("/diagnostics", query); }
  query(q) { return this.get("/query", q); }

  // Long-poll loop: onObs(observation) for every new version until stop().
  poll(getVersion, onObs, onError) {
    let stopped = false;
    const loop = async () => {
      while (!stopped) {
        try {
          const obs = await this.state({ since_version: getVersion(), forms: "json" });
          if (obs && !stopped) await onObs(obs);
        } catch (e) {
          if (stopped) return;
          onError(e);
          await new Promise((res) => setTimeout(res, 2000));
        }
      }
    };
    loop();
    return () => { stopped = true; };
  }
}
