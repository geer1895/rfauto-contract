/* rfauto · Contract v2.0.0 — Thin Same-Origin JSON API Helpers */

async function parseResponse(resp) {
  const txt = await resp.text();
  let data = {};
  if (txt) {
    try {
      data = JSON.parse(txt);
    } catch {
      if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${txt.slice(0, 120)}`);
      throw new Error("Invalid JSON response from server");
    }
  }
  if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
  return data;
}

export async function getJson(url) {
  const resp = await fetch(url);
  return parseResponse(resp);
}

export async function postJson(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return parseResponse(resp);
}
