/* Live page: polls /api/live every second (robust behind waitress; no SSE). */
(function () {
  "use strict";
  var C = window.ANPR, $ = function (id) { return document.getElementById(id); };
  var failures = 0, lastPreview = 0;

  function text(el, s) { el.textContent = s == null ? "" : String(s); }
  function el(tag, cls, s) { var e = document.createElement(tag); if (cls) e.className = cls; if (s != null) text(e, s); return e; }

  function plateChip(plate, cc) {
    var p = el("span", "plate"); p.appendChild(el("span", "cc", cc || " ")); p.appendChild(el("span", "tx", plate || "?"));
    return p;
  }
  function resultTag(ev) {
    var cls = ev.decision === 1 ? "go" : "stop";
    return el("span", "tag " + cls, ev.reason_text);
  }

  function renderGate(g) {
    var gate = $("gate"), state = g.display;
    gate.setAttribute("data-state", state);
    var digit = state === "open" ? "1" : "0";
    text($("gate-digit"), digit);
    $("gate-digit").setAttribute("aria-label", C.t.signal + " " + digit);
    text($("gate-word"), C.t[state] || C.t.closed);
    $("gate-alert").hidden = state !== "unknown";
    var ev = g.event;
    if (!ev) { text($("gate-sub"), C.t.waiting); $("gate-detail").hidden = true; return; }
    text($("gate-sub"), state === "closed" ? C.t.waiting : ev.reason_text + " – " + ev.plate);
    $("gate-detail").hidden = false;
    var dp = $("d-plate"); dp.innerHTML = ""; dp.appendChild(plateChip(ev.plate, ev.country));
    var dr = $("d-reason"); dr.innerHTML = ""; dr.appendChild(resultTag(ev));
    text($("d-country"), ev.country ? ev.country + (ev.country_prob != null ? " (" + Math.round(ev.country_prob * 100) + "%)" : "") : "–");
    text($("d-conf"), ev.confidence != null ? Math.round(ev.confidence * 100) + "% · " + ev.votes + " reads" : "–");
    text($("d-time"), ev.date + " " + ev.time);
    var dc = $("d-crop"); dc.innerHTML = "";
    if (ev.thumb) { var im = el("img", "gate-crop"); im.src = ev.thumb; im.alt = ev.plate; dc.appendChild(im); }
    else { text(dc, "–"); }
    $("d-add-wrap").hidden = ev.in_list;
    $("d-add").href = C.newPlate + "?plate=" + encodeURIComponent(ev.plate) + "&country=" + encodeURIComponent(ev.country || "");
  }

  function renderHealth(h) {
    var sym = { ok: "✓", warn: "!", bad: "✕" };
    Object.keys(h).forEach(function (k) {
      var li = $("h-" + k); if (!li) return;
      li.className = h[k].level;
      text(li.querySelector(".lvl"), sym[h[k].level]);
      text(li.querySelector(".txt"), h[k].text);
      text(li.querySelector(".detail"), h[k].detail);
    });
  }

  function renderEvents(events) {
    var tb = $("events"); tb.innerHTML = "";
    if (!events.length) { var tr = el("tr"); var td = el("td", "muted", C.t.none); td.colSpan = 5; tr.appendChild(td); tb.appendChild(tr); return; }
    events.forEach(function (ev) {
      var tr = el("tr");
      tr.appendChild(el("td", "num", ev.time));
      var tdp = el("td"); tdp.appendChild(plateChip(ev.plate, ev.country)); tr.appendChild(tdp);
      var tdr = el("td"); tdr.appendChild(resultTag(ev)); tr.appendChild(tdr);
      tr.appendChild(el("td", "signal-digit", ev.decision));
      var tdi = el("td", "hide-sm");
      if (ev.thumb) { var im = el("img", "thumb"); im.src = ev.thumb; im.alt = ev.plate; im.loading = "lazy"; tdi.appendChild(im); }
      tr.appendChild(tdi);
      tb.appendChild(tr);
    });
  }

  function renderPreview(available) {
    var img = $("preview"), now = Date.now();
    img.hidden = !available; $("preview-empty").hidden = available;
    if (available && now - lastPreview > 900) { lastPreview = now; img.src = C.preview + "?t=" + now; }
  }

  function offline() {
    renderGate({ display: "unknown", event: null });
    renderHealth({ recognition: { level: "bad", text: "–", detail: "dashboard cannot reach the server" } });
  }

  function poll() {
    var xhr = new XMLHttpRequest();
    xhr.open("GET", C.api, true);
    xhr.timeout = 3000;
    xhr.onload = function () {
      if (xhr.status === 401) { window.location.reload(); return; }
      if (xhr.status !== 200) { if (++failures >= 3) offline(); return; }
      failures = 0;
      var d = JSON.parse(xhr.responseText);
      renderGate(d.gate); renderHealth(d.health); renderEvents(d.events); renderPreview(d.preview);
    };
    xhr.onerror = xhr.ontimeout = function () { if (++failures >= 3) offline(); };
    xhr.send();
  }
  poll();
  setInterval(poll, 1000);
})();
